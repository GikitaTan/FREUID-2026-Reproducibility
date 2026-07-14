"""Inference over the locally available public-test images."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import (
    CachedGreenNoiseDataset,
    FREUIDDataset,
    attach_document_type_ids,
    build_highres_patch_transforms,
    build_portrait_text_strip_transforms,
    build_transforms,
)
from .model import build_model_from_config
from .train import (
    autocast_context,
    forward_image_logits,
    move_images_to_device,
    select_device,
)
from .utils import (
    build_logger,
    ensure_dir,
    load_yaml,
    run_paths_from_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FREUID inference and create a submission"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.yaml"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Model checkpoint produced by the training script.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Output CSV. Defaults to the checkpoint run's predictions "
            "directory as submission.csv."
        ),
    )
    parser.add_argument(
        "--private-fill-value",
        type=float,
        help=(
            "Constant assigned to unreleased private-test IDs. Defaults to "
            "inference.private_fill_value from the config."
        ),
    )
    parser.add_argument(
        "--score-mode",
        choices=("probability", "prob", "logit", "rank"),
        help=(
            "Score transform for locally available public-test IDs. Defaults "
            "to inference.score_mode, or probability when unset."
        ),
    )
    parser.add_argument(
        "--public-metadata-csv",
        type=Path,
        help="Optional id/type CSV used by type-conditioned public inference.",
    )
    parser.add_argument(
        "--disable-public-metadata",
        action="store_true",
        help="Force type-conditioned models to use their global default type.",
    )
    parser.add_argument(
        "--private-test-dir",
        type=Path,
        help=(
            "Directory containing released private-test JPEGs. Defaults to "
            "inference.private_test_dir when configured."
        ),
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        help="Optional debug limit. The output will then be intentionally partial.",
    )
    return parser.parse_args()


def build_local_public_test_frame(
    data_root: Path,
    sample_submission_path: Path,
    private_test_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Create metadata for locally available public and optional private test IDs."""

    sample_submission = pd.read_csv(sample_submission_path)
    public_directory = data_root / "public_test" / "public_test"
    local_paths = {
        path.stem: f"public_test/{path.name}"
        for path in public_directory.glob("*.jpeg")
    }
    if private_test_dir is not None:
        private_directory = Path(private_test_dir)
        if not private_directory.is_dir():
            raise FileNotFoundError(
                f"Released private-test directory not found: {private_directory}"
            )
        for path in private_directory.glob("*.jpeg"):
            image_id = path.stem
            if image_id in local_paths:
                raise ValueError(f"Duplicate public/private test ID: {image_id}")
            local_paths[image_id] = str(path.resolve())

    local_ids = set(local_paths)
    local_frame = sample_submission[
        sample_submission["id"].isin(local_ids)
    ][["id"]].copy()
    local_frame["image_path"] = local_frame["id"].map(local_paths)

    missing_from_submission = local_ids - set(local_frame["id"])
    if missing_from_submission:
        raise ValueError(
            f"{len(missing_from_submission)} local test images are absent "
            "from sample_submission.csv"
        )
    return local_frame.reset_index(drop=True)


def build_public_dataset(
    frame: pd.DataFrame,
    data_root: Path,
    data_config: dict[str, Any],
) -> torch.utils.data.Dataset:
    input_mode = str(data_config.get("input_mode", "rgb"))
    image_size = int(data_config.get("image_size", 224))
    if input_mode == "rgb":
        return FREUIDDataset(
            frame=frame,
            data_root=data_root,
            transform=build_transforms(image_size, training=False),
            label_column=None,
        )
    if input_mode == "highres_patch":
        highres_config = data_config.get("highres", {})
        return FREUIDDataset(
            frame=frame,
            data_root=data_root,
            transform=build_highres_patch_transforms(
                training=False,
                augmentation="none",
                canvas_size=(
                    int(highres_config.get("canvas_width", 1536)),
                    int(highres_config.get("canvas_height", 960)),
                ),
                patch_grid=(
                    int(highres_config.get("patch_rows", 2)),
                    int(highres_config.get("patch_columns", 3)),
                ),
            ),
            label_column=None,
        )
    if input_mode == "portrait_text_strips":
        highres_config = data_config.get("highres", {})
        return FREUIDDataset(
            frame=frame,
            data_root=data_root,
            transform=build_portrait_text_strip_transforms(
                training=False,
                augmentation="none",
                canvas_size=(
                    int(highres_config.get("canvas_width", 1536)),
                    int(highres_config.get("canvas_height", 960)),
                ),
            ),
            label_column=None,
        )
    if input_mode == "green_noise_cache":
        test_cache = data_config.get("test_cache", "outputs/edgedoc/cache/test")
        mean = tuple(
            float(value)
            for value in data_config.get("green_noise_mean", (0.5, 0.0))
        )
        std = tuple(
            float(value)
            for value in data_config.get("green_noise_std", (0.25, 1.0))
        )
        return CachedGreenNoiseDataset(
            frame=frame,
            cache_dir=test_cache,
            image_size=image_size,
            label_column=None,
            mean=mean,  # type: ignore[arg-type]
            std=std,  # type: ignore[arg-type]
        )
    raise ValueError(f"Unknown input_mode: {input_mode}")


def merge_public_metadata(
    frame: pd.DataFrame,
    metadata_path: str | Path | None,
    type_column: str = "type",
    allow_missing_types: bool = False,
) -> pd.DataFrame:
    """Attach optional public metadata such as inferred document type."""

    if metadata_path is None:
        return frame
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"Public metadata CSV not found: {path}")
    metadata = pd.read_csv(path)
    required = {"id", type_column}
    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(
            f"Public metadata CSV is missing columns: {sorted(missing_columns)}"
        )
    if metadata["id"].duplicated().any():
        raise ValueError("Public metadata CSV contains duplicate IDs")
    selected = metadata[["id", type_column]].copy()
    merged = frame.merge(selected, on="id", how="left", validate="one_to_one")
    missing_types = merged[type_column].isna()
    if missing_types.any() and not allow_missing_types:
        raise ValueError(
            "Public metadata CSV is missing "
            f"{int(missing_types.sum())} locally available IDs"
        )
    return merged


def run_inference(
    config: dict[str, Any],
    checkpoint_path: Path,
    output_path: Path | None,
    maximum_batches: int | None = None,
    private_fill_value: float | None = None,
    score_mode: str | None = None,
    public_metadata_csv: str | Path | None = None,
    disable_public_metadata: bool = False,
    private_test_dir: str | Path | None = None,
) -> Path:
    """Predict all locally available test images and fill the remainder."""

    seed_everything(int(config.get("seed", 42)))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if maximum_batches is not None and maximum_batches <= 0:
        raise ValueError("maximum_batches must be positive")
    run_paths = run_paths_from_checkpoint(checkpoint_path)
    if output_path is None:
        output_path = run_paths.predictions / "submission.csv"
    ensure_dir(output_path.parent)
    logger = build_logger(
        f"infer.{run_paths.run_id}",
        run_paths.root / "infer.log",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    checkpoint_config = checkpoint.get("config", config)
    model_config = checkpoint_config.get("model", {})
    data_config = checkpoint_config.get("data", {})
    train_config = config.get("train", {})
    inference_config = config.get("inference", {})
    data_root = Path(data_config.get("root", "data"))
    if private_fill_value is None:
        private_fill_value = float(
            inference_config.get("private_fill_value", 0.0)
        )
    if not 0.0 <= private_fill_value <= 1.0:
        raise ValueError("private_fill_value must be between 0 and 1")
    if score_mode is None:
        score_mode = str(inference_config.get("score_mode", "probability"))
    score_mode = score_mode.lower()
    if score_mode == "prob":
        score_mode = "probability"
    if score_mode not in {"probability", "logit", "rank"}:
        raise ValueError(
            "score_mode must be one of: probability, prob, logit, rank"
        )

    sample_submission_path = data_root / "sample_submission.csv"
    sample_submission = pd.read_csv(sample_submission_path)
    if private_test_dir is None:
        private_test_dir = inference_config.get("private_test_dir")
    frame = build_local_public_test_frame(
        data_root=data_root,
        sample_submission_path=sample_submission_path,
        private_test_dir=private_test_dir,
    )
    if disable_public_metadata:
        public_metadata_csv = None
    elif public_metadata_csv is None:
        public_metadata_csv = inference_config.get("public_metadata_csv")
    frame = merge_public_metadata(
        frame,
        public_metadata_csv,
        type_column=str(data_config.get("type_column", "type")),
        allow_missing_types=private_test_dir is not None,
    )
    frame = attach_document_type_ids(
        frame,
        type_to_id=data_config.get("type_to_id"),
        default_type_id=data_config.get("default_type_id"),
        type_column=str(data_config.get("type_column", "type")),
    )
    dataset = build_public_dataset(
        frame=frame,
        data_root=data_root,
        data_config=data_config,
    )
    batch_size = int(
        inference_config.get(
            "batch_size",
            train_config.get("batch_size", 32),
        )
    )
    num_workers = int(data_config.get("num_workers", 0))
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("Inference batch_size must be positive and num_workers non-negative")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = select_device(
        str(inference_config.get("device", train_config.get("device", "auto")))
    )
    amp_enabled = bool(
        inference_config.get("amp", train_config.get("amp", True))
    )
    model = build_model_from_config(model_config, pretrained_override=False)
    head_residual_scale = float(
        inference_config.get("head_residual_scale", 1.0)
    )
    if not 0.0 <= head_residual_scale <= 1.0:
        raise ValueError("inference.head_residual_scale must be in [0, 1]")
    if head_residual_scale != 1.0:
        if not hasattr(model, "head_residual_inference_scale"):
            raise ValueError(
                "inference.head_residual_scale requires a compatible region MIL model"
            )
        model.head_residual_inference_scale = head_residual_scale
        logger.info("Head residual inference scale: %.4f", head_residual_scale)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info(
        "Locally available test images: %s; device=%s; max_batches=%s; score_mode=%s",
        len(dataset),
        device,
        maximum_batches,
        score_mode,
    )

    prediction_ids: list[str] = []
    prediction_logits: list[float] = []
    debug_rows: list[dict[str, Any]] = []
    save_debug_csv = bool(inference_config.get("save_debug_csv", True))
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if maximum_batches is not None and batch_index >= maximum_batches:
                break
            images = move_images_to_device(batch["image"], device)
            type_ids = batch.get("type_id")
            if isinstance(type_ids, torch.Tensor):
                type_ids = type_ids.to(device, non_blocking=True)
            else:
                type_ids = None
            with autocast_context(device, amp_enabled):
                logits, raw_output = forward_image_logits(model, images, type_ids)
            logits_cpu = logits.float().cpu()
            probabilities = torch.sigmoid(logits_cpu)
            prediction_ids.extend(batch["id"])
            prediction_logits.extend(logits_cpu.tolist())
            if (
                save_debug_csv
                and isinstance(raw_output, dict)
                and "region_probs" in raw_output
            ):
                local_probs = (
                    raw_output.get("local_mil_probs", probabilities)
                    .detach()
                    .float()
                    .cpu()
                )
                global_probs = (
                    raw_output.get("global_probs", probabilities)
                    .detach()
                    .float()
                    .cpu()
                )
                region_probs = raw_output["region_probs"].detach().float().cpu()
                for row_index, image_id in enumerate(batch["id"]):
                    row: dict[str, Any] = {
                        "image_id": image_id,
                        "type": (
                            str(batch["type"][row_index])
                            if "type" in batch
                            else "__GLOBAL_DEFAULT__"
                        ),
                        "type_id": (
                            int(type_ids[row_index].detach().cpu())
                            if type_ids is not None
                            else -1
                        ),
                        "final_logit": float(logits_cpu[row_index]),
                        "final_prob": float(probabilities[row_index]),
                        "local_mil_prob": float(local_probs[row_index]),
                        "global_prob": float(global_probs[row_index]),
                    }
                    for region_index in range(region_probs.shape[1]):
                        row[f"r{region_index + 1}_prob"] = float(
                            region_probs[row_index, region_index]
                        )
                    if "portrait_group_logits" in raw_output:
                        row["portrait_group_logit"] = float(
                            raw_output["portrait_group_logits"][row_index]
                            .detach().float().cpu()
                        )
                        row["text_group_logit"] = float(
                            raw_output["text_group_logits"][row_index]
                            .detach().float().cpu()
                        )
                    for output_key, csv_key in (
                        ("portrait_group_calibrated_logits", "portrait_calibrated_logit"),
                        ("text_group_calibrated_logits", "text_calibrated_logit"),
                        ("type_portrait_log_scale", "type_portrait_log_scale"),
                        ("type_portrait_bias", "type_portrait_bias"),
                        ("type_text_log_scale", "type_text_log_scale"),
                        ("type_text_bias", "type_text_bias"),
                    ):
                        if output_key in raw_output:
                            row[csv_key] = float(
                                raw_output[output_key][row_index]
                                .detach().float().cpu()
                            )
                    debug_rows.append(row)

    logit_series = pd.Series(
        prediction_logits,
        index=prediction_ids,
        dtype="float64",
    )
    if score_mode == "probability":
        score_series = pd.Series(
            torch.sigmoid(
                torch.tensor(prediction_logits, dtype=torch.float32)
            )
            .double()
            .numpy(),
            index=prediction_ids,
            dtype="float64",
        )
    elif score_mode == "logit":
        score_series = logit_series
    else:
        if len(logit_series) <= 1:
            score_series = pd.Series(
                0.0,
                index=prediction_ids,
                dtype="float64",
            )
        else:
            score_series = (
                logit_series.rank(method="average", ascending=True) - 1.0
            ) / (len(logit_series) - 1.0)

    public_predictions = pd.DataFrame(
        {"id": prediction_ids, "label": score_series.to_numpy(dtype=float)}
    )
    if public_predictions["id"].duplicated().any():
        raise RuntimeError("Inference produced duplicate public-test IDs")
    if maximum_batches is None and len(public_predictions) != len(dataset):
        raise RuntimeError("Inference did not cover the complete local dataset")

    submission = sample_submission[["id"]].copy()
    submission["label"] = private_fill_value
    score_by_id = public_predictions.set_index("id")["label"]
    public_mask = submission["id"].isin(score_by_id.index)
    submission.loc[public_mask, "label"] = submission.loc[
        public_mask,
        "id",
    ].map(score_by_id)

    if len(submission) != len(sample_submission):
        raise RuntimeError("Submission row count changed unexpectedly")
    if submission["id"].tolist() != sample_submission["id"].tolist():
        raise RuntimeError("Submission ID order differs from sample submission")
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains missing labels")
    if score_mode != "logit" and not submission["label"].between(0.0, 1.0).all():
        raise RuntimeError("Submission probabilities fall outside [0, 1]")

    submission.to_csv(output_path, index=False)
    if debug_rows and save_debug_csv:
        if output_path.stem == "submission":
            debug_path = output_path.with_name("public_debug.csv")
        else:
            debug_path = output_path.with_name(f"{output_path.stem}_debug.csv")
        debug_frame = pd.DataFrame(debug_rows)
        debug_frame["output_score"] = debug_frame["image_id"].map(score_series)
        debug_frame.to_csv(debug_path, index=False)
        logger.info("Wrote highres MIL debug predictions to %s", debug_path)
    logger.info(
        "Wrote complete submission with %s rows: %s predicted public IDs, "
        "%s placeholder IDs (fill=%.6f) to %s",
        len(submission),
        len(public_predictions),
        len(submission) - len(public_predictions),
        private_fill_value,
        output_path,
    )
    if maximum_batches is not None:
        logger.warning(
            "Debug max-batches is active. Unprocessed public-test IDs also "
            "retain the placeholder value; do not submit this debug file."
        )
    return output_path


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    run_inference(
        config,
        args.checkpoint,
        args.output,
        maximum_batches=args.max_batches,
        private_fill_value=args.private_fill_value,
        score_mode=args.score_mode,
        public_metadata_csv=args.public_metadata_csv,
        disable_public_metadata=args.disable_public_metadata,
        private_test_dir=args.private_test_dir,
    )


if __name__ == "__main__":
    main()
