"""Audit validation scores for leakage and shortcut behavior.

This command reconstructs the validation split stored in a checkpoint, writes
one prediction per validation image, and reports metrics for useful slices.
It is intended for diagnostics, not model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import (
    FREUIDDataset,
    build_transforms,
    leave_one_type_out_split,
    stratified_group_train_validation_split,
    stratified_train_validation_split,
)
from .metrics import compute_binary_metrics
from .model import build_convnext_tiny
from .train import autocast_context, select_device
from .utils import ensure_dir, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit a FREUID checkpoint on its validation split"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--hash-csv",
        type=Path,
        default=Path("outputs/shared/train_perceptual_hashes.csv"),
        help="Optional ID-to-pHash table used to identify seen templates.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/shared/validation_audits"),
    )
    return parser.parse_args()


def reconstruct_split(
    frame: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the exact metadata split described by checkpoint config."""

    data_config = config.get("data", {})
    train_config = config.get("train", {})
    split_method = str(data_config.get("split_method", "stratified"))
    seed = int(config.get("seed", 42))
    if split_method == "stratified":
        split = stratified_train_validation_split(
            frame,
            validation_fraction=float(
                train_config.get("validation_fraction", 0.2)
            ),
            seed=seed,
        )
    elif split_method == "stratified_group":
        group_csv = Path(data_config["group_csv"])
        group_column = str(data_config.get("group_column", "group"))
        group_frame = pd.read_csv(group_csv, usecols=["id", group_column])
        group_by_id = group_frame.set_index("id")[group_column]
        groups = frame["id"].map(group_by_id)
        if groups.isna().any():
            raise ValueError("Group table does not cover every training ID")
        split = stratified_group_train_validation_split(
            frame,
            groups=groups,
            n_splits=int(data_config.get("group_n_splits", 5)),
            fold=int(data_config.get("group_fold", 0)),
            seed=seed,
        )
    elif split_method == "leave_one_type_out":
        split = leave_one_type_out_split(
            frame,
            validation_type=str(data_config["validation_type"]),
            type_column=str(data_config.get("type_column", "type")),
        )
    else:
        raise ValueError(f"Unknown split_method: {split_method}")
    return split.train, split.validation


def safe_metrics(frame: pd.DataFrame) -> dict[str, float | int | None]:
    """Compute metrics for a slice, returning nulls for one-class slices."""

    result: dict[str, float | int | None] = {
        "count": len(frame),
        "attacks": int(frame["label"].sum()),
    }
    if frame["label"].nunique() < 2:
        result.update(
            {
                "auc": None,
                "audet": None,
                "apcer_at_1pct_bpcer": None,
                "freuid": None,
                "bpcer": None,
                "threshold": None,
            }
        )
        return result
    result.update(
        compute_binary_metrics(frame["label"], frame["score"])
    )
    return result


def build_slice_report(predictions: pd.DataFrame) -> dict[str, Any]:
    """Summarize full validation and leakage-relevant metadata slices."""

    report: dict[str, Any] = {"overall": safe_metrics(predictions)}
    for column in ("phash_seen_in_train", "type", "is_digital"):
        if column not in predictions:
            continue
        report[column] = {
            str(value): safe_metrics(group)
            for value, group in predictions.groupby(column, dropna=False)
        }
    return report


@torch.inference_mode()
def predict_validation(
    checkpoint_path: Path,
    hash_csv: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run checkpoint inference on its reconstructed validation rows."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint["config"]
    seed_everything(int(config.get("seed", 42)))
    data_config = config.get("data", {})
    train_config = config.get("train", {})
    model_config = config.get("model", {})

    source_frame = pd.read_csv(data_config.get("train_csv", "data/train_labels.csv"))
    train_frame, validation_frame = reconstruct_split(source_frame, config)
    dataset = FREUIDDataset(
        frame=validation_frame,
        data_root=data_config.get("root", "data"),
        transform=build_transforms(
            int(data_config.get("image_size", 224)),
            training=False,
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(train_config.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(data_config.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    device = select_device(str(train_config.get("device", "auto")))
    model = build_convnext_tiny(
        model_name=str(model_config.get("name", "convnext_tiny.fb_in1k")),
        pretrained=False,
        num_classes=int(model_config.get("num_classes", 1)),
        weights_cache_dir=model_config.get(
            "weights_cache_dir",
            "outputs/shared/model_cache",
        ),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    amp_enabled = bool(train_config.get("amp", True))

    ids: list[str] = []
    scores: list[float] = []
    losses: list[float] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            logits = model(images).squeeze(1)
            batch_losses = criterion(logits, targets)
        ids.extend(batch["id"])
        # Use raw FP32 logits for exact ROC ordering. FP16 sigmoid can round
        # many confident samples to exactly 1.0 and corrupt low-FPR metrics.
        scores.extend(logits.float().cpu().tolist())
        losses.extend(batch_losses.float().cpu().tolist())

    score_frame = pd.DataFrame({"id": ids, "score": scores, "loss": losses})
    predictions = validation_frame.merge(
        score_frame,
        on="id",
        how="left",
        validate="one_to_one",
    )
    if predictions["score"].isna().any():
        raise RuntimeError("Some validation rows did not receive predictions")

    if hash_csv.is_file():
        hashes = pd.read_csv(hash_csv, usecols=["id", "phash"])
        predictions = predictions.merge(
            hashes,
            on="id",
            how="left",
            validate="one_to_one",
        )
        train_hashes = set(
            train_frame[["id"]]
            .merge(hashes, on="id", how="left")["phash"]
            .dropna()
        )
        predictions["phash_seen_in_train"] = predictions["phash"].isin(
            train_hashes
        )

    report = build_slice_report(predictions)
    report["checkpoint"] = str(checkpoint_path)
    report["checkpoint_epoch"] = int(checkpoint["epoch"]) + 1
    report["checkpoint_step"] = checkpoint.get("step")
    report["split_method"] = str(
        config.get("data", {}).get("split_method", "stratified")
    )
    return predictions, report


def main() -> None:
    args = parse_args()
    predictions, report = predict_validation(
        checkpoint_path=args.checkpoint,
        hash_csv=args.hash_csv,
    )
    output_directory = ensure_dir(args.output_dir / args.checkpoint.parent.parent.name)
    predictions_path = output_directory / "validation_predictions.csv"
    report_path = output_directory / "slice_metrics.json"
    predictions.to_csv(predictions_path, index=False)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {predictions_path}")
    print(f"Wrote {report_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
