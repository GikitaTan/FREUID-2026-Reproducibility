"""Linear calibration over frozen E023 region/group/image logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from .dataset import (
    FREUIDDataset,
    build_highres_patch_transforms,
    build_transforms,
    leave_one_type_out_split,
    stratified_group_train_validation_split,
    stratified_train_validation_split,
)
from .infer import build_local_public_test_frame, build_public_dataset
from .metrics import compute_binary_metrics
from .model import build_model_from_config
from .train import autocast_context, extract_image_logits, select_device
from .utils import (
    ensure_dir,
    load_yaml,
    sanitize_run_name,
    save_yaml,
    seed_everything,
)


FEATURE_COLUMNS = [
    "r1_logit",
    "r2_logit",
    "r3_logit",
    "r4_logit",
    "r5_logit",
    "r6_logit",
    "portrait_group_logit",
    "text_group_logit",
    "final_logit",
]


class LinearCalibrator(nn.Module):
    """Single affine layer over frozen logits/features."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a linear logit calibrator")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reuse-logits", action="store_true")
    return parser.parse_args()


def split_train_validation_frames(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_config = config.get("data", {})
    train_config = config.get("train", {})
    frame = pd.read_csv(data_config.get("train_csv", "data/train_labels.csv"))
    split_method = str(data_config.get("split_method", "stratified"))
    seed = int(config.get("seed", 42))
    if split_method == "stratified":
        split = stratified_train_validation_split(
            frame,
            validation_fraction=float(train_config.get("validation_fraction", 0.2)),
            seed=seed,
        )
    elif split_method == "stratified_group":
        group_csv = data_config.get("group_csv")
        if group_csv is None:
            raise ValueError("data.group_csv is required for stratified_group")
        group_column = str(data_config.get("group_column", "group"))
        group_frame = pd.read_csv(group_csv, usecols=["id", group_column])
        group_by_id = group_frame.set_index("id")[group_column]
        groups = frame["id"].map(group_by_id)
        if groups.isna().any():
            raise ValueError(f"group_csv is missing {int(groups.isna().sum())} IDs")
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


def build_labeled_dataset(
    frame: pd.DataFrame,
    data_root: Path,
    data_config: dict[str, Any],
) -> FREUIDDataset:
    input_mode = str(data_config.get("input_mode", "rgb"))
    image_size = int(data_config.get("image_size", 224))
    if input_mode == "rgb":
        transform = build_transforms(image_size, training=False, augmentation="none")
    elif input_mode == "highres_patch":
        highres_config = data_config.get("highres", {})
        transform = build_highres_patch_transforms(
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
        )
    else:
        raise ValueError(f"Unsupported calibrator input_mode: {input_mode}")
    return FREUIDDataset(
        frame=frame,
        data_root=data_root,
        transform=transform,
        label_column="label",
    )


@torch.inference_mode()
def extract_logits_for_dataset(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    amp_enabled: bool,
) -> pd.DataFrame:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    rows: list[dict[str, Any]] = []
    model.eval()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            output = model(images)
        image_logits = extract_image_logits(output).detach().float().cpu()
        region_logits = output["region_logits"].detach().float().cpu()
        group_logits = output["group_logits"].detach().float().cpu()
        labels = batch.get("label")
        for row_index, image_id in enumerate(batch["id"]):
            row: dict[str, Any] = {
                "image_id": str(image_id),
                "label": (
                    float(labels[row_index].detach().cpu())
                    if labels is not None
                    else np.nan
                ),
                "split": split,
                "portrait_group_logit": float(group_logits[row_index, 0]),
                "text_group_logit": float(group_logits[row_index, 1]),
                "final_logit": float(image_logits[row_index]),
            }
            for region_index in range(region_logits.shape[1]):
                row[f"r{region_index + 1}_logit"] = float(
                    region_logits[row_index, region_index]
                )
            rows.append(row)
    return pd.DataFrame(rows)[["image_id", "label", "split", *FEATURE_COLUMNS]]


def load_frozen_model(
    config: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint.get("config", config)
    model = build_model_from_config(
        checkpoint_config.get("model", config.get("model", {})),
        pretrained_override=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def standardize_from_train(
    train_features: np.ndarray,
    *others: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    if train_features.ndim != 2 or len(train_features) == 0:
        raise ValueError("Training features must be a non-empty 2D array")
    if not np.isfinite(train_features).all() or any(
        not np.isfinite(array).all() for array in others
    ):
        raise ValueError("Calibrator features must all be finite")
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        (train_features - mean) / std,
        [(array - mean) / std for array in others],
        mean.squeeze(0),
        std.squeeze(0),
    )


def validate_logits_frame(frame: pd.DataFrame) -> None:
    """Validate freshly extracted or reused calibrator logits."""

    required_columns = {"image_id", "label", "split", *FEATURE_COLUMNS}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Logits frame is missing columns: {missing_columns}")
    unexpected_splits = set(frame["split"].dropna().astype(str)) - {
        "train",
        "val",
        "public",
    }
    if unexpected_splits:
        raise ValueError(f"Logits frame has unknown splits: {sorted(unexpected_splits)}")
    for split in ("train", "val", "public"):
        split_frame = frame[frame["split"] == split]
        if split_frame.empty:
            raise ValueError(f"Logits frame has no {split} rows")
        if split_frame["image_id"].astype(str).duplicated().any():
            raise ValueError(f"Logits frame has duplicate IDs in split {split}")
    labeled = frame[frame["split"].isin(["train", "val"])]
    if labeled["label"].isna().any() or not labeled["label"].isin([0, 1]).all():
        raise ValueError("Train/validation labels must be binary and non-missing")
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("Logits frame contains non-finite feature values")


def evaluate_logits(labels: np.ndarray, logits: np.ndarray, loss: float) -> dict[str, float]:
    metrics = {"loss": float(loss)}
    metrics.update(compute_binary_metrics(labels.astype(int).tolist(), logits.tolist()))
    return metrics


def train_calibrator(
    logits_frame: pd.DataFrame,
    run_dir: Path,
    config: dict[str, Any],
) -> tuple[LinearCalibrator, np.ndarray, np.ndarray, pd.DataFrame]:
    calibrator_config = config.get("calibrator", {})
    device = select_device(str(calibrator_config.get("device", config.get("train", {}).get("device", "cuda"))))
    batch_size = int(calibrator_config.get("batch_size", 4096))
    epochs = int(calibrator_config.get("epochs", 30))
    early_stop = int(calibrator_config.get("early_stop", 5))
    lr = float(calibrator_config.get("lr", 1e-3))
    weight_decay = float(calibrator_config.get("weight_decay", 1e-4))
    if batch_size <= 0 or epochs <= 0 or early_stop < 0:
        raise ValueError("calibrator batch_size and epochs must be positive; early_stop must be non-negative")
    if lr <= 0.0 or weight_decay < 0.0:
        raise ValueError("calibrator lr must be positive and weight_decay non-negative")

    validate_logits_frame(logits_frame)

    train_frame = logits_frame[logits_frame["split"] == "train"].copy()
    validation_frame = logits_frame[logits_frame["split"] == "val"].copy()
    train_x_raw = train_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    val_x_raw = validation_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    train_y = train_frame["label"].to_numpy(dtype=np.float32)
    val_y = validation_frame["label"].to_numpy(dtype=np.float32)
    train_x, (val_x,), mean, std = standardize_from_train(train_x_raw, val_x_raw)

    train_dataset = TensorDataset(
        torch.from_numpy(train_x.astype(np.float32)),
        torch.from_numpy(train_y.astype(np.float32)),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = LinearCalibrator(len(FEATURE_COLUMNS)).to(device)
    final_logit_index = FEATURE_COLUMNS.index("final_logit")
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.fill_(float(mean[final_logit_index]))
        model.linear.weight[0, final_logit_index] = float(std[final_logit_index])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    val_x_tensor = torch.from_numpy(val_x.astype(np.float32)).to(device)
    val_y_tensor = torch.from_numpy(val_y.astype(np.float32)).to(device)

    calibrator_dir = ensure_dir(run_dir / "calibrator")
    save_every_epoch = bool(calibrator_config.get("save_every_epoch", False))
    prediction_checkpoint = str(
        calibrator_config.get("prediction_checkpoint", "best")
    ).lower()
    if prediction_checkpoint not in {"best", "last"}:
        raise ValueError("calibrator prediction_checkpoint must be 'best' or 'last'")

    best_state: dict[str, Any] | None = None
    last_state: dict[str, Any] | None = None
    best_val_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * labels.numel()
            total_samples += labels.numel()

        model.eval()
        with torch.inference_mode():
            val_logits_tensor = model(val_x_tensor)
            val_loss = criterion(val_logits_tensor, val_y_tensor)
            val_logits = val_logits_tensor.detach().float().cpu().numpy()
        train_loss = total_loss / max(total_samples, 1)
        val_metrics = evaluate_logits(val_y, val_logits, float(val_loss.detach().cpu()))
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_auc": val_metrics["auc"],
            "val_audet": val_metrics["audet"],
            "val_apcer_at_1pct_bpcer": val_metrics["apcer_at_1pct_bpcer"],
            "val_freuid": val_metrics["freuid"],
            "val_bpcer": val_metrics["bpcer"],
            "val_threshold": val_metrics["threshold"],
        }
        history.append(row)
        print(
            "epoch={epoch:02d} train_loss={train_loss:.6f} "
            "val_loss={val_loss:.6f} val_freuid={val_freuid:.8g} "
            "val_auc={val_auc:.6f}".format(**row),
            flush=True,
        )
        last_state = {
            "model": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
            "epoch": epoch,
            "feature_columns": FEATURE_COLUMNS,
            "standardize_mean": mean,
            "standardize_std": std,
            "config": config,
            "metrics": row,
        }
        if save_every_epoch:
            torch.save(last_state, calibrator_dir / f"epoch_{epoch:03d}.pt")
        if row["val_loss"] < best_val_loss - 1e-8:
            best_val_loss = row["val_loss"]
            stale_epochs = 0
            best_state = {
                "model": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "epoch": epoch,
                "feature_columns": FEATURE_COLUMNS,
                "standardize_mean": mean,
                "standardize_std": std,
                "config": config,
            }
        elif early_stop > 0:
            stale_epochs += 1
            if stale_epochs >= early_stop:
                break

    if best_state is None or last_state is None:
        raise RuntimeError("Calibrator did not produce a best state")
    torch.save(best_state, calibrator_dir / "best.pt")
    torch.save(last_state, calibrator_dir / "last.pt")
    selected_state = last_state if prediction_checkpoint == "last" else best_state
    model.load_state_dict(selected_state["model"])
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(calibrator_dir / "metrics.csv", index=False)
    with (calibrator_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "best_epoch": int(best_state["epoch"]),
                "best_val_loss": best_val_loss,
                "last_epoch": int(last_state["epoch"]),
                "prediction_checkpoint": prediction_checkpoint,
                "features": FEATURE_COLUMNS,
            },
            stream,
            indent=2,
        )
    return model, mean, std, history_frame


@torch.inference_mode()
def write_predictions(
    model: LinearCalibrator,
    mean: np.ndarray,
    std: np.ndarray,
    logits_frame: pd.DataFrame,
    run_dir: Path,
    config: dict[str, Any],
) -> None:
    device = next(model.parameters()).device
    predictions_dir = ensure_dir(run_dir / "predictions")

    features = logits_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    features = (features - mean[None, :]) / std[None, :]
    logits = model(torch.from_numpy(features.astype(np.float32)).to(device))
    logits_np = logits.detach().float().cpu().numpy()
    probs_np = torch.sigmoid(torch.from_numpy(logits_np)).numpy()
    debug_frame = logits_frame.copy()
    debug_frame["calibrated_logit"] = logits_np
    debug_frame["calibrated_prob"] = probs_np
    debug_frame.to_csv(predictions_dir / "calibrated_logits_debug.csv", index=False)

    validation_frame = debug_frame[debug_frame["split"] == "val"].copy()
    validation_metrics = compute_binary_metrics(
        validation_frame["label"].astype(int).tolist(),
        validation_frame["calibrated_logit"].tolist(),
    )
    with (predictions_dir / "validation_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(validation_metrics, stream, indent=2)

    data_config = config.get("data", {})
    data_root = Path(data_config.get("root", "data"))
    sample_submission = pd.read_csv(data_root / "sample_submission.csv")
    public_frame = debug_frame[debug_frame["split"] == "public"].copy()
    public_predictions = pd.DataFrame(
        {
            "id": public_frame["image_id"].astype(str),
            "label": public_frame["calibrated_prob"].astype(float),
        }
    )
    if public_predictions["id"].duplicated().any():
        raise RuntimeError("Calibrator produced duplicate public IDs")
    local_public = build_local_public_test_frame(
        data_root,
        data_root / "sample_submission.csv",
    )
    if set(public_predictions["id"]) != set(local_public["id"]):
        raise RuntimeError("Calibrator public logits do not cover the local test set")
    if not public_predictions["label"].between(0.0, 1.0).all():
        raise RuntimeError("Calibrator produced probabilities outside [0, 1]")
    if sample_submission["id"].duplicated().any():
        raise ValueError("Sample submission contains duplicate IDs")
    submission = sample_submission[["id"]].copy()
    private_fill_value = float(
        config.get("inference", {}).get("private_fill_value", 0.0)
    )
    if not 0.0 <= private_fill_value <= 1.0:
        raise ValueError("inference.private_fill_value must be between 0 and 1")
    submission["label"] = private_fill_value
    score_by_id = public_predictions.set_index("id")["label"]
    public_mask = submission["id"].isin(score_by_id.index)
    submission.loc[public_mask, "label"] = submission.loc[public_mask, "id"].map(score_by_id)
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains missing labels")
    submission.to_csv(predictions_dir / "submission.csv", index=False)
    public_frame.to_csv(predictions_dir / "public_calibrated_debug.csv", index=False)


def run(config: dict[str, Any], checkpoint_path: Path, run_id: str, reuse_logits: bool) -> Path:
    seed_everything(int(config.get("seed", 42)))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    output_root = Path(config.get("output", {}).get("root", "outputs"))
    run_dir = ensure_dir(output_root / "runs" / sanitize_run_name(run_id))
    ensure_dir(run_dir / "logits")
    ensure_dir(run_dir / "predictions")
    save_yaml(config, run_dir / "config.yaml")

    logits_path = run_dir / "logits" / "e023008_train_val_public_logits.csv"
    if reuse_logits and logits_path.is_file():
        logits_frame = pd.read_csv(logits_path)
    else:
        device = select_device(str(config.get("inference", {}).get("device", config.get("train", {}).get("device", "cuda"))))
        model = load_frozen_model(config, checkpoint_path, device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_config = checkpoint.get("config", config)
        data_config = checkpoint_config.get("data", config.get("data", {}))
        train_config = checkpoint_config.get("train", config.get("train", {}))
        inference_config = config.get("inference", {})
        data_root = Path(data_config.get("root", "data"))
        train_frame, validation_frame = split_train_validation_frames(checkpoint_config)
        batch_size = int(inference_config.get("extract_batch_size", inference_config.get("batch_size", 10)))
        num_workers = int(data_config.get("num_workers", 0))
        amp_enabled = bool(inference_config.get("amp", train_config.get("amp", True)))

        train_dataset = build_labeled_dataset(train_frame, data_root, data_config)
        validation_dataset = build_labeled_dataset(validation_frame, data_root, data_config)
        public_frame = build_local_public_test_frame(
            data_root=data_root,
            sample_submission_path=data_root / "sample_submission.csv",
        )
        public_dataset = build_public_dataset(public_frame, data_root, data_config)

        frames = []
        for split, dataset in (
            ("train", train_dataset),
            ("val", validation_dataset),
            ("public", public_dataset),
        ):
            print(f"extract split={split} rows={len(dataset)}", flush=True)
            frames.append(
                extract_logits_for_dataset(
                    model=model,
                    dataset=dataset,
                    split=split,
                    device=device,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    amp_enabled=amp_enabled,
                )
            )
        logits_frame = pd.concat(frames, ignore_index=True)
        logits_frame.to_csv(logits_path, index=False)

    validate_logits_frame(logits_frame)
    model, mean, std, _ = train_calibrator(logits_frame, run_dir, config)
    write_predictions(model, mean, std, logits_frame, run_dir, config)
    return run_dir


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    run_dir = run(
        config=config,
        checkpoint_path=args.checkpoint,
        run_id=args.run_id,
        reuse_logits=args.reuse_logits,
    )
    print(f"run_dir={run_dir}", flush=True)


if __name__ == "__main__":
    main()
