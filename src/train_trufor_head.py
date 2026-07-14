"""Train only TruFor's image-level classifier and build a submission.

The frozen TruFor body is evaluated once to cache the eight statistics consumed
by the official detection MLP. No pixel masks or localization losses are used.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from .metrics import compute_binary_metrics
from .utils import load_yaml, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze TruFor and train only its image-level classifier"
    )
    parser.add_argument(
        "stage",
        choices=("features", "train", "infer", "all"),
        nargs="?",
        default="all",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/trufor_head.yaml"),
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-test-images", type=int)
    parser.add_argument(
        "--rebuild-features",
        action="store_true",
        help="Discard matching feature caches and extract them again.",
    )
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


class TruForImageDataset(Dataset):
    def __init__(self, paths: list[Path], image_size: int) -> None:
        self.paths = paths
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (self.image_size, self.image_size))
            left = (self.image_size - image.width) // 2
            top = (self.image_size - image.height) // 2
            canvas.paste(image, (left, top))
            array = np.asarray(canvas, dtype=np.uint8)
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).float() / 256.0
        return tensor, path.stem


def load_frozen_trufor(
    source_dir: Path,
    weights_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, torch.Tensor], dict[str, Any]]:
    source_dir = source_dir.resolve()
    weights_path = weights_path.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"TruFor source directory not found: {source_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"TruFor checkpoint not found: {weights_path}")

    sys.path.insert(0, str(source_dir))
    previous_directory = Path.cwd()
    try:
        os.chdir(source_dir)
        from lib.config import config
        from lib.utils import get_model

        config.defrost()
        config.merge_from_file("lib/config/trufor_ph3.yaml")
        config.freeze()
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        model = get_model(config)
        model.load_state_dict(checkpoint["state_dict"])
    finally:
        os.chdir(previous_directory)

    for parameter in model.parameters():
        parameter.requires_grad = False
    model.to(device).eval()
    head_state = {
        key: value.detach().cpu().clone()
        for key, value in model.detection.state_dict().items()
    }
    metadata = {
        "checkpoint": str(weights_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "trainable_body_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    return model, head_state, metadata


class DetectionFeatureHook:
    def __init__(self, detection_head: nn.Module) -> None:
        self.features: torch.Tensor | None = None
        self.handle = detection_head.register_forward_pre_hook(self._capture)

    def _capture(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        self.features = inputs[0].detach()

    def close(self) -> None:
        self.handle.remove()


def save_feature_cache(
    path: Path,
    ids: list[str],
    features: list[list[float]],
    metadata: dict[str, Any],
) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        ids=np.asarray(ids),
        features=np.asarray(features, dtype=np.float32),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    temporary.replace(path)


def read_feature_cache(path: Path) -> tuple[list[str], list[list[float]], dict[str, Any]]:
    if not path.is_file():
        return [], [], {}
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"].astype(str).tolist()
        features = data["features"].astype(np.float32).tolist()
        metadata = json.loads(str(data["metadata"].item()))
    if len(ids) != len(features) or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid feature cache: {path}")
    return ids, features, metadata


def extract_features(
    model: nn.Module,
    paths: list[Path],
    output_path: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    flush_every: int,
    device: torch.device,
    amp_enabled: bool,
    rebuild: bool,
    model_metadata: dict[str, Any],
) -> Path:
    if image_size <= 0 or batch_size <= 0 or flush_every <= 0:
        raise ValueError("image_size, batch_size, and flush_every must be positive")
    cache_metadata = {
        **model_metadata,
        "image_size": image_size,
        "feature_dimension": 8,
    }
    if rebuild and output_path.exists():
        output_path.unlink()

    ids, features, existing_metadata = read_feature_cache(output_path)
    if ids and existing_metadata != cache_metadata:
        raise ValueError(
            f"Feature cache settings differ from the current run: {output_path}. "
            "Use --rebuild-features."
        )
    completed = set(ids)
    pending = [path for path in paths if path.stem not in completed]
    if not pending:
        return output_path

    loader = DataLoader(
        TruForImageDataset(pending, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    hook = DetectionFeatureHook(model.detection)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled and device.type == "cuda"
        else nullcontext()
    )
    since_flush = 0
    try:
        with torch.inference_mode():
            for images, batch_ids in tqdm(loader, desc=f"Features: {output_path.stem}"):
                images = images.to(device, non_blocking=True)
                with autocast:
                    model(images, save_np=False)
                if hook.features is None:
                    raise RuntimeError("TruFor detection feature hook did not run")
                batch_features = hook.features.float().cpu().numpy()
                ids.extend(list(batch_ids))
                features.extend(batch_features.tolist())
                since_flush += len(batch_ids)
                if since_flush >= flush_every:
                    save_feature_cache(output_path, ids, features, cache_metadata)
                    since_flush = 0
    finally:
        hook.close()
    save_feature_cache(output_path, ids, features, cache_metadata)
    return output_path


def build_head(state_dict: dict[str, torch.Tensor] | None = None) -> nn.Sequential:
    head = nn.Sequential(
        nn.Linear(8, 128),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(128, 1),
    )
    if state_dict is not None:
        head.load_state_dict(state_dict)
    return head


def evaluate_head(
    head: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    head.eval()
    with torch.inference_mode():
        logits = head(features.to(device)).squeeze(1)
        loss = criterion(logits, labels.to(device)).item()
        probabilities = torch.sigmoid(logits).cpu().numpy()
    targets = labels.numpy()
    ranking_metrics = compute_binary_metrics(targets, logits.float().cpu().numpy())
    return {
        "loss": float(loss),
        "auc": float(roc_auc_score(targets, probabilities)),
        "log_loss": float(log_loss(targets, probabilities, labels=[0, 1])),
        "accuracy": float(accuracy_score(targets, probabilities >= 0.5)),
        **ranking_metrics,
    }


def train_head(
    config: dict[str, Any],
    train_cache_path: Path,
    head_state: dict[str, torch.Tensor],
    output_dir: Path,
    device: torch.device,
) -> list[Path]:
    ids, feature_rows, _ = read_feature_cache(train_cache_path)
    labels_frame = pd.read_csv(resolve(config["data"]["train_csv"]))
    expected_ids = set(labels_frame["id"])
    if set(ids) != expected_ids:
        raise ValueError(
            "Training feature cache is incomplete. Run the full features stage "
            "before training."
        )
    label_by_id = labels_frame.set_index("id")["label"]
    missing = set(ids) - set(label_by_id.index)
    if missing:
        raise ValueError(f"{len(missing)} cached training IDs have no labels")

    features = torch.tensor(np.asarray(feature_rows), dtype=torch.float32)
    labels = torch.tensor(label_by_id.loc[ids].to_numpy(), dtype=torch.float32)
    train_config = config["train"]
    fold_count = int(train_config.get("folds", 5))
    splitter = StratifiedKFold(
        n_splits=fold_count,
        shuffle=True,
        random_state=int(config["seed"]),
    )
    checkpoint_paths: list[Path] = []
    fold_summaries: list[dict[str, Any]] = []
    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(features, labels.numpy())
    ):
        seed_everything(int(config["seed"]) + fold)
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_features = features[train_indices]
        train_labels = labels[train_indices]
        validation_features = features[validation_indices]
        validation_labels = labels[validation_indices]
        generator = torch.Generator().manual_seed(int(config["seed"]) + fold)
        loader = DataLoader(
            TensorDataset(train_features, train_labels),
            batch_size=int(train_config["batch_size"]),
            shuffle=True,
            generator=generator,
        )
        head = build_head(head_state).to(device)
        pos_weight = None
        if bool(train_config.get("use_pos_weight", True)):
            positives = float(train_labels.sum().item())
            negatives = float(len(train_labels) - positives)
            if positives <= 0 or negatives <= 0:
                raise ValueError("Each training fold must contain both labels")
            pos_weight = torch.tensor([negatives / positives], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=float(train_config["learning_rate"]),
            weight_decay=float(train_config["weight_decay"]),
        )

        best_path = fold_dir / "best_head.pt"
        history_path = fold_dir / "history.csv"
        best_apcer = np.inf
        best_audet = np.inf
        epochs_without_improvement = 0
        records: list[dict[str, float | int]] = []
        for epoch in range(1, int(train_config["epochs"]) + 1):
            head.train()
            running_loss = 0.0
            sample_count = 0
            for batch_features, batch_labels in loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = head(batch_features).squeeze(1)
                loss = criterion(logits, batch_labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(batch_labels)
                sample_count += len(batch_labels)

            metrics = evaluate_head(
                head, validation_features, validation_labels, criterion, device
            )
            record: dict[str, float | int] = {
                "fold": fold,
                "epoch": epoch,
                "train_loss": running_loss / sample_count,
                **{f"val_{key}": value for key, value in metrics.items()},
            }
            records.append(record)
            pd.DataFrame(records).to_csv(history_path, index=False)
            print(
                f"Fold {fold} epoch {epoch:03d}: "
                f"train_loss={record['train_loss']:.6f} "
                f"val_apcer@1%bpcer={metrics['apcer_at_1pct_bpcer']:.6f} "
                f"val_bpcer={metrics['bpcer']:.6f} "
                f"val_audet={metrics['audet']:.6f}"
            )

            apcer = metrics["apcer_at_1pct_bpcer"]
            audet = metrics["audet"]
            improved = apcer < best_apcer or (
                np.isclose(apcer, best_apcer) and audet < best_audet
            )
            if improved:
                best_apcer = apcer
                best_audet = audet
                epochs_without_improvement = 0
                torch.save(
                    {
                        "head_state_dict": copy.deepcopy(head.state_dict()),
                        "fold": fold,
                        "epoch": epoch,
                        "metrics": metrics,
                        "feature_dimension": 8,
                        "image_size": int(config["data"]["image_size"]),
                        "train_count": len(train_indices),
                        "validation_count": len(validation_indices),
                        "selection_metric": "apcer_at_1pct_bpcer",
                        "selection_mode": "min",
                        "tie_break_metric": "audet",
                    },
                    best_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= int(train_config["patience"]):
                    break

        best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        checkpoint_paths.append(best_path)
        fold_summaries.append(
            {
                "fold": fold,
                "checkpoint": str(best_path),
                "epoch": best_checkpoint["epoch"],
                **best_checkpoint["metrics"],
            }
        )

    summary = {
        "fold_count": fold_count,
        "selection_metric": "apcer_at_1pct_bpcer",
        "selection_mode": "min",
        "tie_break_metric": "audet",
        "folds": fold_summaries,
        "mean_apcer_at_1pct_bpcer": float(
            np.mean([item["apcer_at_1pct_bpcer"] for item in fold_summaries])
        ),
        "mean_audet": float(np.mean([item["audet"] for item in fold_summaries])),
        "mean_freuid": float(np.mean([item["freuid"] for item in fold_summaries])),
    }
    (output_dir / "cv_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return checkpoint_paths


def infer_submission(
    config: dict[str, Any],
    test_cache_path: Path,
    checkpoint_paths: list[Path],
    output_dir: Path,
    device: torch.device,
) -> Path:
    ids, feature_rows, _ = read_feature_cache(test_cache_path)
    features = torch.tensor(np.asarray(feature_rows), dtype=torch.float32)
    fold_probabilities: list[np.ndarray] = []
    fold_metadata: list[dict[str, Any]] = []
    for fold, checkpoint_path in enumerate(checkpoint_paths):
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        head = build_head(checkpoint["head_state_dict"]).to(device).eval()
        with torch.inference_mode():
            probabilities = (
                torch.sigmoid(head(features.to(device)).squeeze(1)).cpu().numpy()
            )
        fold_probabilities.append(probabilities)
        fold_scores = pd.DataFrame({"id": ids, "label": probabilities})
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_scores.to_csv(fold_dir / "public_scores.csv", index=False)
        fold_metadata.append(
            {
                "fold": fold,
                "checkpoint": str(checkpoint_path),
                "checkpoint_epoch": checkpoint["epoch"],
                "validation_metrics": checkpoint["metrics"],
                "probability_min": float(probabilities.min()),
                "probability_max": float(probabilities.max()),
                "probability_mean": float(probabilities.mean()),
            }
        )
    probabilities = np.mean(np.stack(fold_probabilities, axis=0), axis=0)

    public_scores = pd.DataFrame({"id": ids, "label": probabilities})
    if public_scores["id"].duplicated().any():
        raise ValueError("Duplicate IDs in public predictions")
    public_scores.to_csv(output_dir / "public_scores.csv", index=False)

    sample = pd.read_csv(resolve(config["data"]["sample_submission"]))
    if sample["id"].duplicated().any():
        raise ValueError("Sample submission contains duplicate IDs")
    score_by_id = public_scores.set_index("id")["label"]
    local_test_ids = {path.stem for path in resolve(config["data"]["test_dir"]).glob("*.jpeg")}
    if set(ids) != local_test_ids:
        raise ValueError(
            "Test feature cache is incomplete. Run the full features stage before inference."
        )
    private_fill_value = float(config["inference"]["private_fill_value"])
    if not 0.0 <= private_fill_value <= 1.0:
        raise ValueError("inference.private_fill_value must be between 0 and 1")
    submission = sample[["id"]].copy()
    submission["label"] = private_fill_value
    public_mask = submission["id"].isin(score_by_id.index)
    submission.loc[public_mask, "label"] = submission.loc[public_mask, "id"].map(score_by_id)
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains missing labels")
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    manifest = {
        "ensemble": "mean_probability",
        "fold_count": len(checkpoint_paths),
        "folds": fold_metadata,
        "public_count": len(public_scores),
        "submission_count": len(submission),
        "private_fill_value": float(config["inference"]["private_fill_value"]),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_mean": float(probabilities.mean()),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return submission_path


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    seed_everything(int(config["seed"]))
    device = torch.device(args.device)
    output_dir = resolve(config["output"]["root"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cache_path = output_dir / "train_features.npz"
    test_cache_path = output_dir / "test_features.npz"
    head_state: dict[str, torch.Tensor] | None = None

    if args.stage in ("features", "all"):
        train_paths = sorted(resolve(config["data"]["train_dir"]).glob("*.jpeg"))
        test_paths = sorted(resolve(config["data"]["test_dir"]).glob("*.jpeg"))
        if args.max_train_images is not None:
            train_paths = train_paths[: args.max_train_images]
        if args.max_test_images is not None:
            test_paths = test_paths[: args.max_test_images]
        if not train_paths or not test_paths:
            raise FileNotFoundError("Training or test JPEG files were not found")
        model, head_state, model_metadata = load_frozen_trufor(
            resolve(config["model"]["source_dir"]),
            resolve(config["model"]["weights"]),
            device,
        )
        feature_config = config["features"]
        extract_features(
            model,
            train_paths,
            train_cache_path,
            int(config["data"]["image_size"]),
            int(feature_config["batch_size"]),
            int(config["data"]["num_workers"]),
            int(feature_config["flush_every"]),
            device,
            bool(feature_config["amp"]),
            args.rebuild_features,
            model_metadata,
        )
        extract_features(
            model,
            test_paths,
            test_cache_path,
            int(config["data"]["image_size"]),
            int(feature_config["batch_size"]),
            int(config["data"]["num_workers"]),
            int(feature_config["flush_every"]),
            device,
            bool(feature_config["amp"]),
            args.rebuild_features,
            model_metadata,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fold_count = int(config["train"].get("folds", 5))
    checkpoint_paths = [
        output_dir / f"fold_{fold}" / "best_head.pt"
        for fold in range(fold_count)
    ]
    if args.stage in ("train", "all"):
        if head_state is None:
            frozen_model, head_state, _ = load_frozen_trufor(
                resolve(config["model"]["source_dir"]),
                resolve(config["model"]["weights"]),
                device,
            )
            del frozen_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        checkpoint_paths = train_head(
            config, train_cache_path, head_state, output_dir, device
        )
    if args.stage in ("infer", "all"):
        missing_checkpoints = [
            path for path in checkpoint_paths if not path.is_file()
        ]
        if missing_checkpoints:
            raise FileNotFoundError(
                f"Missing fold checkpoints: {missing_checkpoints}"
            )
        submission_path = infer_submission(
            config, test_cache_path, checkpoint_paths, output_dir, device
        )
        print(f"Wrote submission: {submission_path}")


if __name__ == "__main__":
    started_at = time.time()
    main()
    print(f"Elapsed: {time.time() - started_at:.1f}s")
