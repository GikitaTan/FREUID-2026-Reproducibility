"""Reproduce classification-only EdgeDoc on FREUID.

The pipeline has four resumable stages:

1. Cache full-resolution [green, Noiseprint++] inputs.
2. Train one model with one stratified train/validation split.
3. Infer probabilities for the public test images.
4. Build public_scores.csv and submission.csv in the existing project format.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .edgedoc_model import EdgeDocClassifier
from .metrics import compute_binary_metrics
from .utils import append_jsonl, load_yaml, seed_everything


def log_stage(message: str) -> None:
    print(f"[edgedoc] {time.strftime('%Y-%m-%d %H:%M:%S')} {message}", file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache Noiseprint++, train classification-only EdgeDoc, and infer"
    )
    parser.add_argument(
        "stage",
        choices=("cache-train", "cache-test", "cache", "train", "infer", "all"),
        nargs="?",
        default="all",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/edgedoc.yaml")
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-test-images", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument(
        "--allow-partial-cache",
        action="store_true",
        help="Allow smoke tests to train or infer from an intentionally partial cache.",
    )
    pretrained = parser.add_mutually_exclusive_group()
    pretrained.add_argument("--pretrained", dest="pretrained", action="store_true")
    pretrained.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=None)
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def atomic_npz(path: Path, compressed: bool = True, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        if compressed:
            np.savez_compressed(handle, **arrays)
        else:
            np.savez(handle, **arrays)
    temporary.replace(path)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def build_noiseprint_model(
    source_dir: Path, weights_path: Path, device: torch.device
) -> nn.Module:
    """Load only TruFor's 17-layer Noiseprint++ DnCNN."""

    log_stage("loading Noiseprint++ model")
    source_dir = source_dir.resolve()
    weights_path = weights_path.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"TruFor source directory not found: {source_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Noiseprint++ weights not found: {weights_path}")

    sys.path.insert(0, str(source_dir))
    from lib.models.DnCNN import make_net

    model = make_net(
        3,
        kernels=[3] * 17,
        features=[64] * 16 + [1],
        bns=[False] + [True] * 15 + [False],
        acts=["relu"] * 16 + ["linear"],
        dilats=[1] * 17,
        bn_momentum=0.1,
        padding=1,
    )
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["network"])
    log_stage("Noiseprint++ model loaded")
    return model.to(device).eval()


def find_existing_noiseprint(
    image_id: str, directories: Iterable[Path]
) -> Path | None:
    names = (
        f"{image_id}_noiseprint.npy",
        f"{image_id}.npy",
        f"{image_id}_noiseprint.npz",
        f"{image_id}.npz",
    )
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def read_noiseprint(path: Path, channel: int) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "noiseprint" in archive:
                array = archive["noiseprint"]
            elif "arr_0" in archive:
                array = archive["arr_0"]
            else:
                array = archive[archive.files[0]]
    else:
        array = np.load(path, allow_pickle=False)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        if array.shape[0] <= 4 and 0 <= channel < array.shape[0]:
            array = array[channel]
        elif array.shape[-1] <= 4 and 0 <= channel < array.shape[-1]:
            array = array[..., channel]
        else:
            raise ValueError(f"Noiseprint channel {channel} is invalid for {path}")
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D Noiseprint map in {path}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Noiseprint map contains non-finite values: {path}")
    return array


def extract_noiseprint(
    model: nn.Module,
    rgb: np.ndarray,
    device: torch.device,
    amp_enabled: bool,
) -> np.ndarray:
    tensor = (
        torch.from_numpy(rgb.transpose(2, 0, 1).copy())
        .float()
        .unsqueeze(0)
        .to(device)
        / 256.0
    )
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled and device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        noiseprint = model(tensor)
    return noiseprint[0, 0].float().cpu().numpy()


def cache_frame(
    frame: pd.DataFrame,
    image_dir: Path,
    cache_dir: Path,
    config: dict[str, Any],
    device: torch.device,
    max_images: int | None,
    split_name: str,
) -> Path:
    log_stage(f"cache_frame start split={split_name} rows={len(frame)}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if max_images is not None:
        frame = frame.iloc[:max_images].copy()

    noiseprint_config = config["noiseprint"]
    cache_config = config.get("cache", {})
    amp_enabled = bool(noiseprint_config.get("amp", False))
    existing_directories = [
        resolve(directory) for directory in noiseprint_config.get("existing_dirs", [])
    ]
    noiseprint_channel = int(noiseprint_config.get("channel", 0))
    index_flush_every = int(cache_config.get("index_flush_every", 250))
    if index_flush_every <= 0:
        raise ValueError("cache.index_flush_every must be positive")
    model: nn.Module | None = None
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    log_stage(f"scanning existing cache ids in {cache_dir}")
    existing_cache_ids = {
        path.stem for path in cache_dir.glob("*.npz") if path.is_file()
    }
    log_stage(f"existing cache ids loaded split={split_name} count={len(existing_cache_ids)}")
    cache_format = (
        "compressed float16 NPZ"
        if bool(cache_config.get("compressed", False))
        else "uncompressed float16 NPZ"
    )

    for row in tqdm(
        frame.itertuples(index=False),
        total=len(frame),
        desc=f"Cache {split_name}",
        unit="image",
    ):
        image_id = str(row.id)
        output_path = cache_dir / f"{image_id}.npz"
        try:
            if image_id in existing_cache_ids:
                records.append(
                    {
                        "id": image_id,
                        "path": str(output_path),
                        "cached": True,
                    }
                )
                continue

            image_path = image_dir / f"{image_id}.jpeg"
            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found: {image_path}")
            rgb = load_rgb(image_path)

            existing_noiseprint = find_existing_noiseprint(
                image_id,
                existing_directories,
            )
            if existing_noiseprint is not None:
                noiseprint = read_noiseprint(
                    existing_noiseprint,
                    channel=noiseprint_channel,
                )
                noiseprint_source = str(existing_noiseprint)
            else:
                if model is None:
                    model = build_noiseprint_model(
                        resolve(noiseprint_config["source_dir"]),
                        resolve(noiseprint_config["weights"]),
                        device,
                    )
                noiseprint = extract_noiseprint(model, rgb, device, amp_enabled)
                noiseprint_source = "generated"

            if noiseprint.shape != rgb.shape[:2]:
                raise ValueError(
                    f"Shape mismatch for {image_id}: RGB {rgb.shape[:2]}, "
                    f"Noiseprint {noiseprint.shape}"
                )
            green = rgb[:, :, 1].astype(np.float32) / 256.0
            edgedoc_input = np.stack((green, noiseprint), axis=0).astype(np.float16)
            atomic_npz(
                output_path,
                compressed=bool(cache_config.get("compressed", False)),
                input=edgedoc_input,
            )
            existing_cache_ids.add(image_id)
            records.append(
                {
                    "id": image_id,
                    "path": str(output_path),
                    "shape": list(edgedoc_input.shape),
                    "noiseprint_source": noiseprint_source,
                }
            )
        except Exception as error:
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            failures.append(
                {
                "id": image_id,
                    "path": str(output_path),
                    "error": repr(error),
                }
            )
            atomic_json(cache_dir / "failures.json", failures)
            continue

        if len(records) % index_flush_every == 0:
            atomic_json(
                cache_dir / "index.json",
                {
                    "split": split_name,
                    "format": cache_format,
                    "channels": ["green_rgb_div_256", "noiseprint++"],
                    "full_resolution": True,
                    "count": len(records),
                    "failure_count": len(failures),
                    "records": records,
                },
            )

    index_path = cache_dir / "index.json"
    atomic_json(
        index_path,
        {
            "split": split_name,
            "format": cache_format,
            "channels": ["green_rgb_div_256", "noiseprint++"],
            "full_resolution": True,
            "count": len(records),
            "failure_count": len(failures),
            "records": records,
        },
    )
    atomic_json(cache_dir / "failures.json", failures)
    if failures:
        raise RuntimeError(
            f"{len(failures)} {split_name} cache items failed; see "
            f"{cache_dir / 'failures.json'}"
        )
    return index_path


class CachedEdgeDocDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        cache_dir: Path,
        image_size: int,
        require_labels: bool,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.image_size = image_size
        self.require_labels = require_labels

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        image_id = str(row["id"])
        path = self.cache_dir / f"{image_id}.npz"
        with np.load(path, allow_pickle=False) as archive:
            array = archive["input"].astype(np.float32)
        tensor = torch.from_numpy(array)
        if tensor.ndim != 3 or tensor.shape[0] != 2:
            raise ValueError(f"Expected [2,H,W] input in {path}, got {tuple(tensor.shape)}")
        if self.image_size > 0 and tensor.shape[-2:] != (
            self.image_size,
            self.image_size,
        ):
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        item: dict[str, Any] = {"id": image_id, "image": tensor}
        if self.require_labels:
            item["label"] = torch.tensor(float(row["label"]), dtype=torch.float32)
        return item


class RGBEdgeDocDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        image_dir: Path,
        image_size: int,
        require_labels: bool,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.image_size = image_size
        self.require_labels = require_labels
        self.mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(
            3, 1, 1
        )
        self.std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(
            3, 1, 1
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        image_id = str(row["id"])
        path = self.image_dir / f"{image_id}.jpeg"
        if not path.is_file() and "image_path" in row.index:
            candidate = Path(str(row["image_path"]))
            path = self.image_dir / candidate.name
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.image_size > 0:
                image = image.resize(
                    (self.image_size, self.image_size),
                    resample=Image.BILINEAR,
                )
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
        tensor = (tensor - self.mean) / self.std

        item: dict[str, Any] = {"id": image_id, "image": tensor}
        if self.require_labels:
            item["label"] = torch.tensor(float(row["label"]), dtype=torch.float32)
        return item


def available_frame(
    frame: pd.DataFrame,
    cache_dir: Path,
    allow_partial: bool,
) -> pd.DataFrame:
    available = frame["id"].astype(str).map(
        lambda image_id: (cache_dir / f"{image_id}.npz").is_file()
    )
    if not bool(available.all()) and not allow_partial:
        raise FileNotFoundError(
            f"{int((~available).sum())} cached EdgeDoc inputs are missing in "
            f"{cache_dir}. Run the cache stage first."
        )
    selected = frame.loc[available].reset_index(drop=True)
    if selected.empty:
        raise FileNotFoundError(f"No cached EdgeDoc inputs found in {cache_dir}")
    return selected


def split_training_frame(
    frame: pd.DataFrame, validation_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if frame["label"].nunique() < 2:
        raise ValueError("Training data must contain both labels")
    strata = frame[["type", "label"]].astype(str).agg("|".join, axis=1)
    counts = strata.value_counts()
    if (counts < 2).any():
        strata = frame["label"].astype(str)
    train_frame, validation_frame = train_test_split(
        frame,
        test_size=validation_fraction,
        random_state=seed,
        shuffle=True,
        stratify=strata,
    )
    return train_frame.reset_index(drop=True), validation_frame.reset_index(
        drop=True
    )


def build_model(config: dict[str, Any], pretrained_override: bool | None) -> nn.Module:
    model_config = config["model"]
    pretrained = (
        bool(model_config.get("pretrained", True))
        if pretrained_override is None
        else pretrained_override
    )
    in_channels = int(
        model_config.get("in_channels", model_config.get("in_chans", 2))
    )
    return EdgeDocClassifier(
        backbone=str(model_config.get("backbone", "edgenext_xx_small")),
        in_channels=in_channels,
        pretrained=pretrained,
        dropout=float(model_config.get("dropout", 0.0)),
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    labels: list[float] = []
    logits_list: list[float] = []
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled and device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)
            with autocast:
                logits = model(images)
                loss = criterion(logits, targets)
            losses.extend([float(loss.item())] * len(targets))
            labels.extend(targets.cpu().tolist())
            logits_list.extend(logits.float().cpu().tolist())

    probabilities = torch.sigmoid(torch.tensor(logits_list)).numpy()
    targets_array = np.asarray(labels, dtype=np.int64)
    metrics = {
        "loss": float(np.mean(losses)),
        "auc": float(roc_auc_score(targets_array, probabilities)),
        "log_loss": float(log_loss(targets_array, probabilities, labels=[0, 1])),
        "accuracy": float(accuracy_score(targets_array, probabilities >= 0.5)),
    }
    metrics.update(compute_binary_metrics(targets_array, logits_list))
    return metrics


def train_model(
    config: dict[str, Any],
    device: torch.device,
    pretrained_override: bool | None,
    epochs_override: int | None,
    image_size_override: int | None,
    allow_partial: bool,
) -> Path:
    seed = int(config["seed"])
    data_config = config["data"]
    train_config = config["train"]
    output_dir = resolve(config["output"]["root"])
    output_dir.mkdir(parents=True, exist_ok=True)
    input_mode = str(data_config.get("input_mode", "green_noise_cache"))
    source_frame = pd.read_csv(resolve(data_config["train_csv"]))
    if input_mode == "green_noise_cache":
        cache_dir = resolve(data_config["train_cache"])
        frame = available_frame(source_frame, cache_dir, allow_partial)
    elif input_mode == "rgb":
        frame = source_frame
    else:
        raise ValueError(f"Unknown EdgeDoc input_mode: {input_mode}")
    train_frame, validation_frame = split_training_frame(
        frame, float(train_config["validation_fraction"]), seed
    )
    train_frame.to_csv(output_dir / "train_split.csv", index=False)
    validation_frame.to_csv(output_dir / "validation_split.csv", index=False)

    image_size = (
        int(train_config["image_size"])
        if image_size_override is None
        else image_size_override
    )
    batch_size = int(train_config["batch_size"])
    num_workers = int(data_config.get("num_workers", 0))
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    if input_mode == "green_noise_cache":
        train_dataset: Dataset = CachedEdgeDocDataset(
            train_frame, cache_dir, image_size, True
        )
        validation_dataset: Dataset = CachedEdgeDocDataset(
            validation_frame, cache_dir, image_size, True
        )
    else:
        train_image_dir = resolve(data_config["train_dir"])
        train_dataset = RGBEdgeDocDataset(train_frame, train_image_dir, image_size, True)
        validation_dataset = RGBEdgeDocDataset(
            validation_frame, train_image_dir, image_size, True
        )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    validation_loader = DataLoader(
        validation_dataset, shuffle=False, **loader_options
    )

    model = build_model(config, pretrained_override).to(device)
    positives = float(train_frame["label"].sum())
    negatives = float(len(train_frame) - positives)
    pos_weight = (
        torch.tensor([negatives / positives], device=device)
        if bool(train_config.get("use_pos_weight", True)) and positives > 0
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    epochs = (
        int(train_config["epochs"]) if epochs_override is None else epochs_override
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    amp_enabled = bool(train_config.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_freuid = float("inf")
    patience = int(train_config.get("patience", epochs))
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    best_path = output_dir / "best.pt"
    metrics_path = output_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch in tqdm(train_loader, desc=f"Train {epoch}/{epochs}", unit="batch"):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            )
            with autocast:
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        validation_metrics = evaluate(
            model, validation_loader, criterion, device, amp_enabled
        )
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{f"validation_{k}": v for k, v in validation_metrics.items()},
        }
        history.append(record)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        append_jsonl(metrics_path, record)
        print(json.dumps(record, ensure_ascii=False))

        current_freuid = float(validation_metrics["freuid"])
        is_new_best = current_freuid == current_freuid and current_freuid < best_freuid
        if is_new_best:
            best_freuid = current_freuid
            stale_epochs = 0
            temporary = best_path.with_suffix(".tmp")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": validation_metrics,
                    "best_freuid": best_freuid,
                    "selection_metric": "validation_freuid",
                    "config": config,
                    "image_size": image_size,
                },
                temporary,
            )
            temporary.replace(best_path)
        else:
            stale_epochs += 1
        scheduler.step()
        if stale_epochs >= patience:
            break
    from .plot_metrics import plot_run_metrics

    plot_run_metrics(output_dir)
    return best_path


def infer(
    config: dict[str, Any],
    device: torch.device,
    image_size_override: int | None,
    allow_partial: bool,
) -> Path:
    data_config = config["data"]
    output_dir = resolve(config["output"]["root"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint.get("config", config)

    test_dir = resolve(data_config["test_dir"])
    frame = pd.DataFrame(
        {"id": [path.stem for path in sorted(test_dir.glob("*.jpeg"))]}
    )
    input_mode = str(data_config.get("input_mode", "green_noise_cache"))
    if input_mode == "green_noise_cache":
        cache_dir = resolve(data_config["test_cache"])
        frame = available_frame(frame, cache_dir, allow_partial)
    elif input_mode != "rgb":
        raise ValueError(f"Unknown EdgeDoc input_mode: {input_mode}")
    image_size = (
        int(checkpoint["image_size"])
        if image_size_override is None
        else image_size_override
    )
    if input_mode == "green_noise_cache":
        dataset: Dataset = CachedEdgeDocDataset(frame, cache_dir, image_size, False)
    else:
        dataset = RGBEdgeDocDataset(frame, test_dir, image_size, False)
    loader = DataLoader(
        dataset,
        batch_size=int(config["inference"]["batch_size"]),
        shuffle=False,
        num_workers=int(data_config.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    model = build_model(checkpoint_config, pretrained_override=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    amp_enabled = bool(config["inference"].get("amp", False)) and device.type == "cuda"
    ids: list[str] = []
    probabilities: list[float] = []
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled
        else nullcontext()
    )
    with torch.inference_mode():
        for batch in tqdm(loader, desc="EdgeDoc inference", unit="batch"):
            with autocast:
                logits = model(batch["image"].to(device, non_blocking=True))
            ids.extend(list(batch["id"]))
            probabilities.extend(torch.sigmoid(logits.float()).cpu().tolist())

    public_scores = pd.DataFrame({"id": ids, "label": probabilities})
    if public_scores["id"].duplicated().any():
        raise RuntimeError("Inference produced duplicate public IDs")
    if not public_scores["label"].between(0.0, 1.0).all():
        raise RuntimeError("Inference produced probabilities outside [0, 1]")
    if not allow_partial and len(public_scores) != len(frame):
        raise RuntimeError("Inference did not cover every local public image")
    public_scores.to_csv(output_dir / "public_scores.csv", index=False)
    sample = pd.read_csv(resolve(data_config["sample_submission"]))
    if sample["id"].duplicated().any():
        raise ValueError("Sample submission contains duplicate IDs")
    score_by_id = public_scores.set_index("id")["label"]
    submission = sample[["id"]].copy()
    private_fill_value = float(config["inference"]["private_fill_value"])
    if not 0.0 <= private_fill_value <= 1.0:
        raise ValueError("inference.private_fill_value must be between 0 and 1")
    submission["label"] = private_fill_value
    public_mask = submission["id"].isin(score_by_id.index)
    submission.loc[public_mask, "label"] = submission.loc[public_mask, "id"].map(
        score_by_id
    )
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains missing labels")
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    atomic_json(
        output_dir / "manifest.json",
        {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint["epoch"],
            "validation_metrics": checkpoint["validation_metrics"],
            "public_count": len(public_scores),
            "submission_count": len(submission),
            "private_fill_value": float(
                config["inference"]["private_fill_value"]
            ),
            "probability_min": float(public_scores["label"].min()),
            "probability_max": float(public_scores["label"].max()),
            "probability_mean": float(public_scores["label"].mean()),
            "five_fold": False,
        },
    )
    return submission_path


def training_frame(config: dict[str, Any]) -> pd.DataFrame:
    log_stage("reading training csv")
    return pd.read_csv(resolve(config["data"]["train_csv"]))


def test_frame(config: dict[str, Any]) -> pd.DataFrame:
    log_stage("reading test image ids")
    test_dir = resolve(config["data"]["test_dir"])
    return pd.DataFrame({"id": [path.stem for path in sorted(test_dir.glob("*.jpeg"))]})


def main() -> None:
    log_stage("main start")
    args = parse_args()
    log_stage(f"parsed args stage={args.stage}")
    config = load_yaml(args.config)
    log_stage(f"loaded config {args.config}")
    seed_everything(int(config["seed"]))
    device = torch.device(args.device)
    log_stage(f"using device={device}")
    data_config = config["data"]

    if args.stage in ("cache-train", "cache", "all"):
        cache_frame(
            training_frame(config),
            resolve(data_config["train_dir"]),
            resolve(data_config["train_cache"]),
            config,
            device,
            args.max_train_images,
            "train",
        )
    if args.stage in ("cache-test", "cache", "all"):
        cache_frame(
            test_frame(config),
            resolve(data_config["test_dir"]),
            resolve(data_config["test_cache"]),
            config,
            device,
            args.max_test_images,
            "test",
        )
    if args.stage in ("train", "all"):
        checkpoint = train_model(
            config,
            device,
            args.pretrained,
            args.epochs,
            args.image_size,
            args.allow_partial_cache,
        )
        print(f"Wrote EdgeDoc checkpoint: {checkpoint}")
    if args.stage in ("infer", "all"):
        submission = infer(
            config,
            device,
            args.image_size,
            args.allow_partial_cache,
        )
        print(f"Wrote EdgeDoc submission: {submission}")


if __name__ == "__main__":
    started_at = time.time()
    main()
    print(f"Elapsed: {time.time() - started_at:.1f}s")
