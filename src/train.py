"""Training entry point for the first ConvNeXt-Tiny baseline."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import time
from typing import Any

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

from .dataset import build_train_validation_loaders
from .metrics import compute_binary_metrics, compute_freuid_score
from .model import build_model_from_config
from .utils import (
    append_jsonl,
    build_logger,
    create_run_paths,
    load_yaml,
    run_paths_from_checkpoint,
    save_checkpoint,
    save_yaml,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a FREUID baseline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.yaml"),
        help="Path to a YAML experiment configuration.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Load one train and validation batch without training a model.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume model, optimizer, scheduler, and epoch from a checkpoint.",
    )
    parser.add_argument(
        "--run-id",
        help="Optional directory name for a new run; timestamps are default.",
    )
    return parser.parse_args()


def build_data_pipeline(config: dict[str, Any]) -> tuple[Any, Any]:
    """Build loaders from config so data setup is testable independently."""

    data_config = config.get("data", {})
    train_config = config.get("train", {})
    green_noise_mean = tuple(
        float(value)
        for value in data_config.get("green_noise_mean", (0.5, 0.0))
    )
    green_noise_std = tuple(
        float(value)
        for value in data_config.get("green_noise_std", (0.25, 1.0))
    )
    highres_config = data_config.get("highres", {})
    splice_config = data_config.get("same_type_bona_fide_splice", {})
    if not isinstance(splice_config, dict):
        raise ValueError("data.same_type_bona_fide_splice must be a mapping")
    splice_enabled = bool(splice_config.get("enabled", False))
    splice_area_range = (
        float(splice_config.get("min_area_fraction", 0.10)),
        float(splice_config.get("max_area_fraction", 0.25)),
    )
    return build_train_validation_loaders(
        csv_path=data_config.get("train_csv", "data/train_labels.csv"),
        data_root=data_config.get("root", "data"),
        image_size=int(data_config.get("image_size", 224)),
        batch_size=int(train_config.get("batch_size", 32)),
        validation_fraction=float(
            train_config.get("validation_fraction", 0.2)
        ),
        seed=int(config.get("seed", 42)),
        num_workers=int(data_config.get("num_workers", 0)),
        split_method=str(data_config.get("split_method", "stratified")),
        group_csv=data_config.get("group_csv"),
        group_column=str(data_config.get("group_column", "group")),
        group_n_splits=int(data_config.get("group_n_splits", 5)),
        group_fold=int(data_config.get("group_fold", 0)),
        validation_type=data_config.get("validation_type"),
        type_column=str(data_config.get("type_column", "type")),
        persistent_workers=data_config.get("persistent_workers"),
        prefetch_factor=data_config.get("prefetch_factor"),
        input_mode=str(data_config.get("input_mode", "rgb")),
        train_cache=data_config.get("train_cache"),
        green_noise_mean=green_noise_mean,  # type: ignore[arg-type]
        green_noise_std=green_noise_std,  # type: ignore[arg-type]
        augmentation=str(data_config.get("augmentation", "weak")),
        highres_canvas_width=int(highres_config.get("canvas_width", 1536)),
        highres_canvas_height=int(highres_config.get("canvas_height", 960)),
        patch_rows=int(highres_config.get("patch_rows", 2)),
        patch_columns=int(highres_config.get("patch_columns", 3)),
        type_to_id=data_config.get("type_to_id"),
        default_type_id=data_config.get("default_type_id"),
        include_validation_in_training=bool(
            train_config.get("include_validation_in_training", False)
        ),
        same_type_splice_probability=(
            float(splice_config.get("probability", 0.03))
            if splice_enabled
            else 0.0
        ),
        same_type_splice_area_range=splice_area_range,
    )


def smoke_test_data_pipeline(config: dict[str, Any]) -> None:
    """Load one batch from each split without creating or training a model."""

    logger = build_logger("smoke_test")
    train_loader, validation_loader = build_data_pipeline(config)
    train_batch = next(iter(train_loader))
    validation_batch = next(iter(validation_loader))

    logger.info(
        "Train split: %s rows; batch image shape: %s",
        len(train_loader.dataset),
        describe_images(train_batch["image"]),
    )
    logger.info(
        "Validation split: %s rows; batch image shape: %s",
        len(validation_loader.dataset),
        describe_images(validation_batch["image"]),
    )
    logger.info(
        "Batch label dtype: %s; train labels: %s",
        train_batch["label"].dtype,
        sorted(train_batch["label"].unique().tolist()),
    )


def select_device(requested: str) -> torch.device:
    """Resolve ``auto``, ``cpu``, or an explicit torch device string."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def autocast_context(device: torch.device, enabled: bool) -> Any:
    """Return AMP autocast on CUDA and a no-op context elsewhere."""

    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def move_images_to_device(images: Any, device: torch.device) -> Any:
    """Move tensor or named multi-resolution image batches to a device."""

    if isinstance(images, torch.Tensor):
        return images.to(device, non_blocking=True)
    if isinstance(images, dict):
        return {
            key: move_images_to_device(value, device)
            for key, value in images.items()
        }
    raise TypeError(f"Unsupported image batch type: {type(images)!r}")


def describe_images(images: Any) -> Any:
    """Return tensor shapes without assuming a fixed high-resolution layout."""

    if isinstance(images, torch.Tensor):
        return tuple(images.shape)
    if isinstance(images, dict):
        return {key: describe_images(value) for key, value in images.items()}
    return type(images).__name__


def limit_reached(batch_index: int, maximum_batches: int | None) -> bool:
    """Return whether a debug batch limit has been reached."""

    return maximum_batches is not None and batch_index >= maximum_batches


def restore_scheduler_state(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state: dict[str, Any],
    target_length: int,
) -> None:
    """Restore a scheduler while honoring an explicitly extended run length."""

    if target_length <= 0:
        raise ValueError("Scheduler target length must be positive")
    scheduler.load_state_dict(state)
    if not isinstance(scheduler, CosineAnnealingLR):
        return
    if scheduler.T_max == target_length:
        return

    scheduler.T_max = target_length
    progress = min(max(scheduler.last_epoch, 0), target_length)
    learning_rates = [
        scheduler.eta_min
        + (base_lr - scheduler.eta_min)
        * (1.0 + math.cos(math.pi * progress / target_length))
        / 2.0
        for base_lr in scheduler.base_lrs
    ]
    for parameter_group, learning_rate in zip(
        scheduler.optimizer.param_groups,
        learning_rates,
    ):
        parameter_group["lr"] = learning_rate
    scheduler._last_lr = learning_rates


def count_step_validations(metrics_path: Path) -> int:
    """Count completed step-based validations in an existing run log."""

    if not metrics_path.is_file():
        return 0
    count = 0
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and "step" in json.loads(line):
            count += 1
    return count


def extract_image_logits(output: Any) -> torch.Tensor:
    """Extract image-level logits from legacy tensors or rich model outputs."""

    if isinstance(output, torch.Tensor):
        logits = output
    elif isinstance(output, dict):
        if "image_logits" in output:
            logits = output["image_logits"]
        elif "logits" in output:
            logits = output["logits"]
        else:
            raise KeyError("Model output dict has no image_logits/logits key")
    else:
        raise TypeError(f"Unsupported model output type: {type(output)!r}")

    if logits.ndim == 2 and logits.shape[1] == 1:
        logits = logits.squeeze(1)
    if logits.ndim != 1:
        raise ValueError(f"Expected image logits shape [B], got {tuple(logits.shape)}")
    return logits


def forward_image_logits(
    model: nn.Module,
    images: Any,
    type_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Any]:
    """Run a model and return image-level logits plus the raw output."""

    output = model(images, type_ids=type_ids) if type_ids is not None else model(images)
    return extract_image_logits(output), output


def negative_region_auxiliary_loss(
    raw_output: Any,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Penalize group and patch logits on bona-fide samples only."""

    if not isinstance(raw_output, dict):
        raise ValueError("negative_region_auxiliary_loss requires dict model output")
    if "group_logits" not in raw_output or "region_logits" not in raw_output:
        raise ValueError(
            "negative_region_auxiliary_loss requires group_logits and region_logits"
        )
    group_logits = raw_output["group_logits"]
    region_logits = raw_output["region_logits"]
    if not isinstance(group_logits, torch.Tensor) or not isinstance(
        region_logits,
        torch.Tensor,
    ):
        raise TypeError("group_logits and region_logits must be tensors")
    if group_logits.ndim != 2 or region_logits.ndim != 2:
        raise ValueError("group_logits and region_logits must have shape [B, N]")
    if group_logits.shape[0] != targets.shape[0] or region_logits.shape[0] != targets.shape[0]:
        raise ValueError("Auxiliary logits and targets must have the same batch size")
    targets_float = targets.float()
    negative_mask = targets <= 0.5
    if not bool(negative_mask.any()):
        return group_logits.float().sum() * 0.0

    negative_group_logits = group_logits[negative_mask].float()
    negative_region_logits = region_logits[negative_mask].float()
    group_targets = torch.zeros_like(negative_group_logits)
    region_targets = torch.zeros_like(negative_region_logits)

    group_loss = F.binary_cross_entropy_with_logits(
        negative_group_logits,
        group_targets,
        reduction="none",
    ).sum(dim=1)
    region_loss = F.binary_cross_entropy_with_logits(
        negative_region_logits,
        region_targets,
        reduction="none",
    ).mean(dim=1)
    per_sample_loss = torch.zeros_like(targets_float)
    per_sample_loss[negative_mask] = group_loss + region_loss
    return per_sample_loss.mean()


def topk_mean(values: torch.Tensor, ratio: float) -> torch.Tensor:
    """Mean over the largest ratio of a 1D tensor, with at least one value."""

    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be in (0, 1]")
    if values.ndim != 1:
        values = values.flatten()
    if values.numel() == 0:
        return values.sum()
    k = min(math.ceil(values.numel() * ratio), values.numel())
    return values.topk(k).values.mean()


def soft_threshold_auxiliary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    config: dict[str, Any],
) -> torch.Tensor:
    """Separate fake logits from the batch genuine 99% threshold."""

    genuine_mask = targets <= 0.5
    if not bool(genuine_mask.any()):
        return logits.float().sum() * 0.0

    logits_float = logits.float()
    genuine_logits = logits_float[genuine_mask]
    fake_logits = logits_float[targets > 0.5]
    threshold = torch.quantile(genuine_logits.detach(), 0.99)

    margin = float(config.get("margin", 0.5))
    lambda_genuine_tail = float(config.get("lambda_genuine_tail", 0.05))
    lambda_fake_margin = float(config.get("lambda_fake_margin", 0.1))
    topk_genuine_ratio = float(config.get("topk_genuine_ratio", 0.05))
    if margin < 0.0:
        raise ValueError("soft-threshold margin must be non-negative")
    if lambda_genuine_tail < 0.0 or lambda_fake_margin < 0.0:
        raise ValueError("soft-threshold loss weights must be non-negative")

    genuine_tail_loss = topk_mean(
        F.softplus(genuine_logits - threshold),
        topk_genuine_ratio,
    )
    if fake_logits.numel() == 0:
        fake_margin_loss = logits_float.sum() * 0.0
    else:
        fake_margin_loss = F.softplus(threshold + margin - fake_logits).mean()

    return (
        lambda_genuine_tail * genuine_tail_loss
        + lambda_fake_margin * fake_margin_loss
    )


def hard_pair_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    config: dict[str, Any],
) -> torch.Tensor:
    """Rank the hardest bona-fide/attack pairs within each training batch."""

    logits_float = logits.float()
    genuine = logits_float[targets <= 0.5]
    attacks = logits_float[targets > 0.5]
    if genuine.numel() == 0 or attacks.numel() == 0:
        return logits_float.sum() * 0.0
    ratio = float(config.get("hard_ratio", 0.5))
    margin = float(config.get("margin", 1.0))
    temperature = float(config.get("temperature", 2.0))
    weight = float(config.get("weight", 0.01))
    if not 0.0 < ratio <= 1.0:
        raise ValueError("hard-pair hard_ratio must be in (0, 1]")
    if margin < 0.0 or temperature <= 0.0 or weight < 0.0:
        raise ValueError(
            "hard-pair margin/weight must be non-negative and temperature positive"
        )
    genuine_count = min(math.ceil(genuine.numel() * ratio), genuine.numel())
    attack_count = min(math.ceil(attacks.numel() * ratio), attacks.numel())
    hardest_genuine = genuine.topk(genuine_count, largest=True).values
    hardest_attacks = attacks.topk(attack_count, largest=False).values
    separation = hardest_attacks[:, None] - hardest_genuine[None, :]
    pair_loss = (
        F.softplus((margin - separation) / temperature) * temperature
    ).mean()
    return weight * pair_loss


def compute_training_loss(
    logits: torch.Tensor,
    raw_output: Any,
    targets: torch.Tensor,
    criterion: nn.Module,
    negative_region_loss_weight: float = 0.0,
    soft_threshold_config: dict[str, Any] | None = None,
    type_regularization_weight: float = 0.0,
    model: nn.Module | None = None,
    label_smoothing: float = 0.0,
    hard_pair_config: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Compute image BCE plus optional auxiliary losses."""

    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    if label_smoothing > 0.0:
        smoothed_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
        loss = F.binary_cross_entropy_with_logits(logits, smoothed_targets)
    else:
        loss = criterion(logits, targets)
    if negative_region_loss_weight > 0.0:
        loss = loss + negative_region_loss_weight * negative_region_auxiliary_loss(
            raw_output,
            targets,
        )
    if soft_threshold_config and bool(soft_threshold_config.get("enabled", True)):
        loss = loss + soft_threshold_auxiliary_loss(
            logits,
            targets,
            soft_threshold_config,
        )
    if hard_pair_config and bool(hard_pair_config.get("enabled", True)):
        loss = loss + hard_pair_ranking_loss(logits, targets, hard_pair_config)
    if type_regularization_weight > 0.0:
        if model is None or not hasattr(model, "type_regularization"):
            raise ValueError("type regularization requires a type-conditioned model")
        loss = loss + type_regularization_weight * model.type_regularization()
    return loss


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    maximum_batches: int | None = None,
    logger: Any | None = None,
    log_interval: int = 100,
    negative_region_loss_weight: float = 0.0,
    soft_threshold_config: dict[str, Any] | None = None,
    type_regularization_weight: float = 0.0,
    label_smoothing: float = 0.0,
    hard_pair_config: dict[str, Any] | None = None,
) -> float:
    """Run one optimization epoch and return sample-weighted mean loss."""

    model.train()
    total_loss = 0.0
    total_samples = 0
    epoch_start = time.perf_counter()

    for batch_index, batch in enumerate(loader):
        if limit_reached(batch_index, maximum_batches):
            break

        images = move_images_to_device(batch["image"], device)
        targets = batch["label"].to(device, non_blocking=True)
        type_ids = batch.get("type_id")
        if isinstance(type_ids, torch.Tensor):
            type_ids = type_ids.to(device, non_blocking=True)
        else:
            type_ids = None
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, amp_enabled):
            logits, raw_output = forward_image_logits(model, images, type_ids)
            loss = compute_training_loss(
                logits,
                raw_output,
                targets,
                criterion,
                negative_region_loss_weight=negative_region_loss_weight,
                soft_threshold_config=soft_threshold_config,
                type_regularization_weight=type_regularization_weight,
                model=model,
                label_smoothing=label_smoothing,
                hard_pair_config=hard_pair_config,
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
        completed_batches = batch_index + 1
        if (
            logger is not None
            and log_interval > 0
            and completed_batches % log_interval == 0
        ):
            elapsed = time.perf_counter() - epoch_start
            logger.info(
                "Train progress: batch=%s/%s, loss=%.6f, %.2f batches/s",
                completed_batches,
                (
                    min(len(loader), maximum_batches)
                    if maximum_batches is not None
                    else len(loader)
                ),
                total_loss / total_samples,
                completed_batches / max(elapsed, 1e-6),
            )

    if total_samples == 0:
        raise RuntimeError("Training loader produced no samples")
    return total_loss / total_samples


@torch.inference_mode()
def validate(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    maximum_batches: int | None = None,
    debug_output_path: Path | None = None,
) -> dict[str, float]:
    """Evaluate loss and fraud-detection metrics."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[float] = []
    all_scores: list[float] = []
    debug_rows: list[dict[str, Any]] = []

    for batch_index, batch in enumerate(loader):
        if limit_reached(batch_index, maximum_batches):
            break

        images = move_images_to_device(batch["image"], device)
        targets = batch["label"].to(device, non_blocking=True)
        type_ids = batch.get("type_id")
        if isinstance(type_ids, torch.Tensor):
            type_ids = type_ids.to(device, non_blocking=True)
        else:
            type_ids = None
        with autocast_context(device, amp_enabled):
            logits, raw_output = forward_image_logits(model, images, type_ids)
            loss = criterion(logits, targets)

        # Ranking metrics are invariant to sigmoid. Raw FP32 logits avoid the
        # severe ties caused by applying sigmoid to AMP/FP16 logits near 1.0.
        scores = logits.float()
        batch_size = targets.size(0)
        total_loss += float(loss) * batch_size
        total_samples += batch_size
        all_targets.extend(targets.cpu().tolist())
        all_scores.extend(scores.cpu().tolist())
        if debug_output_path is not None:
            probabilities = torch.sigmoid(scores).cpu()
            image_ids = list(batch["id"])
            local_probs = probabilities
            global_probs = probabilities
            region_probs = None
            if isinstance(raw_output, dict):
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
                if "region_probs" in raw_output:
                    region_probs = raw_output["region_probs"].detach().float().cpu()
            for row_index, image_id in enumerate(image_ids):
                row: dict[str, Any] = {
                    "image_id": image_id,
                    "target": float(targets[row_index].detach().cpu()),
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
                    "final_logit": float(scores[row_index]),
                    "final_prob": float(probabilities[row_index]),
                    "local_mil_prob": float(local_probs[row_index]),
                    "global_prob": float(global_probs[row_index]),
                }
                if region_probs is not None:
                    for region_index in range(region_probs.shape[1]):
                        row[f"r{region_index + 1}_prob"] = float(
                            region_probs[row_index, region_index]
                        )
                if isinstance(raw_output, dict) and "portrait_group_logits" in raw_output:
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
                    if isinstance(raw_output, dict) and output_key in raw_output:
                        row[csv_key] = float(
                            raw_output[output_key][row_index].detach().float().cpu()
                        )
                debug_rows.append(row)

    if total_samples == 0:
        raise RuntimeError("Validation loader produced no samples")

    results = {"loss": total_loss / total_samples}
    if len(set(all_targets)) >= 2:
        results.update(compute_binary_metrics(all_targets, all_scores))
    else:
        # Tiny debug runs may contain only one class. Full validation must not.
        results.update(
            {
                "auc": float("nan"),
                "audet": float("nan"),
                "apcer_at_1pct_bpcer": float("nan"),
                "freuid": float("nan"),
                "bpcer": float("nan"),
                "threshold": float("nan"),
            }
        )
    if debug_output_path is not None:
        debug_output_path.parent.mkdir(parents=True, exist_ok=True)
        debug_frame = pd.DataFrame(debug_rows)
        debug_frame.to_csv(debug_output_path, index=False)
        if not debug_frame.empty and "type" in debug_frame:
            type_stats = (
                debug_frame.assign(
                    label_name=debug_frame["target"].map(
                        {0.0: "genuine", 1.0: "fake"}
                    )
                )
                .groupby(["type", "type_id", "label_name"], dropna=False)
                .agg(
                    samples=("image_id", "size"),
                    final_logit_mean=("final_logit", "mean"),
                    final_logit_std=("final_logit", "std"),
                    final_prob_mean=("final_prob", "mean"),
                    final_prob_min=("final_prob", "min"),
                    final_prob_max=("final_prob", "max"),
                )
                .reset_index()
            )
            type_stats.to_csv(
                debug_output_path.with_name(
                    f"{debug_output_path.stem}_type_stats.csv"
                ),
                index=False,
            )
    return results


def load_initial_weights_with_type_affine(
    model: nn.Module,
    checkpoint_path: Path,
    allowed_unexpected_prefixes: tuple[str, ...] = (),
    required_missing_keys: tuple[str, ...] = (
        "type_portrait_log_scale",
        "type_portrait_bias",
        "type_text_log_scale",
        "type_text_bias",
    ),
) -> None:
    """Load a compatible base checkpoint with explicit type/text exceptions."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint has no model state: {checkpoint_path}")
    result = model.load_state_dict(state, strict=False)
    allowed_missing = set(required_missing_keys)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    allowed_unexpected = {
        key
        for key in unexpected
        if key.startswith(allowed_unexpected_prefixes)
    }
    if missing != allowed_missing or unexpected != allowed_unexpected:
        raise RuntimeError(
            "Initial checkpoint is not an exact architecture match: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


def build_optimizer(model: nn.Module, train_config: dict[str, Any]) -> AdamW:
    """Build E023-compatible AdamW or its explicit type-calibration LR groups."""

    differential = train_config.get("differential_learning_rates")
    weight_decay = float(train_config.get("weight_decay", 1e-4))
    if not differential:
        return AdamW(
            model.parameters(),
            lr=float(train_config.get("learning_rate", 1e-4)),
            weight_decay=weight_decay,
        )
    backbone, existing, type_affine = [], [], []
    for name, parameter in model.named_parameters():
        if name.startswith("type_"):
            type_affine.append(parameter)
        elif name.startswith("backbone."):
            backbone.append(parameter)
        else:
            existing.append(parameter)
    if not backbone or not existing or not type_affine:
        raise ValueError("Differential LR requires backbone, existing, and type parameters")
    learning_rates = {
        "backbone": float(differential["backbone"]),
        "existing": float(differential["existing"]),
        "type_affine": float(differential["type_affine"]),
    }
    if any(value < 0.0 for value in learning_rates.values()):
        raise ValueError("Differential learning rates must be non-negative")
    named_groups = {
        "backbone": backbone,
        "existing": existing,
        "type_affine": type_affine,
    }
    optimizer_groups = []
    for group_name, parameters in named_groups.items():
        learning_rate = learning_rates[group_name]
        if learning_rate == 0.0:
            for parameter in parameters:
                parameter.requires_grad_(False)
            continue
        optimizer_groups.append({"params": parameters, "lr": learning_rate})
    if not optimizer_groups:
        raise ValueError("At least one differential learning rate must be positive")
    return AdamW(
        optimizer_groups,
        weight_decay=weight_decay,
    )


def set_type_affine_only_trainable(model: nn.Module, enabled: bool) -> None:
    """Freeze/unfreeze original E023 parameters while retaining type-affine terms."""

    for name, parameter in model.named_parameters():
        parameter.requires_grad = enabled or name.startswith("type_")


def infer_validation_checkpoint(
    config: dict[str, Any],
    checkpoint_path: Path,
    validation_index: int,
    step: int,
) -> Path:
    """Create an isolated public submission for one validation checkpoint."""

    from .infer import run_inference

    run_paths = run_paths_from_checkpoint(checkpoint_path)
    output_path = run_paths.predictions / (
        f"validation_{validation_index:03d}_step_{step:06d}_submission.csv"
    )
    return run_inference(config, checkpoint_path, output_path)


def train(
    config: dict[str, Any],
    resume_path: Path | None = None,
    run_id: str | None = None,
) -> Path:
    """Train, validate, log metrics, and save resumable checkpoints."""

    seed = int(config.get("seed", 42))
    seed_everything(seed)

    output_config = config.get("output", {})
    experiment_name = str(
        output_config.get("experiment_name", "convnext_tiny_baseline")
    )
    invocation_time = datetime.now(timezone.utc)
    if resume_path is None:
        run_paths = create_run_paths(
            output_root=output_config.get("root", "outputs"),
            experiment_name=experiment_name,
            run_id=run_id,
        )
        save_yaml(config, run_paths.config_file)
    else:
        run_paths = run_paths_from_checkpoint(resume_path)
        resume_config_name = (
            "resume_config_"
            f"{invocation_time.strftime('%Y%m%d_%H%M%S_%f')}.yaml"
        )
        save_yaml(config, run_paths.root / resume_config_name)

    logger = build_logger(
        f"train.{run_paths.run_id}",
        run_paths.log_file,
    )
    train_loader, validation_loader = build_data_pipeline(config)
    logger.info(
        "Data pipeline initialized: train=%s, validation=%s",
        len(train_loader.dataset),
        len(validation_loader.dataset),
    )

    model_config = config.get("model", {})
    model = build_model_from_config(model_config)
    train_config = config.get("train", {})
    device = select_device(str(train_config.get("device", "auto")))
    model.to(device)

    initial_checkpoint_value = train_config.get("initial_checkpoint")
    if resume_path is None and initial_checkpoint_value:
        initial_checkpoint = Path(str(initial_checkpoint_value))
        if not initial_checkpoint.is_file():
            raise FileNotFoundError(f"Initial checkpoint not found: {initial_checkpoint}")
        allowed_prefixes = tuple(
            str(value)
            for value in train_config.get("initial_allowed_unexpected_prefixes", [])
        )
        required_missing = tuple(
            str(value)
            for value in train_config.get(
                "initial_required_missing_keys",
                [
                    "type_portrait_log_scale",
                    "type_portrait_bias",
                    "type_text_log_scale",
                    "type_text_bias",
                ],
            )
        )
        load_initial_weights_with_type_affine(
            model,
            initial_checkpoint,
            allowed_unexpected_prefixes=allowed_prefixes,
            required_missing_keys=required_missing,
        )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, train_config)
    epochs = int(train_config.get("epochs", 10))
    if epochs <= 0:
        raise ValueError("train.epochs must be positive")
    max_steps_value = train_config.get("max_steps")
    max_steps = (
        int(max_steps_value) if max_steps_value is not None else None
    )
    validation_interval_steps = int(
        train_config.get("validation_interval_steps", 100)
    )
    gradient_accumulation_steps = int(
        train_config.get("gradient_accumulation_steps", 1)
    )
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if max_steps is None and gradient_accumulation_steps != 1:
        raise ValueError(
            "gradient_accumulation_steps is supported only with step-based training"
        )
    scheduler_name = str(train_config.get("scheduler", "cosine"))
    if scheduler_name == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_steps if max_steps is not None else epochs),
        )
    elif scheduler_name == "constant":
        scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    amp_enabled = bool(train_config.get("amp", True))
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_enabled and device.type == "cuda",
    )
    max_train_batches = train_config.get("max_train_batches")
    max_validation_batches = train_config.get("max_validation_batches")
    max_train_batches = (
        int(max_train_batches) if max_train_batches is not None else None
    )
    max_validation_batches = (
        int(max_validation_batches)
        if max_validation_batches is not None
        else None
    )
    log_interval = int(train_config.get("log_interval", 100))
    negative_region_loss_weight = float(
        train_config.get("negative_region_loss_weight", 0.0) or 0.0
    )
    if negative_region_loss_weight < 0.0:
        raise ValueError("negative_region_loss_weight must be non-negative")
    soft_threshold_loss_config = train_config.get("soft_threshold_loss")
    if soft_threshold_loss_config is not None and not isinstance(
        soft_threshold_loss_config,
        dict,
    ):
        raise ValueError("train.soft_threshold_loss must be a mapping when set")
    hard_pair_loss_config = train_config.get("hard_pair_ranking_loss")
    if hard_pair_loss_config is not None and not isinstance(
        hard_pair_loss_config,
        dict,
    ):
        raise ValueError("train.hard_pair_ranking_loss must be a mapping when set")
    label_smoothing = float(train_config.get("label_smoothing", 0.0) or 0.0)
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("train.label_smoothing must be in [0, 1)")
    save_first_n_epoch_checkpoints = int(
        train_config.get("save_first_n_epoch_checkpoints", 0) or 0
    )
    save_first_n_step_checkpoints = int(
        train_config.get("save_first_n_step_checkpoints", 0) or 0
    )
    type_regularization_weight = float(
        train_config.get("type_regularization_weight", 0.0) or 0.0
    )
    if type_regularization_weight < 0.0:
        raise ValueError("type_regularization_weight must be non-negative")
    freeze_original_until_step = int(
        train_config.get("freeze_original_until_step", 0) or 0
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    invocation_metadata = {
        "run_id": run_paths.run_id,
        "experiment_name": experiment_name,
        "run_directory": str(run_paths.root),
        "event": "resume" if resume_path else "start",
        "timestamp_utc": invocation_time.isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or "cpu"
        ),
        "parameter_count": parameter_count,
        "resumed_from": str(resume_path) if resume_path else None,
    }
    if resume_path is None:
        run_paths.metadata_file.write_text(
            json.dumps(
                invocation_metadata,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    append_jsonl(run_paths.events_file, invocation_metadata)
    logger.info("Run directory: %s", run_paths.root)
    logger.info("Model initialized with %s parameters", f"{parameter_count:,}")
    logger.info(
        "Device=%s, AMP=%s, epochs=%s, max_train_batches=%s, "
        "max_validation_batches=%s, max_steps=%s, "
        "validation_interval_steps=%s, scheduler=%s, "
        "gradient_accumulation_steps=%s",
        device,
        amp_enabled and device.type == "cuda",
        epochs,
        max_train_batches,
        max_validation_batches,
        max_steps,
        validation_interval_steps,
        scheduler_name,
        gradient_accumulation_steps,
    )

    start_epoch = 0
    start_step = 0
    best_freuid = float("inf")
    if resume_path is not None:
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_scheduler_state(
            scheduler,
            checkpoint["scheduler"],
            target_length=max_steps if max_steps is not None else epochs,
        )
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        if max_steps is None:
            start_epoch = int(checkpoint["epoch"]) + 1
        else:
            start_step = int(checkpoint.get("step", 0))
        best_freuid = float(checkpoint.get("best_freuid", best_freuid))
        if best_freuid == float("inf"):
            previous_metrics = checkpoint.get("metrics", {})
            previous_freuid = previous_metrics.get("validation_freuid")
            if previous_freuid is not None:
                best_freuid = float(previous_freuid)
            elif (
                previous_metrics.get("validation_audet") is not None
                and previous_metrics.get(
                    "validation_apcer_at_1pct_bpcer"
                )
                is not None
            ):
                best_freuid = compute_freuid_score(
                    float(previous_metrics["validation_audet"]),
                    float(
                        previous_metrics[
                            "validation_apcer_at_1pct_bpcer"
                        ]
                    ),
                )
        if max_steps is None:
            logger.info(
                "Resumed from %s at epoch %s",
                resume_path,
                start_epoch,
            )
        else:
            logger.info(
                "Resumed from %s at step %s",
                resume_path,
                start_step,
            )

    if freeze_original_until_step > 0:
        set_type_affine_only_trainable(
            model,
            enabled=resume_path is not None and start_step >= freeze_original_until_step,
        )
        logger.info(
            "Type affine warmup: original E023 parameters %s through step %s",
            "unfrozen" if resume_path is not None and start_step >= freeze_original_until_step else "frozen",
            freeze_original_until_step,
        )

    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if validation_interval_steps <= 0:
            raise ValueError("validation_interval_steps must be positive")
        model.train()
        train_iterator = iter(train_loader)
        interval_loss = 0.0
        interval_samples = 0
        interval_steps = 0
        interval_start = time.perf_counter()
        validation_index = count_step_validations(run_paths.metrics_file)
        for step in range(start_step + 1, max_steps + 1):
            if (
                freeze_original_until_step > 0
                and step == freeze_original_until_step + 1
            ):
                set_type_affine_only_trainable(model, enabled=True)
                logger.info("Type affine warmup complete; unfroze original E023 parameters")
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_samples = 0
            for _ in range(gradient_accumulation_steps):
                try:
                    batch = next(train_iterator)
                except StopIteration:
                    train_iterator = iter(train_loader)
                    batch = next(train_iterator)

                images = move_images_to_device(batch["image"], device)
                targets = batch["label"].to(device, non_blocking=True)
                type_ids = batch.get("type_id")
                if isinstance(type_ids, torch.Tensor):
                    type_ids = type_ids.to(device, non_blocking=True)
                else:
                    type_ids = None
                with autocast_context(device, amp_enabled):
                    logits, raw_output = forward_image_logits(model, images, type_ids)
                    loss = compute_training_loss(
                        logits,
                        raw_output,
                        targets,
                        criterion,
                        negative_region_loss_weight=negative_region_loss_weight,
                        soft_threshold_config=soft_threshold_loss_config,
                        type_regularization_weight=type_regularization_weight,
                        model=model,
                        label_smoothing=label_smoothing,
                        hard_pair_config=hard_pair_loss_config,
                    )
                    scaled_loss = loss / gradient_accumulation_steps
                scaler.scale(scaled_loss).backward()
                micro_batch_size = targets.size(0)
                step_loss += float(loss.detach()) * micro_batch_size
                step_samples += micro_batch_size
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            interval_loss += step_loss
            interval_samples += step_samples
            interval_steps += 1
            if log_interval > 0 and step % log_interval == 0:
                elapsed = time.perf_counter() - interval_start
                logger.info(
                    "Train progress: step=%s/%s, interval_loss=%.6f, "
                    "%.2f steps/s",
                    step,
                    max_steps,
                    interval_loss / max(interval_samples, 1),
                    interval_steps / max(elapsed, 1e-6),
                )

            should_validate = (
                step % validation_interval_steps == 0 or step == max_steps
            )
            if not should_validate:
                continue

            validation_index += 1
            validation_metrics = validate(
                model=model,
                loader=validation_loader,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                maximum_batches=max_validation_batches,
                debug_output_path=(
                    run_paths.root / "validation" / (
                        f"validation_{validation_index:03d}_step_{step:06d}_debug.csv"
                    )
                    if bool(train_config.get("save_validation_debug", False))
                    else None
                ),
            )
            interval_seconds = time.perf_counter() - interval_start
            step_record = {
                "step": step,
                "validation_index": validation_index,
                "epoch_fraction": step / max(len(train_loader), 1),
                "train_loss": interval_loss / max(interval_samples, 1),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "interval_seconds": interval_seconds,
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
            }
            append_jsonl(run_paths.metrics_file, step_record)
            logger.info(
                "Step %s/%s | train_loss=%.6f | val_loss=%.6f | "
                "AUC=%.6f | AuDET=%.6f | APCER@1%%BPCER=%.6f | "
                "FREUID=%.6f",
                step,
                max_steps,
                step_record["train_loss"],
                validation_metrics["loss"],
                validation_metrics["auc"],
                validation_metrics["audet"],
                validation_metrics["apcer_at_1pct_bpcer"],
                validation_metrics["freuid"],
            )

            current_freuid = validation_metrics["freuid"]
            is_new_best = (
                math.isfinite(current_freuid)
                and current_freuid < best_freuid
            )
            if is_new_best:
                best_freuid = current_freuid
            checkpoint_state = {
                "epoch": -1,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_freuid": best_freuid,
                "config": config,
                "type_to_id": config.get("data", {}).get("type_to_id"),
                "metrics": step_record,
            }
            save_checkpoint(
                checkpoint_state,
                run_paths.checkpoints / "last.pt",
            )
            step_checkpoint_path: Path | None = None
            if (
                save_first_n_step_checkpoints > 0
                and validation_index <= save_first_n_step_checkpoints
            ):
                step_checkpoint_path = (
                    run_paths.checkpoints / "steps" / (
                        f"validation_{validation_index:03d}"
                        f"_step_{step:06d}.pt"
                    )
                )
                save_checkpoint(
                    checkpoint_state,
                    step_checkpoint_path,
                )
            if is_new_best:
                save_checkpoint(
                    checkpoint_state,
                    run_paths.checkpoints / "best.pt",
                )
                logger.info(
                    "Saved new best checkpoint with FREUID %.6f",
                    best_freuid,
                )
            if (
                step_checkpoint_path is not None
                and bool(train_config.get("auto_infer_validation_checkpoints", False))
            ):
                submission_path = infer_validation_checkpoint(
                    config,
                    step_checkpoint_path,
                    validation_index,
                    step,
                )
                logger.info("Wrote public submission for validation %s: %s", validation_index, submission_path)

            model.train()
            interval_loss = 0.0
            interval_samples = 0
            interval_steps = 0
            interval_start = time.perf_counter()

        from .plot_metrics import plot_run_metrics

        plot_run_metrics(run_paths.root)
        return run_paths.root

    for epoch in range(start_epoch, epochs):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            maximum_batches=max_train_batches,
            logger=logger,
            log_interval=log_interval,
            negative_region_loss_weight=negative_region_loss_weight,
            soft_threshold_config=soft_threshold_loss_config,
            type_regularization_weight=type_regularization_weight,
            label_smoothing=label_smoothing,
            hard_pair_config=hard_pair_loss_config,
        )
        validation_metrics = validate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            maximum_batches=max_validation_batches,
            debug_output_path=(
                run_paths.root / "validation_debug.csv"
                if bool(train_config.get("save_validation_debug", False))
                else None
            ),
        )
        epoch_learning_rate = optimizer.param_groups[0]["lr"]

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "learning_rate": epoch_learning_rate,
            "epoch_seconds": time.perf_counter() - epoch_start,
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
        }
        append_jsonl(run_paths.metrics_file, epoch_record)
        logger.info(
            "Epoch %s/%s | train_loss=%.6f | val_loss=%.6f | "
            "AUC=%.6f | AuDET=%.6f | APCER@1%%BPCER=%.6f | "
            "FREUID=%.6f",
            epoch + 1,
            epochs,
            train_loss,
            validation_metrics["loss"],
            validation_metrics["auc"],
            validation_metrics["audet"],
            validation_metrics["apcer_at_1pct_bpcer"],
            validation_metrics["freuid"],
        )
        logger.info(
            "Epoch %s elapsed: %.1f seconds",
            epoch + 1,
            epoch_record["epoch_seconds"],
        )
        scheduler.step()

        current_freuid = validation_metrics["freuid"]
        is_new_best = (
            math.isfinite(current_freuid)
            and current_freuid < best_freuid
        )
        if is_new_best:
            best_freuid = current_freuid

        checkpoint_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_freuid": best_freuid,
            "config": config,
            "metrics": epoch_record,
        }
        save_checkpoint(
            checkpoint_state,
            run_paths.checkpoints / "last.pt",
        )
        if (
            save_first_n_epoch_checkpoints > 0
            and epoch + 1 <= save_first_n_epoch_checkpoints
        ):
            save_checkpoint(
                checkpoint_state,
                run_paths.checkpoints
                / "epochs"
                / f"epoch_{epoch + 1:03d}.pt",
            )

        if is_new_best:
            save_checkpoint(
                checkpoint_state,
                run_paths.checkpoints / "best.pt",
            )
            logger.info(
                "Saved new best checkpoint with FREUID %.6f",
                best_freuid,
            )

    from .plot_metrics import plot_run_metrics

    plot_run_metrics(run_paths.root)
    return run_paths.root


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.smoke_test:
        smoke_test_data_pipeline(config)
    else:
        train(
            config,
            resume_path=args.resume,
            run_id=args.run_id,
        )


if __name__ == "__main__":
    main()
