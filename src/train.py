"""Training entry point for the first ConvNeXt-Tiny baseline."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

from .dataset import build_train_validation_loaders
from .metrics import compute_binary_metrics, compute_freuid_score
from .model import build_model_from_config
from .utils import (
    append_jsonl,
    build_logger,
    create_run_paths,
    ensure_dir,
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
        tuple(train_batch["image"].shape),
    )
    logger.info(
        "Validation split: %s rows; batch image shape: %s",
        len(validation_loader.dataset),
        tuple(validation_batch["image"].shape),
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


def limit_reached(batch_index: int, maximum_batches: int | None) -> bool:
    """Return whether a debug batch limit has been reached."""

    return maximum_batches is not None and batch_index >= maximum_batches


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
    images: torch.Tensor,
) -> tuple[torch.Tensor, Any]:
    """Run a model and return image-level logits plus the raw output."""

    output = model(images)
    return extract_image_logits(output), output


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
) -> float:
    """Run one optimization epoch and return sample-weighted mean loss."""

    model.train()
    total_loss = 0.0
    total_samples = 0
    epoch_start = time.perf_counter()

    for batch_index, batch in enumerate(loader):
        if limit_reached(batch_index, maximum_batches):
            break

        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, amp_enabled):
            logits, _ = forward_image_logits(model, images)
            loss = criterion(logits, targets)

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

        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            logits, raw_output = forward_image_logits(model, images)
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
                    "final_prob": float(probabilities[row_index]),
                    "local_mil_prob": float(local_probs[row_index]),
                    "global_prob": float(global_probs[row_index]),
                }
                if region_probs is not None:
                    for region_index in range(region_probs.shape[1]):
                        row[f"r{region_index + 1}_prob"] = float(
                            region_probs[row_index, region_index]
                        )
                debug_rows.append(row)

    if total_samples == 0:
        raise RuntimeError("Validation loader produced no samples")

    results = {"loss": total_loss / total_samples}
    try:
        results.update(compute_binary_metrics(all_targets, all_scores))
    except ValueError:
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
        pd.DataFrame(debug_rows).to_csv(debug_output_path, index=False)
    return results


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

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 1e-4)),
        weight_decay=float(train_config.get("weight_decay", 1e-4)),
    )
    epochs = int(train_config.get("epochs", 10))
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
    save_first_n_epoch_checkpoints = int(
        train_config.get("save_first_n_epoch_checkpoints", 0) or 0
    )
    save_first_n_step_checkpoints = int(
        train_config.get("save_first_n_step_checkpoints", 0) or 0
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
        scheduler.load_state_dict(checkpoint["scheduler"])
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

    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if validation_interval_steps <= 0:
            raise ValueError("validation_interval_steps must be positive")
        if gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive"
            )

        model.train()
        train_iterator = iter(train_loader)
        interval_loss = 0.0
        interval_samples = 0
        interval_start = time.perf_counter()
        validation_index = 0
        for step in range(start_step + 1, max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_samples = 0
            for _ in range(gradient_accumulation_steps):
                try:
                    batch = next(train_iterator)
                except StopIteration:
                    train_iterator = iter(train_loader)
                    batch = next(train_iterator)

                images = batch["image"].to(device, non_blocking=True)
                targets = batch["label"].to(device, non_blocking=True)
                with autocast_context(device, amp_enabled):
                    logits, _ = forward_image_logits(model, images)
                    loss = criterion(logits, targets)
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
            if log_interval > 0 and step % log_interval == 0:
                elapsed = time.perf_counter() - interval_start
                logger.info(
                    "Train progress: step=%s/%s, interval_loss=%.6f, "
                    "%.2f steps/s",
                    step,
                    max_steps,
                    interval_loss / max(interval_samples, 1),
                    min(validation_interval_steps, step - start_step)
                    / max(elapsed, 1e-6),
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
                    run_paths.root / "validation_debug.csv"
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
                current_freuid == current_freuid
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
                "best_freuid": best_freuid,
                "config": config,
                "metrics": step_record,
            }
            save_checkpoint(
                checkpoint_state,
                run_paths.checkpoints / "last.pt",
            )
            if (
                save_first_n_step_checkpoints > 0
                and validation_index <= save_first_n_step_checkpoints
            ):
                save_checkpoint(
                    checkpoint_state,
                    run_paths.checkpoints
                    / "steps"
                    / (
                        f"validation_{validation_index:03d}"
                        f"_step_{step:06d}.pt"
                    ),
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

            model.train()
            interval_loss = 0.0
            interval_samples = 0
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
            current_freuid == current_freuid
            and current_freuid < best_freuid
        )
        if is_new_best:
            best_freuid = current_freuid

        checkpoint_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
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
