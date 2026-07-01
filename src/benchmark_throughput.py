"""Benchmark FREUID input loading and ConvNeXt GPU throughput separately."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW

from .dataset import build_train_validation_loaders
from .model import build_convnext_tiny
from .train import autocast_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark training throughput")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=("loader", "dual-loader", "gpu", "combined"),
        required=True,
    )
    return parser.parse_args()


def build_loader(args: argparse.Namespace):
    train_loader, _ = build_train_validation_loaders(
        csv_path=Path("data/train_labels.csv"),
        data_root=Path("data"),
        image_size=224,
        batch_size=args.batch_size,
        validation_fraction=0.2,
        seed=42,
        num_workers=args.workers,
        split_method="leave_one_type_out",
        validation_type="BENIN/DL",
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )
    return train_loader


def run_loader(args: argparse.Namespace) -> None:
    loader = build_loader(args)
    start = time.perf_counter()
    image_count = 0
    pass_seconds: list[float] = []
    for _ in range(args.passes):
        pass_start = time.perf_counter()
        iterator = iter(loader)
        for _ in range(args.batches):
            batch = next(iterator)
            image_count += len(batch["label"])
        pass_seconds.append(time.perf_counter() - pass_start)
    elapsed = time.perf_counter() - start
    print(
        {
            "mode": "loader",
            "workers": args.workers,
            "prefetch_factor": args.prefetch_factor,
            "persistent_workers": args.persistent_workers,
            "passes": args.passes,
            "pass_seconds": pass_seconds,
            "batches_per_second": (
                args.batches * args.passes / elapsed
            ),
            "images_per_second": image_count / elapsed,
            "elapsed_seconds": elapsed,
        }
    )


def run_dual_loader(args: argparse.Namespace) -> None:
    """Verify train and validation worker pools can remain alive together."""

    train_loader, validation_loader = build_train_validation_loaders(
        csv_path=Path("data/train_labels.csv"),
        data_root=Path("data"),
        image_size=224,
        batch_size=args.batch_size,
        validation_fraction=0.2,
        seed=42,
        num_workers=args.workers,
        split_method="leave_one_type_out",
        validation_type="BENIN/DL",
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )
    timings: dict[str, float] = {}
    for name, loader in (
        ("train_first", train_loader),
        ("validation_first", validation_loader),
        ("train_second", train_loader),
        ("validation_second", validation_loader),
    ):
        start = time.perf_counter()
        iterator = iter(loader)
        for _ in range(args.batches):
            next(iterator)
        timings[name] = time.perf_counter() - start
    print(
        {
            "mode": "dual-loader",
            "workers_per_loader": args.workers,
            "persistent_workers": args.persistent_workers,
            "timings": timings,
        }
    )


def build_training_objects(batch_size: int):
    device = torch.device("cuda")
    model = build_convnext_tiny(pretrained=False).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda")
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    targets = torch.randint(
        0,
        2,
        (batch_size,),
        device=device,
        dtype=torch.float32,
    )
    return device, model, optimizer, criterion, scaler, images, targets


def train_step(
    device,
    model,
    optimizer,
    criterion,
    scaler,
    images,
    targets,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, True):
        logits = model(images).squeeze(1)
        loss = criterion(logits, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def run_gpu(args: argparse.Namespace) -> None:
    objects = build_training_objects(args.batch_size)
    for _ in range(args.warmup):
        train_step(*objects)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.batches):
        train_step(*objects)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(
        {
            "mode": "gpu",
            "batches_per_second": args.batches / elapsed,
            "images_per_second": args.batches * args.batch_size / elapsed,
            "elapsed_seconds": elapsed,
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated() / 1024**3
            ),
        }
    )


def run_combined(args: argparse.Namespace) -> None:
    loader = build_loader(args)
    iterator = iter(loader)
    device = torch.device("cuda")
    model = build_convnext_tiny(pretrained=False).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda")

    for _ in range(args.warmup):
        batch = next(iterator)
        train_step(
            device,
            model,
            optimizer,
            criterion,
            scaler,
            batch["image"].to(device, non_blocking=True),
            batch["label"].to(device, non_blocking=True),
        )
    torch.cuda.synchronize()
    start = time.perf_counter()
    image_count = 0
    for _ in range(args.batches):
        batch = next(iterator)
        image_count += len(batch["label"])
        train_step(
            device,
            model,
            optimizer,
            criterion,
            scaler,
            batch["image"].to(device, non_blocking=True),
            batch["label"].to(device, non_blocking=True),
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(
        {
            "mode": "combined",
            "workers": args.workers,
            "prefetch_factor": args.prefetch_factor,
            "persistent_workers": args.persistent_workers,
            "batches_per_second": args.batches / elapsed,
            "images_per_second": image_count / elapsed,
            "elapsed_seconds": elapsed,
        }
    )


def main() -> None:
    args = parse_args()
    if args.mode == "loader":
        run_loader(args)
    elif args.mode == "dual-loader":
        run_dual_loader(args)
    elif args.mode == "gpu":
        run_gpu(args)
    else:
        run_combined(args)


if __name__ == "__main__":
    main()
