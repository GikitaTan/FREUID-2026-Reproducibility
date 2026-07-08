"""Copy the first N completed epoch checkpoints from a running FREUID run."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-epoch", type=int, default=10)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    return parser.parse_args()


def completed_epochs(metrics_path: Path) -> list[int]:
    if not metrics_path.is_file():
        return []
    epochs: list[int] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        epoch = record.get("epoch")
        if epoch is not None:
            epochs.append(int(epoch))
    return sorted(set(epochs))


def checkpoint_epoch(checkpoint_path: Path) -> int | None:
    if not checkpoint_path.is_file():
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch_index = checkpoint.get("epoch")
    if epoch_index is None:
        return None
    return int(epoch_index) + 1


def copy_checkpoint(last_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    shutil.copy2(last_path, temporary_path)
    temporary_path.replace(output_path)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    metrics_path = run_dir / "metrics.jsonl"
    last_path = run_dir / "checkpoints" / "last.pt"
    output_dir = run_dir / "checkpoints" / "epochs"
    log_path = output_dir / "watch_epoch_checkpoints.log"
    output_dir.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} {message}\n")

    log(f"watching {run_dir} up to epoch {args.max_epoch}")
    while True:
        epochs = [epoch for epoch in completed_epochs(metrics_path) if epoch <= args.max_epoch]
        for epoch in epochs:
            output_path = output_dir / f"epoch_{epoch:03d}.pt"
            if output_path.is_file():
                continue
            for _ in range(120):
                observed_epoch = checkpoint_epoch(last_path)
                if observed_epoch == epoch:
                    copy_checkpoint(last_path, output_path)
                    log(f"saved {output_path.name}")
                    break
                time.sleep(1.0)

        saved = sorted(output_dir.glob("epoch_*.pt"))
        if len(saved) >= args.max_epoch:
            log("done")
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
