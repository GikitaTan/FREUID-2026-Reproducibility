"""Sequential leave-one-type-out cross-validation training."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .train import train
from .utils import ensure_dir, load_yaml, sanitize_run_name, save_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one FREUID model per held-out document type"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/type_5fold.yaml"),
    )
    parser.add_argument(
        "--cv-id",
        default="type_5fold_v1",
        help="Name used for fold run IDs and the aggregate summary directory.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        action="append",
        help="Optional zero-based fold to run. Repeat to select multiple folds.",
    )
    return parser.parse_args()


def read_best_metrics(run_directory: Path) -> dict[str, Any]:
    """Read the lowest-FREUID epoch from one completed fold."""

    records = [
        json.loads(line)
        for line in (run_directory / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    valid_records = [
        record
        for record in records
        if math.isfinite(float(record.get("validation_freuid", float("nan"))))
    ]
    if not valid_records:
        raise RuntimeError(f"No finite validation metrics found in {run_directory}")
    return min(valid_records, key=lambda record: record["validation_freuid"])


def completed_progress(run_directory: Path) -> tuple[int, int]:
    """Return the latest completed epoch and optimizer step."""

    metrics_path = run_directory / "metrics.jsonl"
    if not metrics_path.is_file():
        return 0, 0
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    completed_epochs = max(
        (int(record.get("epoch", 0)) for record in records),
        default=0,
    )
    completed_steps = max(
        (int(record.get("step", 0)) for record in records),
        default=0,
    )
    return completed_epochs, completed_steps


def summarize_folds(
    cv_id: str,
    fold_records: list[dict[str, Any]],
    output_root: Path,
    config: dict[str, Any],
) -> Path:
    """Write macro mean/std metrics across completed held-out types."""

    metric_names = (
        "validation_auc",
        "validation_audet",
        "validation_apcer_at_1pct_bpcer",
        "validation_freuid",
    )
    aggregate: dict[str, Any] = {
        "cv_id": cv_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fold_count": len(fold_records),
        "folds": fold_records,
        "macro": {},
    }
    for metric_name in metric_names:
        values = np.asarray(
            [record[metric_name] for record in fold_records],
            dtype=np.float64,
        )
        aggregate["macro"][metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    summary_directory = ensure_dir(output_root / "cv" / cv_id)
    save_yaml(config, summary_directory / "base_config.yaml")
    summary_path = summary_directory / "summary.json"
    summary_path.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    from .plot_metrics import plot_cv_summary, plot_run_metrics

    for record in fold_records:
        plot_run_metrics(record["run_directory"])
    plot_cv_summary(summary_directory)
    return summary_path


def run_cross_validation(
    config: dict[str, Any],
    cv_id: str,
    selected_folds: list[int] | None = None,
) -> Path:
    """Train selected folds, each in an isolated standard run directory."""

    data_config = config.get("data", {})
    split_method = str(data_config.get("split_method", ""))
    if split_method != "leave_one_type_out":
        raise ValueError(
            "Cross-validation config must use split_method=leave_one_type_out"
        )

    frame = pd.read_csv(data_config.get("train_csv", "data/train_labels.csv"))
    type_column = str(data_config.get("type_column", "type"))
    document_types = sorted(frame[type_column].astype(str).unique())
    if len(document_types) != 5:
        raise ValueError(
            f"Expected exactly five document types, found {document_types}"
        )

    folds = (
        list(range(len(document_types)))
        if selected_folds is None
        else sorted(set(selected_folds))
    )
    invalid_folds = [
        fold for fold in folds if not 0 <= fold < len(document_types)
    ]
    if invalid_folds:
        raise ValueError(f"Invalid folds: {invalid_folds}")

    safe_cv_id = sanitize_run_name(cv_id)
    fold_records: list[dict[str, Any]] = []
    for fold in folds:
        validation_type = document_types[fold]
        fold_config = deepcopy(config)
        fold_config.setdefault("data", {})["validation_type"] = validation_type
        fold_config.setdefault("output", {})["experiment_name"] = (
            f"{safe_cv_id}_fold{fold}"
        )
        run_id = (
            f"{safe_cv_id}_fold{fold}_"
            f"{sanitize_run_name(validation_type.lower())}"
        )
        output_root = Path(
            fold_config.get("output", {}).get("root", "outputs")
        )
        run_directory = output_root / "runs" / run_id
        fold_train_config = fold_config.get("train", {})
        max_steps_value = fold_train_config.get("max_steps")
        target_steps = (
            int(max_steps_value) if max_steps_value is not None else 0
        )
        target_epochs = int(fold_train_config.get("epochs", 1))
        finished_epochs, finished_steps = completed_progress(run_directory)
        is_complete = (
            finished_steps >= target_steps
            if target_steps > 0
            else finished_epochs >= target_epochs
        )
        if is_complete:
            print(
                f"Skipping completed fold {fold}: {validation_type} "
                f"(epochs={finished_epochs}/{target_epochs}, "
                f"steps={finished_steps}/{target_steps})"
            )
        else:
            last_checkpoint = run_directory / "checkpoints" / "last.pt"
            if run_directory.exists() and not last_checkpoint.is_file():
                raise RuntimeError(
                    f"Incomplete run has no resumable checkpoint: "
                    f"{run_directory}. Use a new --cv-id."
                )
            run_directory = train(
                fold_config,
                resume_path=(
                    last_checkpoint if last_checkpoint.is_file() else None
                ),
                run_id=None if last_checkpoint.is_file() else run_id,
            )
        best_metrics = read_best_metrics(run_directory)
        fold_records.append(
            {
                "fold": fold,
                "validation_type": validation_type,
                "run_directory": str(run_directory),
                **best_metrics,
            }
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summarize_folds(
        cv_id=safe_cv_id,
        fold_records=fold_records,
        output_root=Path(config.get("output", {}).get("root", "outputs")),
        config=config,
    )


def main() -> None:
    args = parse_args()
    summary_path = run_cross_validation(
        config=load_yaml(args.config),
        cv_id=args.cv_id,
        selected_folds=args.fold,
    )
    print(f"Wrote cross-validation summary: {summary_path}")


if __name__ == "__main__":
    main()
