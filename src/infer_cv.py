"""Run inference for five type-held-out folds and average submissions."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .infer import run_inference
from .utils import ensure_dir, load_yaml, sanitize_run_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average public-test predictions from five fold models"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/type_5fold.yaml"),
    )
    parser.add_argument(
        "--cv-id",
        required=True,
        help="CV ID used by src.train_cv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Final averaged submission path.",
    )
    parser.add_argument(
        "--checkpoint-kind",
        choices=("best", "last"),
        default="best",
        help="Use each fold's best or last checkpoint.",
    )
    return parser.parse_args()


def find_fold_checkpoints(
    output_root: Path,
    cv_id: str,
    checkpoint_kind: str = "best",
) -> list[Path]:
    """Return exactly five selected checkpoints ordered by fold index."""

    safe_cv_id = sanitize_run_name(cv_id)
    runs_root = output_root / "runs"
    checkpoints: list[Path] = []
    for fold in range(5):
        matches = sorted(
            runs_root.glob(
                f"{safe_cv_id}_fold{fold}_*/checkpoints/"
                f"{checkpoint_kind}.pt"
            )
        )
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one {checkpoint_kind} checkpoint for fold {fold}, "
                f"found {len(matches)}: {matches}"
            )
        checkpoints.append(matches[0])
    return checkpoints


def run_cv_inference(
    config: dict[str, Any],
    cv_id: str,
    output_path: Path | None = None,
    checkpoint_kind: str = "best",
) -> Path:
    """Predict each fold, average labels, and validate submission ordering."""

    output_root = Path(config.get("output", {}).get("root", "outputs"))
    safe_cv_id = sanitize_run_name(cv_id)
    ensemble_directory = ensure_dir(output_root / "cv" / safe_cv_id)
    if output_path is None:
        output_path = (
            ensemble_directory
            / f"submission_{checkpoint_kind}_mean.csv"
        )
    ensure_dir(output_path.parent)

    checkpoints = find_fold_checkpoints(
        output_root,
        safe_cv_id,
        checkpoint_kind=checkpoint_kind,
    )
    fold_submissions: list[pd.DataFrame] = []
    manifest: dict[str, Any] = {
        "cv_id": safe_cv_id,
        "checkpoint_kind": checkpoint_kind,
        "checkpoints": [],
        "output": str(output_path),
    }
    for fold, checkpoint in enumerate(checkpoints):
        fold_output = (
            checkpoint.parent.parent
            / "predictions"
            / f"submission_{checkpoint_kind}.csv"
        )
        run_inference(
            config=config,
            checkpoint_path=checkpoint,
            output_path=fold_output,
        )
        submission = pd.read_csv(fold_output)
        if submission["id"].duplicated().any():
            raise RuntimeError(f"Fold {fold} submission has duplicate IDs")
        fold_submissions.append(submission)
        manifest["checkpoints"].append(
            {
                "fold": fold,
                "checkpoint": str(checkpoint),
                "submission": str(fold_output),
            }
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    reference_ids = fold_submissions[0]["id"]
    for fold, submission in enumerate(fold_submissions[1:], start=1):
        if not submission["id"].equals(reference_ids):
            raise RuntimeError(f"Fold {fold} submission ID order differs")

    label_matrix = pd.concat(
        [submission["label"] for submission in fold_submissions],
        axis=1,
    )
    averaged = pd.DataFrame(
        {
            "id": reference_ids,
            "label": label_matrix.mean(axis=1),
        }
    )
    if averaged["label"].isna().any():
        raise RuntimeError("Averaged submission contains missing labels")
    if not averaged["label"].between(0.0, 1.0).all():
        raise RuntimeError("Averaged probabilities fall outside [0, 1]")
    averaged.to_csv(output_path, index=False)

    manifest["row_count"] = len(averaged)
    manifest["label_min"] = float(averaged["label"].min())
    manifest["label_max"] = float(averaged["label"].max())
    manifest["label_mean"] = float(averaged["label"].mean())
    (
        ensemble_directory
        / f"inference_manifest_{checkpoint_kind}.json"
    ).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    args = parse_args()
    output_path = run_cv_inference(
        config=load_yaml(args.config),
        cv_id=args.cv_id,
        output_path=args.output,
        checkpoint_kind=args.checkpoint_kind,
    )
    print(f"Wrote averaged submission: {output_path}")


if __name__ == "__main__":
    main()
