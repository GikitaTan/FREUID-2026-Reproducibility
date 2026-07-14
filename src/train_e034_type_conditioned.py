"""Run E034 type-conditioned affine calibration and write its audit tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .train import train
from .utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train E034 type-conditioned affine")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/e034_e023_type_conditioned_affine_5ep_halfval.yaml"),
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-id")
    return parser.parse_args()


def checkpoint_name(record: dict[str, Any]) -> str:
    return (
        f"validation_{int(record['validation_index']):03d}"
        f"_step_{int(record['step']):06d}"
    )


def load_metrics(run_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and "step" in json.loads(line)
    ]


def write_checkpoint_summary(run_dir: Path) -> Path:
    records = load_metrics(run_dir)
    baseline_path = Path(
        "outputs/runs/e023_e011_two_branch_affine_noisyor_5ep_halfval_v1/"
        "predictions/validation_008_step_022200_submission_debug.csv"
    )
    baseline = pd.read_csv(baseline_path).set_index("image_id")
    if "final_logit" not in baseline:
        baseline["final_logit"] = torch.logit(
            torch.tensor(
                baseline["final_prob"].to_numpy(), dtype=torch.float64
            ).clamp(1e-6, 1.0 - 1e-6)
        ).numpy()
    rows: list[dict[str, Any]] = []
    for record in records:
        name = checkpoint_name(record)
        debug_path = run_dir / "predictions" / f"{name}_submission_debug.csv"
        row = {
            "validation_index": int(record["validation_index"]),
            "step": int(record["step"]),
            "epoch_fraction": float(record["epoch_fraction"]),
            "checkpoint": f"checkpoints/steps/{name}.pt",
            "submission": f"predictions/{name}_submission.csv",
            "public_lb": "",
            "train_loss": record["train_loss"],
            "validation_loss": record["validation_loss"],
            "validation_auc": record["validation_auc"],
            "validation_audet": record["validation_audet"],
            "validation_apcer_at_1pct_bpcer": record[
                "validation_apcer_at_1pct_bpcer"
            ],
            "validation_freuid": record["validation_freuid"],
            "validation_bpcer": record["validation_bpcer"],
        }
        if debug_path.is_file():
            current = pd.read_csv(debug_path).set_index("image_id")
            joined = current.join(
                baseline[["final_logit", "final_prob"]],
                how="inner",
                rsuffix="_e023",
            )
            row["public_mean_abs_logit_diff_vs_e023"] = float(
                (joined["final_logit"] - joined["final_logit_e023"]).abs().mean()
            )
            row["public_max_abs_logit_diff_vs_e023"] = float(
                (joined["final_logit"] - joined["final_logit_e023"]).abs().max()
            )
            row["public_mean_abs_prob_diff_vs_e023"] = float(
                (joined["final_prob"] - joined["final_prob_e023"]).abs().mean()
            )
            row["public_max_abs_prob_diff_vs_e023"] = float(
                (joined["final_prob"] - joined["final_prob_e023"]).abs().max()
            )
        rows.append(row)
    output = run_dir / "predictions" / "checkpoint_summary.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def write_type_affine_summary(run_dir: Path) -> Path:
    records = load_metrics(run_dir)
    rows: list[dict[str, Any]] = []
    for record in records:
        name = checkpoint_name(record)
        checkpoint = torch.load(
            run_dir / "checkpoints" / "steps" / f"{name}.pt",
            map_location="cpu",
            weights_only=False,
        )
        mapping = checkpoint["type_to_id"]
        state = checkpoint["model"]
        for document_type, type_id in mapping.items():
            type_id = int(type_id)
            rows.append(
                {
                    "validation_index": int(record["validation_index"]),
                    "step": int(record["step"]),
                    "epoch_fraction": float(record["epoch_fraction"]),
                    "type": document_type,
                    "type_id": type_id,
                    "portrait_log_scale": float(state["type_portrait_log_scale"][type_id]),
                    "portrait_scale": float(state["type_portrait_log_scale"][type_id].exp()),
                    "portrait_bias": float(state["type_portrait_bias"][type_id]),
                    "text_log_scale": float(state["type_text_log_scale"][type_id]),
                    "text_scale": float(state["type_text_log_scale"][type_id].exp()),
                    "text_bias": float(state["type_text_bias"][type_id]),
                }
            )
    output = run_dir / "predictions" / "type_affine_by_checkpoint.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    run_dir = train(config, resume_path=args.resume, run_id=args.run_id)
    summary = write_checkpoint_summary(run_dir)
    affine = write_type_affine_summary(run_dir)
    print(f"checkpoint_summary={summary}")
    print(f"type_affine_summary={affine}")


if __name__ == "__main__":
    main()
