"""Create a complete submission from saved public raw-logit debug output."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", type=Path, required=True)
    parser.add_argument(
        "--sample-submission",
        type=Path,
        default=Path("data/sample_submission.csv"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-mode", choices=("probability", "rank"), default="rank")
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Positive sigmoid temperature used by probability mode.",
    )
    parser.add_argument("--private-fill-value", type=float, default=0.0)
    return parser.parse_args()


def rescore(
    debug_path: Path,
    sample_submission_path: Path,
    output_path: Path,
    score_mode: str = "rank",
    private_fill_value: float = 0.0,
    temperature: float = 1.0,
) -> Path:
    debug = pd.read_csv(debug_path)
    id_column = "image_id" if "image_id" in debug else "id"
    required = {id_column, "final_logit"}
    if not required.issubset(debug.columns):
        raise ValueError(f"Debug CSV must contain {sorted(required)}")
    if debug[id_column].duplicated().any() or debug["final_logit"].isna().any():
        raise ValueError("Debug IDs must be unique and final_logit must be complete")
    logits = debug.set_index(id_column)["final_logit"].astype(float)
    if score_mode == "rank":
        if len(logits) <= 1:
            scores = pd.Series(0.0, index=logits.index)
        else:
            scores = (logits.rank(method="average") - 1.0) / (len(logits) - 1.0)
    elif score_mode == "probability":
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        scores = pd.Series(
            torch.sigmoid(
                torch.tensor(logits.to_numpy(), dtype=torch.float32) / temperature
            ).numpy(),
            index=logits.index,
        )
    else:
        raise ValueError("score_mode must be probability or rank")

    sample = pd.read_csv(sample_submission_path)
    if sample["id"].duplicated().any():
        raise ValueError("Sample submission contains duplicate IDs")
    unknown_ids = set(scores.index) - set(sample["id"])
    if unknown_ids:
        raise ValueError(f"Debug CSV contains {len(unknown_ids)} unknown IDs")
    submission = sample[["id"]].copy()
    submission["label"] = float(private_fill_value)
    public_mask = submission["id"].isin(scores.index)
    submission.loc[public_mask, "label"] = submission.loc[public_mask, "id"].map(scores)
    if submission["label"].isna().any() or not submission["label"].between(0, 1).all():
        raise ValueError("Rescored submission contains invalid values")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    args = parse_args()
    output = rescore(
        args.debug,
        args.sample_submission,
        args.output,
        score_mode=args.score_mode,
        private_fill_value=args.private_fill_value,
        temperature=args.temperature,
    )
    print(f"output={output}")


if __name__ == "__main__":
    main()
