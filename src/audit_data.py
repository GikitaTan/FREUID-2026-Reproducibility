"""Read-only data audit for the local FREUID competition files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from .dataset import resolve_image_path
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit local FREUID data")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/shared/data_audit.json"),
    )
    parser.add_argument(
        "--image-sample-size",
        type=int,
        default=1000,
        help="Number of evenly spaced train images to inspect.",
    )
    return parser.parse_args()


def frame_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize schema, nulls, uniqueness, and selected distributions."""

    summary: dict[str, Any] = {
        "rows": len(frame),
        "columns": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "null_counts": {
            column: int(count) for column, count in frame.isna().sum().items()
        },
    }
    if "id" in frame:
        summary["duplicate_ids"] = int(frame["id"].duplicated().sum())
    if "image_path" in frame:
        summary["duplicate_image_paths"] = int(
            frame["image_path"].duplicated().sum()
        )
    for column in ("label", "is_digital", "type"):
        if column in frame:
            summary[f"{column}_counts"] = {
                str(key): int(value)
                for key, value in frame[column].value_counts().items()
            }
    return summary


def sample_image_summary(
    image_paths: list[Path],
    sample_size: int,
) -> dict[str, Any]:
    """Inspect an evenly spaced sample without decoding the full dataset."""

    if sample_size <= 0 or not image_paths:
        return {"sampled": 0}

    step = max(1, len(image_paths) // sample_size)
    sampled_paths = image_paths[::step][:sample_size]
    dimensions: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    exif_orientations: Counter[str] = Counter()
    failures: list[str] = []

    for image_path in sampled_paths:
        try:
            with Image.open(image_path) as image:
                dimensions[f"{image.width}x{image.height}"] += 1
                modes[image.mode] += 1
                orientation = image.getexif().get(274, "none")
                exif_orientations[str(orientation)] += 1
        except Exception:
            failures.append(str(image_path))

    return {
        "sampled": len(sampled_paths),
        "dimensions": dict(dimensions.most_common()),
        "modes": dict(modes.most_common()),
        "exif_orientation": dict(exif_orientations.most_common()),
        "failure_count": len(failures),
        "failure_examples": failures[:10],
    }


def audit(data_root: Path, image_sample_size: int) -> dict[str, Any]:
    """Build a serializable audit report from local files."""

    train_csv = data_root / "train_labels.csv"
    train_sample_csv = data_root / "train_sample_labels.csv"
    submission_csv = data_root / "sample_submission.csv"

    train_frame = pd.read_csv(train_csv)
    train_sample_frame = pd.read_csv(train_sample_csv)
    submission_frame = pd.read_csv(submission_csv)

    missing_train_paths: list[str] = []
    id_path_mismatches = 0
    resolved_train_paths: list[Path] = []
    for row in train_frame.itertuples(index=False):
        try:
            image_path = resolve_image_path(data_root, row.image_path)
            resolved_train_paths.append(image_path)
        except FileNotFoundError:
            missing_train_paths.append(row.image_path)
        if Path(row.image_path).stem != row.id:
            id_path_mismatches += 1

    public_dir = data_root / "public_test" / "public_test"
    public_paths = sorted(public_dir.glob("*.jpeg"))
    public_ids = {path.stem for path in public_paths}
    submission_ids = set(submission_frame["id"])

    return {
        "train": frame_summary(train_frame),
        "train_sample": frame_summary(train_sample_frame),
        "sample_submission": frame_summary(submission_frame),
        "path_integrity": {
            "missing_train_images": len(missing_train_paths),
            "missing_train_examples": missing_train_paths[:10],
            "id_path_stem_mismatches": id_path_mismatches,
        },
        "test_coverage": {
            "local_public_images": len(public_ids),
            "public_ids_in_submission": len(public_ids & submission_ids),
            "public_ids_missing_from_submission": len(
                public_ids - submission_ids
            ),
            "submission_ids_without_local_public_image": len(
                submission_ids - public_ids
            ),
        },
        "train_image_sample": sample_image_summary(
            sorted(resolved_train_paths),
            image_sample_size,
        ),
        "public_image_sample": sample_image_summary(
            public_paths,
            min(image_sample_size, len(public_paths)),
        ),
    }


def main() -> None:
    args = parse_args()
    report = audit(args.data_root, args.image_sample_size)
    ensure_dir(args.output.parent)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Audit report written to {args.output}")


if __name__ == "__main__":
    main()
