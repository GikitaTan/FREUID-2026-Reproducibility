"""Sample train images by label and estimate JPEG quality factors.

The estimate is derived from JPEG quantization tables, then mapped to the
nearest libjpeg-style quality value in [1, 100].
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


STD_LUMINANCE_QTABLE = [
    16,
    11,
    10,
    16,
    24,
    40,
    51,
    61,
    12,
    12,
    14,
    19,
    26,
    58,
    60,
    55,
    14,
    13,
    16,
    24,
    40,
    57,
    69,
    56,
    14,
    17,
    22,
    29,
    51,
    87,
    80,
    62,
    18,
    22,
    37,
    56,
    68,
    109,
    103,
    77,
    24,
    35,
    55,
    64,
    81,
    104,
    113,
    92,
    49,
    64,
    78,
    87,
    103,
    121,
    120,
    101,
    72,
    92,
    95,
    98,
    112,
    100,
    103,
    99,
]

STD_CHROMINANCE_QTABLE = [
    17,
    18,
    24,
    47,
    99,
    99,
    99,
    99,
    18,
    21,
    26,
    66,
    99,
    99,
    99,
    99,
    24,
    26,
    56,
    99,
    99,
    99,
    99,
    99,
    47,
    66,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
    99,
]


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_image_path(data_root: Path, csv_image_path: str) -> Path:
    relative_path = Path(csv_image_path)
    candidates = [
        data_root / relative_path,
        data_root / relative_path.parent / relative_path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not resolve image path. Tried: {tried}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Randomly sample real/fake train images and report average "
            "estimated JPEG QF."
        )
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("data/train_labels.csv"),
    )
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-label", type=int, default=0)
    parser.add_argument("--fake-label", type=int, default=1)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/shared/jpeg_qf_sample.json"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/shared/jpeg_qf_sample.csv"),
    )
    return parser.parse_args()


def scaled_qtable(base: list[int], quality: int) -> list[int]:
    if quality < 1 or quality > 100:
        raise ValueError(f"quality must be in [1, 100], got {quality}")
    scale = 5000 / quality if quality < 50 else 200 - quality * 2
    return [
        max(1, min(255, int((value * scale + 50) // 100)))
        for value in base
    ]


def estimate_jpeg_qf(image_path: Path) -> tuple[int, float, int]:
    """Estimate QF from quantization tables.

    Returns:
        estimated_qf, mean_squared_error, number_of_quantization_values_used.
    """

    with Image.open(image_path) as image:
        quantization = image.quantization

    if not quantization:
        raise ValueError("image has no JPEG quantization tables")

    observed_tables = [
        [int(value) for value in quantization[key]]
        for key in sorted(quantization)
        if len(quantization[key]) == 64
    ]
    if not observed_tables:
        raise ValueError("image has no 64-value JPEG quantization tables")

    bases = [STD_LUMINANCE_QTABLE, STD_CHROMINANCE_QTABLE]
    best_quality = 0
    best_mse = float("inf")
    value_count = sum(len(table) for table in observed_tables)

    for quality in range(1, 101):
        squared_error = 0.0
        for table_index, observed in enumerate(observed_tables):
            base = bases[min(table_index, len(bases) - 1)]
            expected = scaled_qtable(base, quality)
            squared_error += sum(
                (observed_value - expected_value) ** 2
                for observed_value, expected_value in zip(observed, expected)
            )
        mse = squared_error / value_count
        if mse < best_mse:
            best_mse = mse
            best_quality = quality

    return best_quality, best_mse, value_count


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    qfs = [row["qf"] for row in rows if row.get("qf") is not None]
    if not qfs:
        return {
            "sampled": len(rows),
            "valid": 0,
            "failed": len(rows),
            "mean_qf": None,
        }
    return {
        "sampled": len(rows),
        "valid": len(qfs),
        "failed": len(rows) - len(qfs),
        "mean_qf": statistics.fmean(qfs),
        "median_qf": statistics.median(qfs),
        "min_qf": min(qfs),
        "max_qf": max(qfs),
        "stdev_qf": statistics.stdev(qfs) if len(qfs) > 1 else 0.0,
    }


def sample_group(
    frame: pd.DataFrame,
    label_value: int,
    group_name: str,
    sample_size: int,
    rng: random.Random,
) -> pd.DataFrame:
    group = frame.loc[frame["label"] == label_value].copy()
    if group.empty:
        raise ValueError(f"No rows found for {group_name} label={label_value}")
    actual_size = min(sample_size, len(group))
    if actual_size < sample_size:
        print(
            f"{group_name}: requested {sample_size}, only {actual_size} rows exist",
            flush=True,
        )
    indexes = rng.sample(list(group.index), actual_size)
    return group.loc[indexes].reset_index(drop=True)


def build_report(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frame = pd.read_csv(args.labels_csv)
    required_columns = {"id", "image_path", "label"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{args.labels_csv} missing columns: {sorted(missing_columns)}"
        )

    rng = random.Random(args.seed)
    samples = {
        "real": sample_group(
            frame,
            args.real_label,
            "real",
            args.sample_size,
            rng,
        ),
        "fake": sample_group(
            frame,
            args.fake_label,
            "fake",
            args.sample_size,
            rng,
        ),
    }

    records: list[dict[str, Any]] = []
    for group_name, group_frame in samples.items():
        for row in group_frame.itertuples(index=False):
            record: dict[str, Any] = {
                "group": group_name,
                "id": str(row.id),
                "label": int(row.label),
                "csv_image_path": str(row.image_path),
                "image_path": None,
                "qf": None,
                "qf_mse": None,
                "qtable_values": None,
                "error": None,
            }
            try:
                image_path = resolve_image_path(args.data_root, str(row.image_path))
                qf, mse, value_count = estimate_jpeg_qf(image_path)
                record.update(
                    {
                        "image_path": str(image_path),
                        "qf": qf,
                        "qf_mse": mse,
                        "qtable_values": value_count,
                    }
                )
            except Exception as exc:
                record["error"] = str(exc)
            records.append(record)

    report = {
        "data_root": str(args.data_root),
        "labels_csv": str(args.labels_csv),
        "sample_size_per_group": args.sample_size,
        "seed": args.seed,
        "real_label": args.real_label,
        "fake_label": args.fake_label,
        "method": "nearest libjpeg-style quality from JPEG quantization tables",
        "groups": {
            name: summarize_group(
                [record for record in records if record["group"] == name]
            )
            for name in samples
        },
    }
    return report, records


def main() -> None:
    args = parse_args()
    report, records = build_report(args)

    ensure_dir(args.output_json.parent)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    ensure_dir(args.output_csv.parent)
    pd.DataFrame.from_records(records).to_csv(args.output_csv, index=False)

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {args.output_json}", flush=True)
    print(f"wrote {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
