"""Measure how much label signal survives extreme image downsampling.

A linear classifier on 16x16 grayscale pixels cannot inspect fine document
details. Strong performance therefore indicates global rendering, template,
tone, border, or compression shortcuts rather than robust fraud reasoning.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

from .dataset import (
    resolve_image_path,
    stratified_group_train_validation_split,
    stratified_train_validation_split,
)
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate low-resolution linear shortcut baselines"
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data/train_labels.csv"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--hash-csv",
        type=Path,
        default=Path("outputs/shared/train_perceptual_hashes.csv"),
    )
    parser.add_argument("--image-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/shared/low_resolution_shortcut_audit.json"),
    )
    return parser.parse_args()


def read_feature(
    row: tuple[str, str],
    data_root: Path,
    image_size: int,
) -> tuple[str, np.ndarray]:
    """Load one image and reduce it to normalized grayscale pixels."""

    image_id, csv_path = row
    image_path = resolve_image_path(data_root, csv_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"OpenCV could not read {image_path}")
    resized = cv2.resize(
        image,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA,
    )
    return image_id, resized.reshape(-1).astype(np.float32) / 255.0


def extract_features(
    frame: pd.DataFrame,
    data_root: Path,
    image_size: int,
    workers: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Extract ordered low-resolution features using parallel image reads."""

    rows = list(
        frame[["id", "image_path"]].itertuples(index=False, name=None)
    )
    feature_by_id: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for image_id, feature in executor.map(
            lambda row: read_feature(row, data_root, image_size),
            rows,
        ):
            feature_by_id[image_id] = feature
    features = np.stack([feature_by_id[image_id] for image_id in frame["id"]])
    index_by_id = {
        image_id: index for index, image_id in enumerate(frame["id"])
    }
    return features, index_by_id


def evaluate_split(
    name: str,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    features: np.ndarray,
    index_by_id: dict[str, int],
    seed: int,
) -> dict[str, float | int | str]:
    """Fit one linear classifier and return validation ROC AUC."""

    train_indices = np.fromiter(
        (index_by_id[image_id] for image_id in train_frame["id"]),
        dtype=np.int64,
    )
    validation_indices = np.fromiter(
        (index_by_id[image_id] for image_id in validation_frame["id"]),
        dtype=np.int64,
    )
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=300,
        tol=1e-5,
        average=True,
        random_state=seed,
    )
    classifier.fit(
        features[train_indices],
        train_frame["label"].to_numpy(),
    )
    scores = classifier.predict_proba(features[validation_indices])[:, 1]
    return {
        "split": name,
        "train_count": len(train_frame),
        "validation_count": len(validation_frame),
        "auc": float(
            roc_auc_score(validation_frame["label"].to_numpy(), scores)
        ),
    }


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.train_csv)
    features, index_by_id = extract_features(
        frame=frame,
        data_root=args.data_root,
        image_size=args.image_size,
        workers=args.workers,
    )

    random_split = stratified_train_validation_split(
        frame,
        validation_fraction=0.2,
        seed=args.seed,
    )
    hashes = pd.read_csv(args.hash_csv, usecols=["id", "phash"])
    groups = frame["id"].map(hashes.set_index("id")["phash"])
    if groups.isna().any():
        raise ValueError("Hash CSV does not cover all training IDs")
    group_split = stratified_group_train_validation_split(
        frame,
        groups=groups,
        n_splits=5,
        fold=0,
        seed=args.seed,
    )

    report = {
        "description": (
            "Linear SGD classifier on aggressively downsampled grayscale pixels"
        ),
        "image_size": args.image_size,
        "feature_count": int(features.shape[1]),
        "results": [
            evaluate_split(
                "stratified_random",
                random_split.train,
                random_split.validation,
                features,
                index_by_id,
                args.seed,
            ),
            evaluate_split(
                "stratified_group_phash",
                group_split.train,
                group_split.validation,
                features,
                index_by_id,
                args.seed,
            ),
        ],
    }
    ensure_dir(args.output.parent)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
