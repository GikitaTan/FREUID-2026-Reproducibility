"""Infer public document types from low-resolution template appearance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .dataset import resolve_image_path
from .infer import build_local_public_test_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=Path("data/train_labels.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--sample-submission",
        type=Path,
        default=Path("data/sample_submission.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/shared/public_document_types.csv"),
    )
    parser.add_argument("--samples-per-type", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def low_resolution_features(path: Path, size: tuple[int, int] = (16, 10)) -> np.ndarray:
    """Return cheap template features while asking JPEG for a reduced decode."""

    with Image.open(path) as image_file:
        image_file.draft("RGB", size)
        image = image_file.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def sample_training_rows(
    frame: pd.DataFrame,
    samples_per_type: int,
    seed: int,
) -> pd.DataFrame:
    if samples_per_type <= 0:
        raise ValueError("samples_per_type must be positive")
    if "type" not in frame or "image_path" not in frame:
        raise ValueError("Training CSV must contain type and image_path columns")
    rows = []
    for _, group in frame.groupby("type", sort=True):
        rows.append(
            group.sample(
                n=min(samples_per_type, len(group)),
                random_state=seed,
                replace=False,
            )
        )
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    args = parse_args()
    training = sample_training_rows(
        pd.read_csv(args.train_csv),
        samples_per_type=args.samples_per_type,
        seed=args.seed,
    )
    train_features = np.stack(
        [
            low_resolution_features(
                resolve_image_path(args.data_root, str(row.image_path))
            )
            for row in training.itertuples(index=False)
        ]
    )
    labels = training["type"].astype(str).to_numpy()
    fit_indices, validation_indices = train_test_split(
        np.arange(len(training)),
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )
    audit_model = LogisticRegression(C=0.1, max_iter=300)
    audit_model.fit(train_features[fit_indices], labels[fit_indices])
    validation_accuracy = accuracy_score(
        labels[validation_indices],
        audit_model.predict(train_features[validation_indices]),
    )

    model = LogisticRegression(C=0.1, max_iter=300)
    model.fit(train_features, labels)
    public = build_local_public_test_frame(args.data_root, args.sample_submission)
    public_paths = [
        resolve_image_path(args.data_root, str(image_path))
        for image_path in public["image_path"]
    ]
    public_features = np.stack(
        [low_resolution_features(path) for path in public_paths]
    )
    probabilities = model.predict_proba(public_features)
    predicted_indices = probabilities.argmax(axis=1)
    output = pd.DataFrame(
        {
            "id": public["id"],
            "type": model.classes_[predicted_indices],
            "type_confidence": probabilities.max(axis=1),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"validation_accuracy={validation_accuracy:.6f}")
    print(output["type"].value_counts().sort_index().to_string())
    print(f"mean_confidence={output['type_confidence'].mean():.6f}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
