"""Run TruFor detection inference and build a FREUID submission."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TruFor on the local FREUID public-test images"
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("Trufor/repo/TruFor-main/TruFor_train_test"),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("Trufor/weights_bundle/weights/trufor.pth.tar"),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/public_test/public_test"),
    )
    parser.add_argument(
        "--sample-submission",
        type=Path,
        default=Path("data/sample_submission.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/trufor"),
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--private-fill-value",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA float16 autocast to reduce memory and improve throughput.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="Optional smoke-test limit; the resulting submission is partial.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=25,
        help="Persist resumable public scores after this many new images.",
    )
    return parser.parse_args()


def load_trufor(
    source_dir: Path,
    weights_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the official TruFor model in a modern PyTorch environment."""

    source_dir = source_dir.resolve()
    weights_path = weights_path.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"TruFor source directory not found: {source_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"TruFor weights not found: {weights_path}")

    sys.path.insert(0, str(source_dir))
    previous_directory = Path.cwd()
    try:
        os.chdir(source_dir)
        from lib.config import config
        from lib.utils import get_model

        config.defrost()
        config.merge_from_file("lib/config/trufor_ph3.yaml")
        config.TEST.MODEL_FILE = str(weights_path)
        config.freeze()

        # TruFor's checkpoint is an official trusted artifact. PyTorch 2.6+
        # defaults to weights_only=True, which is incompatible with this file.
        checkpoint = torch.load(
            weights_path,
            map_location=device,
            weights_only=False,
        )
        model = get_model(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
    finally:
        os.chdir(previous_directory)

    metadata = {
        "epoch": checkpoint.get("epoch"),
        "checkpoint_keys": sorted(checkpoint.keys()),
    }
    return model, metadata


def load_image(path: Path) -> torch.Tensor:
    """Match the official TestDataset preprocessing exactly."""

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()
    return tensor.unsqueeze(0) / 256.0


def predict_score(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    image = load_image(image_path).to(device, non_blocking=True)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled and device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        _, _, detection, _ = model(image, save_np=False)
    if detection is None:
        raise RuntimeError("TruFor checkpoint did not produce a detection score")
    return float(torch.sigmoid(detection.float()).item())


def save_scores(records: list[dict[str, Any]], output_path: Path) -> None:
    frame = pd.DataFrame(records, columns=["id", "label", "seconds"])
    temporary_path = output_path.with_suffix(".tmp.csv")
    frame.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)


def run(args: argparse.Namespace) -> Path:
    if not 0.0 <= args.private_fill_value <= 1.0:
        raise ValueError("--private-fill-value must be between 0 and 1")
    if args.flush_every < 1:
        raise ValueError("--flush-every must be positive")
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("--max-images must be positive")

    source_dir = args.source_dir.resolve()
    weights_path = args.weights.resolve()
    input_dir = args.input_dir.resolve()
    sample_path = args.sample_submission.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    score_path = output_dir / "public_scores.csv"
    failure_path = output_dir / "failures.json"
    submission_path = output_dir / "submission.csv"
    manifest_path = output_dir / "inference_manifest.json"

    image_paths = sorted(input_dir.glob("*.jpeg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPEG images found in {input_dir}")
    sample = pd.read_csv(sample_path)
    if sample["id"].duplicated().any():
        raise ValueError("Sample submission contains duplicate IDs")

    local_ids = {path.stem for path in image_paths}
    missing_ids = local_ids - set(sample["id"])
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} local image IDs are absent from sample submission"
        )

    records: list[dict[str, Any]] = []
    completed: set[str] = set()
    if score_path.is_file():
        previous = pd.read_csv(score_path)
        if previous["id"].duplicated().any():
            raise ValueError(f"Duplicate IDs in resumable score file: {score_path}")
        stale_ids = set(previous["id"].astype(str)) - local_ids
        if stale_ids:
            raise ValueError(
                f"Resumable score file contains {len(stale_ids)} non-local IDs"
            )
        if (
            previous["label"].isna().any()
            or not previous["label"].between(0.0, 1.0).all()
        ):
            raise ValueError(f"Invalid probabilities in resumable score file: {score_path}")
        records = previous[["id", "label", "seconds"]].to_dict("records")
        completed = set(previous["id"])

    pending = [path for path in image_paths if path.stem not in completed]
    if args.max_images is not None:
        pending = pending[: args.max_images]

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model, checkpoint_metadata = load_trufor(
        source_dir=source_dir,
        weights_path=weights_path,
        device=device,
    )

    failures: list[dict[str, str]] = []
    started_at = time.time()
    new_since_flush = 0
    for image_path in tqdm(pending, desc="TruFor inference", unit="image"):
        image_started_at = time.time()
        try:
            score = predict_score(
                model=model,
                image_path=image_path,
                device=device,
                amp_enabled=args.amp,
            )
            records.append(
                {
                    "id": image_path.stem,
                    "label": score,
                    "seconds": time.time() - image_started_at,
                }
            )
            new_since_flush += 1
            if new_since_flush >= args.flush_every:
                save_scores(records, score_path)
                new_since_flush = 0
        except Exception as error:
            failures.append(
                {
                    "id": image_path.stem,
                    "path": str(image_path),
                    "error": repr(error),
                }
            )
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()

    save_scores(records, score_path)
    failure_path.write_text(
        json.dumps(failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    public_scores = pd.DataFrame(records)
    if public_scores["id"].duplicated().any():
        raise RuntimeError("Inference produced duplicate IDs")
    score_by_id = public_scores.set_index("id")["label"]

    submission = sample[["id"]].copy()
    submission["label"] = args.private_fill_value
    public_mask = submission["id"].isin(score_by_id.index)
    submission.loc[public_mask, "label"] = submission.loc[
        public_mask, "id"
    ].map(score_by_id)
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains missing labels")
    submission.to_csv(submission_path, index=False)

    complete = len(score_by_id) == len(image_paths) and not failures
    manifest = {
        "source_dir": str(source_dir),
        "weights": str(weights_path),
        "input_dir": str(input_dir),
        "sample_submission": str(sample_path),
        "device": str(device),
        "amp": bool(args.amp),
        "checkpoint": checkpoint_metadata,
        "local_image_count": len(image_paths),
        "predicted_image_count": len(score_by_id),
        "failure_count": len(failures),
        "submission_row_count": len(submission),
        "private_fill_value": args.private_fill_value,
        "complete": complete,
        "elapsed_seconds_this_run": time.time() - started_at,
        "label_min": float(score_by_id.min()) if len(score_by_id) else None,
        "label_max": float(score_by_id.max()) if len(score_by_id) else None,
        "label_mean": float(score_by_id.mean()) if len(score_by_id) else None,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if failures:
        raise RuntimeError(
            f"{len(failures)} images failed; see {failure_path}. "
            "Successful scores were saved and can be resumed."
        )
    if args.max_images is None and not complete:
        raise RuntimeError("Full inference ended without covering every image")
    return submission_path


def main() -> None:
    output_path = run(parse_args())
    print(f"Wrote TruFor submission: {output_path}")


if __name__ == "__main__":
    main()
