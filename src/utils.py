"""Shared utilities for reproducibility, paths, configuration, and logging."""

from __future__ import annotations

import logging
import random
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass(frozen=True)
class RunPaths:
    """Filesystem locations owned by one training run."""

    run_id: str
    root: Path
    checkpoints: Path
    predictions: Path
    log_file: Path
    metrics_file: Path
    config_file: Path
    metadata_file: Path
    events_file: Path


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in config file: {path}")
    return config


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Write a YAML mapping with stable UTF-8 formatting."""

    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(
            data,
            stream,
            allow_unicode=True,
            sort_keys=False,
        )
    return output_path


def sanitize_run_name(value: str) -> str:
    """Convert a human-readable experiment name into a directory-safe token."""

    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    normalized = normalized.strip("._-")
    return normalized or "run"


def create_run_paths(
    output_root: str | Path,
    experiment_name: str,
    run_id: str | None = None,
) -> RunPaths:
    """Create an isolated directory for one new training invocation."""

    runs_root = ensure_dir(Path(output_root) / "runs")
    if run_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_id = f"{timestamp}_{sanitize_run_name(experiment_name)}"
    else:
        run_id = sanitize_run_name(run_id)

    run_root = runs_root / run_id
    if run_root.exists():
        raise FileExistsError(
            f"Run directory already exists: {run_root}. "
            "Use --resume to continue an existing run."
        )

    checkpoints = ensure_dir(run_root / "checkpoints")
    predictions = ensure_dir(run_root / "predictions")
    return RunPaths(
        run_id=run_id,
        root=run_root,
        checkpoints=checkpoints,
        predictions=predictions,
        log_file=run_root / "train.log",
        metrics_file=run_root / "metrics.jsonl",
        config_file=run_root / "config.yaml",
        metadata_file=run_root / "run.json",
        events_file=run_root / "events.jsonl",
    )


def run_paths_from_checkpoint(checkpoint_path: str | Path) -> RunPaths:
    """Recover the owning run directory from any checkpoint below ``checkpoints``."""

    checkpoint = Path(checkpoint_path).resolve()
    checkpoints = next(
        (parent for parent in checkpoint.parents if parent.name == "checkpoints"),
        None,
    )
    if checkpoints is None:
        raise ValueError(
            "Resume checkpoints must be inside a run's checkpoints directory"
        )
    run_root = checkpoints.parent
    return RunPaths(
        run_id=run_root.name,
        root=run_root,
        checkpoints=checkpoints,
        predictions=ensure_dir(run_root / "predictions"),
        log_file=run_root / "train.log",
        metrics_file=run_root / "metrics.jsonl",
        config_file=run_root / "config.yaml",
        metadata_file=run_root / "run.json",
        events_file=run_root / "events.jsonl",
    )


def build_logger(
    name: str,
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Build a console logger and optionally mirror output to a file."""

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file).resolve()
        ensure_dir(log_path.parent)
        existing_files = {
            Path(handler.baseFilename).resolve()
            for handler in logger.handlers
            if isinstance(handler, logging.FileHandler)
        }
        if log_path not in existing_files:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append one UTF-8 JSON record to a line-delimited log file."""

    def json_safe(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        return value

    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                json_safe(record),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def save_checkpoint(
    state: dict[str, Any],
    path: str | Path,
) -> Path:
    """Save a checkpoint atomically within the target directory."""

    output_path = Path(path)
    ensure_dir(output_path.parent)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(output_path)
    return output_path
