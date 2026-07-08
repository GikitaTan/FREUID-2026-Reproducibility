"""Plot per-run training curves and cross-validation comparisons."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import compute_freuid_score
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate plots for FREUID run and CV metrics"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs"),
    )
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        help="Specific run directory. Repeat to plot multiple runs.",
    )
    parser.add_argument(
        "--cv",
        type=Path,
        action="append",
        help="Specific CV directory. Repeat to plot multiple CV summaries.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Plot every run and CV directory under output-root.",
    )
    return parser.parse_args()


def load_metric_frame(run_directory: Path) -> pd.DataFrame:
    """Load JSONL metrics and add derived legacy fields when possible."""

    metrics_path = run_directory / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No metric records in {metrics_path}")
    frame = pd.DataFrame(records)
    if (
        "validation_freuid" not in frame
        and "validation_audet" in frame
        and "validation_apcer_at_1pct_bpcer" in frame
    ):
        frame["validation_freuid"] = [
            compute_freuid_score(audet, apcer)
            for audet, apcer in zip(
                frame["validation_audet"],
                frame["validation_apcer_at_1pct_bpcer"],
            )
        ]
    return frame


def find_x_column(frame: pd.DataFrame) -> str:
    """Prefer optimizer step, falling back to epoch or row number."""

    if "step" in frame:
        return "step"
    if "epoch" in frame:
        return "epoch"
    frame["record"] = np.arange(1, len(frame) + 1)
    return "record"


def numeric_metric_columns(
    frame: pd.DataFrame,
    x_column: str,
) -> list[str]:
    """Return every finite numeric metric except the x-axis field."""

    columns: list[str] = []
    for column in frame.columns:
        if column == x_column:
            continue
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().any():
            frame[column] = converted
            columns.append(column)
    return columns


def readable_name(value: str) -> str:
    """Convert a metric key to a compact plot title."""

    return value.replace("validation_", "val ").replace("_", " ").title()


def plotted_metric_values(series: pd.Series, metric: str) -> pd.Series:
    """Return y-values adjusted only for plotting special metrics."""

    values = pd.to_numeric(series, errors="coerce").copy()
    if metric == "validation_freuid":
        positive = values[(values > 0) & np.isfinite(values)]
        floor = min(float(positive.min()) * 0.5, 1e-12) if not positive.empty else 1e-12
        values = values.mask(values <= 0, floor)
    return values


def style_metric_axis(axis: Any, metric: str) -> None:
    """Apply metric-specific axis formatting."""

    if metric == "validation_freuid":
        axis.set_yscale("log", base=10)


def plot_one_metric(
    frame: pd.DataFrame,
    x_column: str,
    metric: str,
    output_path: Path,
    title_prefix: str,
) -> None:
    """Write one metric-vs-progress PNG."""

    figure, axis = plt.subplots(figsize=(9, 5))
    y_values = plotted_metric_values(frame[metric], metric)
    axis.plot(
        frame[x_column],
        y_values,
        marker="o",
        linewidth=1.8,
        markersize=4,
    )
    finite = frame[metric].replace([np.inf, -np.inf], np.nan).dropna()
    minimize_metrics = {
        "train_loss",
        "validation_loss",
        "validation_audet",
        "validation_apcer_at_1pct_bpcer",
        "validation_freuid",
    }
    maximize_metrics = {"validation_auc"}
    if not finite.empty and metric in minimize_metrics | maximize_metrics:
        best_index = (
            finite.idxmax()
            if metric in maximize_metrics
            else finite.idxmin()
        )
        axis.scatter(
            [frame.loc[best_index, x_column]],
            [y_values.loc[best_index]],
            color="crimson",
            s=45,
            zorder=3,
            label="best",
        )
        axis.legend()
    axis.set_title(f"{title_prefix}: {readable_name(metric)}")
    axis.set_xlabel(readable_name(x_column))
    axis.set_ylabel(readable_name(metric))
    style_metric_axis(axis, metric)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_dashboard(
    frame: pd.DataFrame,
    x_column: str,
    metrics: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Write a multi-panel overview containing every numeric metric."""

    column_count = 3
    row_count = math.ceil(len(metrics) / column_count)
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(16, max(4.2, row_count * 3.6)),
        squeeze=False,
    )
    for axis, metric in zip(axes.flat, metrics):
        y_values = plotted_metric_values(frame[metric], metric)
        axis.plot(
            frame[x_column],
            y_values,
            marker="o",
            linewidth=1.4,
            markersize=3,
        )
        axis.set_title(readable_name(metric))
        axis.set_xlabel(readable_name(x_column))
        style_metric_axis(axis, metric)
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(metrics) :]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_run_metrics(run_directory: str | Path) -> Path:
    """Generate individual curves, dashboard, and a plotted-field manifest."""

    run_path = Path(run_directory)
    frame = load_metric_frame(run_path)
    x_column = find_x_column(frame)
    metrics = numeric_metric_columns(frame, x_column)
    plot_directory = ensure_dir(run_path / "plots")
    for metric in metrics:
        plot_one_metric(
            frame,
            x_column,
            metric,
            plot_directory / f"{metric}.png",
            run_path.name,
        )
    plot_dashboard(
        frame,
        x_column,
        metrics,
        plot_directory / "dashboard.png",
        run_path.name,
    )
    manifest = {
        "run": run_path.name,
        "x_column": x_column,
        "record_count": len(frame),
        "metrics": metrics,
    }
    (plot_directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return plot_directory


def resolve_run_directory(value: str | Path) -> Path:
    """Resolve local run paths, including old Windows paths in CV summaries."""

    candidate = Path(value)
    if (candidate / "metrics.jsonl").is_file():
        return candidate

    normalized = str(value).replace("\\", "/")
    marker = "outputs/runs/"
    if marker in normalized:
        run_name = normalized.split(marker, 1)[1].split("/", 1)[0]
        local_candidate = Path("outputs") / "runs" / run_name
        if (local_candidate / "metrics.jsonl").is_file():
            return local_candidate
    return candidate


def plot_cv_summary(cv_directory: str | Path) -> Path:
    """Generate cross-fold curves and best-metric bar charts."""

    cv_path = Path(cv_directory)
    summary_path = cv_path / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"CV summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    folds = summary.get("folds", [])
    if not folds:
        raise ValueError(f"No folds in {summary_path}")

    plot_directory = ensure_dir(cv_path / "plots")
    run_directories = [
        resolve_run_directory(fold["run_directory"])
        for fold in folds
    ]
    frames = [load_metric_frame(run) for run in run_directories]
    x_columns = [find_x_column(frame) for frame in frames]
    shared_metrics = sorted(
        set.intersection(
            *[
                set(numeric_metric_columns(frame, x_column))
                for frame, x_column in zip(frames, x_columns)
            ]
        )
    )

    for metric in shared_metrics:
        figure, axis = plt.subplots(figsize=(10, 6))
        for fold, frame, x_column in zip(folds, frames, x_columns):
            y_values = plotted_metric_values(frame[metric], metric)
            axis.plot(
                frame[x_column],
                y_values,
                marker="o",
                markersize=3,
                linewidth=1.4,
                label=f"fold {fold['fold']} {fold['validation_type']}",
            )
        axis.set_title(f"{summary['cv_id']}: {readable_name(metric)}")
        axis.set_xlabel("Step / Epoch")
        axis.set_ylabel(readable_name(metric))
        style_metric_axis(axis, metric)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(
            plot_directory / f"folds_{metric}.png",
            dpi=160,
        )
        plt.close(figure)

    best_metrics = [
        "validation_auc",
        "validation_audet",
        "validation_apcer_at_1pct_bpcer",
        "validation_freuid",
    ]
    labels = [fold["validation_type"] for fold in folds]
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    for axis, metric in zip(axes.flat, best_metrics):
        raw_values = pd.Series([fold[metric] for fold in folds])
        values = plotted_metric_values(raw_values, metric)
        bars = axis.bar(labels, values)
        axis.set_title(f"Best {readable_name(metric)}")
        axis.tick_params(axis="x", rotation=25)
        style_metric_axis(axis, metric)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, raw_values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    figure.suptitle(f"{summary['cv_id']}: Best Fold Metrics")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(plot_directory / "best_fold_metrics.png", dpi=160)
    plt.close(figure)
    return plot_directory


def main() -> None:
    args = parse_args()
    run_directories = args.run or []
    cv_directories = args.cv or []
    if args.all:
        run_directories = sorted(
            path.parent
            for path in (args.output_root / "runs").glob("*/metrics.jsonl")
        )
        cv_directories = sorted(
            path.parent
            for path in (args.output_root / "cv").glob("*/summary.json")
        )
    if not run_directories and not cv_directories:
        raise ValueError("Provide --run, --cv, or --all")

    for run_directory in run_directories:
        print(f"Wrote run plots: {plot_run_metrics(run_directory)}")
    for cv_directory in cv_directories:
        print(f"Wrote CV plots: {plot_cv_summary(cv_directory)}")


if __name__ == "__main__":
    main()
