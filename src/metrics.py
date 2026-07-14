"""Validation metrics for document fraud detection.

All functions assume that higher scores indicate a stronger belief that the
sample belongs to ``attack_label``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class OperatingPoint:
    """Error rates and threshold at a requested BPCER operating point."""

    apcer: float
    bpcer: float
    threshold: float


def compute_auc(
    targets: Iterable[int],
    scores: Iterable[float],
    attack_label: int = 1,
) -> float:
    """Compute ROC AUC with the attack class treated as positive."""

    target_array = np.asarray(list(targets))
    score_array = np.asarray(list(scores), dtype=np.float64)
    attack_targets = (target_array == attack_label).astype(np.int64)
    return float(roc_auc_score(attack_targets, score_array))


def compute_apcer_at_bpcer(
    targets: Iterable[int],
    scores: Iterable[float],
    target_bpcer: float = 0.01,
    attack_label: int = 1,
) -> OperatingPoint:
    """Compute the lowest APCER available while BPCER is at most the target.

    A sample is predicted as an attack when ``score >= threshold``.
    With attack as the positive class:

    - BPCER equals the false-positive rate for bona fide samples.
    - APCER equals one minus the true-positive rate for attack samples.

    The implementation uses empirical ROC operating points. The official
    challenge may specify interpolation or a different threshold convention;
    compare this implementation with the competition metric before submission.
    """

    if not 0.0 <= target_bpcer <= 1.0:
        raise ValueError("target_bpcer must be between 0 and 1")

    target_array = np.asarray(list(targets))
    score_array = np.asarray(list(scores), dtype=np.float64)
    attack_targets = (target_array == attack_label).astype(np.int64)

    if np.unique(attack_targets).size != 2:
        raise ValueError("Both bona fide and attack samples are required")

    bpcer_values, true_positive_rates, thresholds = roc_curve(
        attack_targets,
        score_array,
        pos_label=1,
    )
    valid = np.flatnonzero(bpcer_values <= target_bpcer)
    if valid.size == 0:
        raise RuntimeError("No ROC threshold satisfies the requested BPCER")

    apcer_values = 1.0 - true_positive_rates
    best_index = valid[np.argmin(apcer_values[valid])]
    threshold = float(thresholds[best_index])
    if not np.isfinite(threshold):
        finite_scores = score_array[np.isfinite(score_array)]
        if finite_scores.size == 0:
            raise ValueError("All prediction scores are non-finite")
        threshold = float(np.nextafter(finite_scores.max(), np.inf))
    return OperatingPoint(
        apcer=float(apcer_values[best_index]),
        bpcer=float(bpcer_values[best_index]),
        threshold=threshold,
    )


def compute_audet(
    targets: Iterable[int],
    scores: Iterable[float],
    attack_label: int = 1,
) -> float:
    """Compute area under the empirical linear DET curve.

    The DET curve plots BPCER (false-positive rate) on the x-axis and APCER
    (false-negative rate) on the y-axis. Lower values are better. On linear
    axes this area is mathematically equal to ``1 - ROC AUC``.

    If the official challenge evaluator integrates in normal-deviate space or
    over a partial range, replace this function with that exact definition.
    """

    target_array = np.asarray(list(targets))
    score_array = np.asarray(list(scores), dtype=np.float64)
    attack_targets = (target_array == attack_label).astype(np.int64)

    if np.unique(attack_targets).size != 2:
        raise ValueError("Both bona fide and attack samples are required")

    bpcer_values, true_positive_rates, _ = roc_curve(
        attack_targets,
        score_array,
        pos_label=1,
    )
    apcer_values = 1.0 - true_positive_rates
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(apcer_values, bpcer_values))


def compute_freuid_score(audet: float, apcer_at_1pct_bpcer: float) -> float:
    """Compute the official FREUID challenge score.

    The challenge first converts the two error metrics to goodness values and
    then subtracts their harmonic mean from one:

    ``g_audet = 1 - AuDET``
    ``g_apcer = 1 - APCER@1%BPCER``
    ``FREUID = 1 - harmonic_mean(g_audet, g_apcer)``

    Lower is better. A perfect classifier has a FREUID score of zero.
    """

    for name, value in (
        ("audet", audet),
        ("apcer_at_1pct_bpcer", apcer_at_1pct_bpcer),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")

    g_audet = 1.0 - audet
    g_apcer = 1.0 - apcer_at_1pct_bpcer
    denominator = g_audet + g_apcer
    if denominator == 0.0:
        return 1.0
    return float(
        1.0 - 2.0 * g_audet * g_apcer / denominator
    )


def compute_binary_metrics(
    targets: Iterable[int],
    scores: Iterable[float],
    attack_label: int = 1,
    target_bpcer: float = 0.01,
) -> dict[str, float]:
    """Compute all baseline validation metrics from one prediction vector."""

    target_list = list(targets)
    score_list = list(scores)
    operating_point = compute_apcer_at_bpcer(
        target_list,
        score_list,
        target_bpcer=target_bpcer,
        attack_label=attack_label,
    )
    auc = compute_auc(target_list, score_list, attack_label)
    audet = compute_audet(target_list, score_list, attack_label)
    apcer = operating_point.apcer
    return {
        "auc": auc,
        "audet": audet,
        "apcer_at_1pct_bpcer": apcer,
        "freuid": compute_freuid_score(audet, apcer),
        "bpcer": operating_point.bpcer,
        "threshold": operating_point.threshold,
    }
