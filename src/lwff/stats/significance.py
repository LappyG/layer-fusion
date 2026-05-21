"""Paired bootstrap significance testing + Holm-Bonferroni multiple-comparison correction.

Used by `experiments/aggregate.py` to compare every baseline against the
Residual Highway model. The legacy notebook ran paired t-tests on its
fabricated per-seed accuracies — even if those numbers had been real, paired
t-tests on 5 seeds are underpowered, and the multiple-comparison problem
(8 architectures vs ours = 7 pairwise tests) was not addressed.

Bootstrap operates on per-example predictions (saved by `train/loop.py` as
`dev_predictions` + `dev_labels`), not on summary statistics. This gives a
non-parametric p-value that does not assume normality and captures variance
both from seed and from example sampling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    metric_diff: float
    p_value: float
    ci_lower: float
    ci_upper: float


def paired_bootstrap(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    labels: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 0,
    metric: str = "accuracy",
    alpha: float = 0.05,
) -> BootstrapResult:
    """Two-sided paired bootstrap of (metric(a) − metric(b)) on shared examples.

    preds_a, preds_b, labels: same-length 1D arrays.
    Returns the observed difference, the two-sided p-value (probability that
    the difference is ≥ 0 in the resample distribution under H_0 of no effect),
    and the (1 − alpha) bootstrap CI for the difference.
    """
    preds_a = np.asarray(preds_a)
    preds_b = np.asarray(preds_b)
    labels = np.asarray(labels)
    if preds_a.shape != preds_b.shape or preds_a.shape != labels.shape:
        raise ValueError("preds_a, preds_b, labels must all be 1D arrays of equal length")

    n = labels.shape[0]
    rng = np.random.default_rng(seed)

    def _metric(p: np.ndarray, y: np.ndarray) -> float:
        if metric == "accuracy":
            return float((p == y).mean())
        if metric == "f1_macro":
            from sklearn.metrics import f1_score
            return float(f1_score(y, p, average="macro", zero_division=0))
        if metric == "f1_binary":
            from sklearn.metrics import f1_score
            return float(f1_score(y, p, average="binary", zero_division=0))
        raise ValueError(f"Unknown metric {metric!r}")

    observed = _metric(preds_a, labels) - _metric(preds_b, labels)

    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = _metric(preds_a[idx], labels[idx]) - _metric(preds_b[idx], labels[idx])

    # Two-sided p-value: probability that the resampled difference is at least
    # as extreme as zero under the null. Equivalent to 2 · min(P(diff ≤ 0), P(diff ≥ 0)).
    p_value = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    lo = float(np.percentile(diffs, 100 * (alpha / 2)))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return BootstrapResult(metric_diff=observed, p_value=p_value, ci_lower=lo, ci_upper=hi)


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni step-down: return list of `reject H_0` flags aligned with input.

    Controls family-wise error rate at `alpha` across the supplied tests.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        if p_values[idx] <= threshold:
            reject[idx] = True
        else:
            break
    return reject
