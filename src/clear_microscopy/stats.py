"""Interval estimates shared by the benchmarks."""

from __future__ import annotations

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Parameters
    ----------
    successes, n : number of successes and of trials
    z : normal quantile of the interval (1.96 for 95%)

    Returns
    -------
    (low, high), or NaNs when ``n`` is zero.

    References
    ----------
    Wilson, E. B. (1927). J. Am. Stat. Assoc. 22, 209–212.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return float(centre - half), float(centre + half)


def bootstrap_mean_interval(values, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval of a mean (NaNs when there are no values)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(values.size, size=(n_boot, values.size))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def cohen_kappa(a, b) -> float:
    """Cohen's kappa: agreement between two labelings of the same items beyond what chance would give.

    Parameters
    ----------
    a, b : sequences of labels of equal length

    Returns
    -------
    Kappa in [-1, 1]; 1.0 when the labelings are identical, NaN for no items.

    References
    ----------
    Cohen, J. (1960). Educ. Psychol. Meas. 20, 37–46.
    """
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    observed = float(np.mean(a == b))
    labels = np.union1d(a, b)
    expected = float(sum(np.mean(a == k) * np.mean(b == k) for k in labels))
    return 1.0 if expected == 1.0 else (observed - expected) / (1.0 - expected)
