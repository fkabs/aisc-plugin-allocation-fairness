"""Inequality indices for resource allocations.

Every function takes a 1-D array-like of non-negative values and returns a built-in float.
"""

import numpy as np


def _values(x, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} requires finite values")
    if (arr < 0).any():
        raise ValueError(f"{name} requires non-negative values")
    return arr


def _clamp(value: float, high: float | None = None) -> float:
    """Keep rounding error from pushing an index outside its mathematical range.

    A non-finite value (overflow in an intermediate result) is an error, not a score.
    """
    if not np.isfinite(value):
        raise ValueError(f"index computation gave a non-finite result ({value})")
    value = max(0.0, value)
    return float(value if high is None else min(high, value))


def gini(x) -> float:
    """Gini coefficient: sum_ij |x_i - x_j| / (2 n^2 mean)."""
    arr = np.sort(_values(x, "gini"))
    n = arr.size
    if n == 0 or arr.sum() == 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return _clamp(((2 * ranks - n - 1) * arr).sum() / (n * arr.sum()), high=1.0)


def jain(x) -> float:
    """Jain's fairness index: (sum x)^2 / (n sum x^2)."""
    arr = _values(x, "jain")
    if arr.size == 0:
        return 0.0
    total = arr.sum()
    if total == 0:
        return 1.0
    return _clamp(total**2 / (arr.size * (arr**2).sum()), high=1.0)


def theil(x) -> float:
    """Theil T index, averaged over the strictly positive entries."""
    arr = _values(x, "theil")
    mean = arr.mean() if arr.size else 0.0
    if mean == 0:
        return 0.0
    ratio = arr[arr > 0] / mean
    return _clamp((ratio * np.log(ratio)).mean())


def atkinson(x, epsilon: float = 0.5) -> float:
    """Atkinson index with inequality aversion epsilon."""
    arr = _values(x, "atkinson")
    mean = arr.mean() if arr.size else 0.0
    if mean == 0:
        return 0.0
    if epsilon == 1.0:
        if (arr == 0).any():
            return 1.0
        return _clamp(1.0 - np.exp(np.log(arr).mean()) / mean, high=1.0)
    if epsilon > 1.0 and (arr == 0).any():
        return 1.0
    power = 1.0 - epsilon
    return _clamp(1.0 - np.mean(arr**power) ** (1.0 / power) / mean, high=1.0)


def zero_share(x) -> float:
    """Share of entries equal to zero."""
    arr = _values(x, "zero_share")
    if arr.size == 0:
        return 0.0
    return float((arr == 0).mean())
