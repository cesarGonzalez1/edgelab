"""Bootstrap intervals. Small samples give wide intervals on purpose: that is the honest answer."""

from __future__ import annotations

import numpy as np


def _check(x) -> np.ndarray:
    x = np.asarray(x, float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("need a 1-D sample with at least 2 observations")
    if not np.isfinite(x).all():
        raise ValueError("sample contains NaN or inf")
    return x


def bootstrap_mean_ci(x, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI of the mean with iid resampling (assumes observations are independent)."""
    x = _check(x)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n_boot, x.size)).mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def block_bootstrap_mean_ci(
    x, block: int, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Circular moving-block bootstrap CI of the mean. Use when consecutive results are correlated
    (streaks, clustered volatility): resampling whole blocks keeps the dependence inside a block."""
    x = _check(x)
    n = x.size
    if not 1 <= block <= n:
        raise ValueError("block must be between 1 and len(x)")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, (n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    sample = x[idx.reshape(n_boot, -1)[:, :n]]
    means = sample.mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_diff_ci(
    a, b, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """CI of mean(a) - mean(b) resampling PAIRS (same index for both). a and b must be aligned."""
    a, b = _check(a), _check(b)
    if a.size != b.size:
        raise ValueError("a and b must have the same length (paired samples)")
    return bootstrap_mean_ci(a - b, n_boot, alpha, seed)
