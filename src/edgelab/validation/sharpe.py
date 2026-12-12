"""Sharpe ratio, Probabilistic Sharpe Ratio and Deflated Sharpe Ratio.

References: Bailey & Lopez de Prado (2012) "The Sharpe Ratio Efficient Frontier";
Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio".

All Sharpe values here are PER OBSERVATION (not annualised), because the formulas use the number of
observations. Annualise only for display with :func:`annualize`.
"""

from __future__ import annotations

from math import e, sqrt
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def sharpe_ratio(returns) -> float:
    """mean / sample std (ddof=1) per observation. Returns nan if the std is zero."""
    r = np.asarray(returns, float)
    if r.size < 2:
        raise ValueError("need at least 2 observations")
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else float("nan")


def annualize(sr: float, periods_per_year: float) -> float:
    return sr * sqrt(periods_per_year)


def _moments(r: np.ndarray) -> tuple[float, float]:
    z = (r - r.mean()) / r.std(ddof=0)
    return float((z**3).mean()), float((z**4).mean())  # skewness, kurtosis (NOT excess)


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """P(true Sharpe > sr_benchmark) given the observed ``sr`` over ``n`` observations."""
    if n < 2:
        raise ValueError("n must be >= 2")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        raise ValueError("non-positive variance term: skew/kurtosis incompatible with this Sharpe")
    return _N.cdf((sr - sr_benchmark) * sqrt(n - 1) / sqrt(denom))


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """Expected maximum Sharpe among ``n_trials`` independent trials with zero true edge.

    ``var_trial_sr`` is the variance of the Sharpe ratios across the trials (same per-observation units).
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    return sqrt(var_trial_sr) * (
        (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * e))
    )


def deflated_sharpe_ratio(returns, n_trials: int, var_trial_sr: float | None = None, sr_trials=None) -> float:
    """PSR against the Sharpe you would expect to find by luck after ``n_trials`` attempts.

    Provide either ``sr_trials`` (the per-observation Sharpe of every variant tried) or ``var_trial_sr``.
    With ``n_trials == 1`` it equals the PSR against zero. Count EVERY variant you looked at.
    """
    r = np.asarray(returns, float)
    if n_trials > 1:
        if sr_trials is not None:
            var_trial_sr = float(np.var(np.asarray(sr_trials, float), ddof=1))
        if var_trial_sr is None:
            raise ValueError("give var_trial_sr or sr_trials when n_trials > 1")
    benchmark = expected_max_sharpe(n_trials, var_trial_sr or 0.0)
    skew, kurt = _moments(r)
    return probabilistic_sharpe_ratio(sharpe_ratio(r), benchmark, r.size, skew, kurt)
