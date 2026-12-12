"""One-call honest summary of a list of results (e.g. R multiples per trade)."""

from __future__ import annotations

import numpy as np

from edgelab.validation.bootstrap import bootstrap_mean_ci
from edgelab.validation.sharpe import _moments, deflated_sharpe_ratio, probabilistic_sharpe_ratio, sharpe_ratio

MIN_N = 30


def edge_report(results, n_trials: int = 1, sr_trials=None, var_trial_sr: float | None = None, seed: int = 0) -> dict:
    """Summary of per-trade results. ``n_trials`` = how many variants were tried to get this one."""
    x = np.asarray(results, float)
    lo, hi = bootstrap_mean_ci(x, seed=seed)
    sr = sharpe_ratio(x)
    skew, kurt = _moments(x)
    out = {
        "n": int(x.size), "mean": float(x.mean()), "ci95": (lo, hi), "sharpe_per_trade": sr,
        "psr_vs_0": probabilistic_sharpe_ratio(sr, 0.0, x.size, skew, kurt),
        "n_trials": n_trials,
        "verdict": "inconclusive (n<30)" if x.size < MIN_N else
                   ("ci above 0" if lo > 0 else ("ci below 0" if hi < 0 else "ci crosses 0")),
    }
    if n_trials > 1:
        out["dsr"] = deflated_sharpe_ratio(x, n_trials, var_trial_sr=var_trial_sr, sr_trials=sr_trials)
    return out
