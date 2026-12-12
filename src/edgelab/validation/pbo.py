"""Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation.

Bailey, Borwein, Lopez de Prado & Zhu (2015). Question answered: if I pick the best variant in-sample,
how often does it land below the median out-of-sample?
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def probability_of_backtest_overfitting(returns, n_blocks: int = 8, metric: str = "mean") -> dict:
    """``returns``: T x N array, one column per variant tried (same dates, aligned).

    Splits time into ``n_blocks`` contiguous blocks; for each choice of half the blocks as in-sample,
    selects the best variant in-sample and records its relative rank out-of-sample.
    Returns ``pbo`` (share of combinations where that rank is at or below the median), the logits and
    the number of combinations. High PBO means the selection process is mostly choosing luck.
    """
    m = np.asarray(returns, float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("returns must be T x N with N >= 2 variants")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even number >= 2")
    t, n = m.shape
    size = t // n_blocks
    if size < 2:
        raise ValueError("not enough observations for that many blocks")
    blocks = [m[i * size:(i + 1) * size] for i in range(n_blocks)]

    def perf(rows: np.ndarray) -> np.ndarray:
        mu = rows.mean(axis=0)
        if metric == "mean":
            return mu
        if metric == "sharpe":
            sd = rows.std(axis=0, ddof=1)
            return np.where(sd > 0, mu / np.where(sd > 0, sd, 1), -np.inf)
        raise ValueError("metric must be 'mean' or 'sharpe'")

    logits = []
    for is_ids in combinations(range(n_blocks), n_blocks // 2):
        oos_ids = [i for i in range(n_blocks) if i not in is_ids]
        best = int(np.argmax(perf(np.vstack([blocks[i] for i in is_ids]))))
        oos = perf(np.vstack([blocks[i] for i in oos_ids]))
        rank = (oos < oos[best]).sum() + 1 + 0.5 * ((oos == oos[best]).sum() - 1)  # 1..N, ties averaged
        w = rank / (n + 1)
        logits.append(float(np.log(w / (1 - w))))
    logits = np.asarray(logits)
    return {"pbo": float((logits <= 0).mean()), "logits": logits, "n_combinations": int(logits.size), "n_variants": n}
