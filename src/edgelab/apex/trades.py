"""Trade models: where the simulated trade outcomes come from.

Each model's ``draw(rng, n)`` returns three arrays ``(pnl, mfe, mae)`` in dollars:
final P&L, best open profit reached during the trade, and worst open loss (positive number).
An intraday trailing drawdown counts open profit, so ``mfe`` matters: a trade that reaches +$1,500
and closes at +$200 still raises the liquidation floor by $1,500.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np


class TradeModel(Protocol):
    def draw(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def _clean(pnl, mfe, mae):
    pnl = np.asarray(pnl, float)
    mfe = np.maximum(np.maximum(np.asarray(mfe, float), pnl), 0.0)
    mae = np.maximum(np.maximum(np.asarray(mae, float), -pnl), 0.0)
    return pnl, mfe, mae


@dataclass(frozen=True)
class ParametricTrades:
    """Win/loss trades with fixed size.

    ``win_mae_frac``: winners first dip this fraction of ``avg_loss`` against you.
    ``loss_mfe_frac``: losers first run this fraction of ``avg_win`` in your favour.
    Both default to 0, which is **optimistic** (no intratrade excursions). Always check sensitivity.
    """

    win_rate: float
    avg_win: float
    avg_loss: float
    win_mae_frac: float = 0.0
    loss_mfe_frac: float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.win_rate <= 1.0:
            raise ValueError("win_rate must be in [0, 1]")
        if self.avg_win < 0 or self.avg_loss < 0:
            raise ValueError("avg_win and avg_loss are positive magnitudes")

    def draw(self, rng, n):
        win = rng.random(n) < self.win_rate
        pnl = np.where(win, self.avg_win, -self.avg_loss)
        mfe = np.where(win, self.avg_win, self.loss_mfe_frac * self.avg_win)
        mae = np.where(win, self.win_mae_frac * self.avg_loss, self.avg_loss)
        return _clean(pnl, mfe, mae)


class EmpiricalTrades:
    """Bootstrap (iid, with replacement) from observed trades.

    iid resampling ignores streaks and regime changes, and small samples give small-sample answers.
    If ``mfe``/``mae`` are not given they default to the final P&L only (optimistic).
    """

    def __init__(self, pnl, mfe: Optional[np.ndarray] = None, mae: Optional[np.ndarray] = None):
        pnl = np.asarray(pnl, float)
        if pnl.size == 0:
            raise ValueError("need at least one trade")
        self.pnl, self.mfe, self.mae = _clean(
            pnl, pnl if mfe is None else mfe, -pnl if mae is None else mae
        )

    def draw(self, rng, n):
        i = rng.integers(0, self.pnl.size, n)
        return self.pnl[i], self.mfe[i], self.mae[i]
