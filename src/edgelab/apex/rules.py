"""Apex-style evaluation rules as data, so every assumption is visible and changeable."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ApexRules:
    """Rules of a trailing-drawdown evaluation. Defaults = the 50k account as described by the user.

    VERIFY these against Apex's current published rules before trusting any result.

    * ``trailing_drawdown``: the liquidation floor trails the highest equity reached
      (including open-trade profit) by this many dollars.
    * ``lock_buffer``: the floor stops trailing once it reaches ``start_balance + lock_buffer``.
    * ``max_days``: trading days allowed to reach the target (assumption, not an Apex fact).
    """

    start_balance: float = 50_000.0
    profit_target: float = 3_000.0
    trailing_drawdown: float = 2_000.0
    lock_buffer: float = 100.0
    min_days: int = 1
    max_days: int = 60

    def floor(self, peak_equity):
        """Liquidation floor given the peak equity (scalar or numpy array)."""
        import numpy as np

        return np.minimum(peak_equity - self.trailing_drawdown, self.start_balance + self.lock_buffer)

    @property
    def target_equity(self) -> float:
        return self.start_balance + self.profit_target
