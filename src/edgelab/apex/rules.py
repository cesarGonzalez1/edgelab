"""Apex-style evaluation rules as data, so every assumption is visible and changeable."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ApexRules:
    """Rules of a trailing-drawdown evaluation. Defaults = the 50k account as described by the user.

    Checked on 2026-12-22 against Apex's order page (50K Intraday Trail, Tradovate, Standard): profit target $3,000,
    max drawdown $2,000 (intraday trail), min 1 day, max 6 mini / 60 micro, eval active 30 days, no resets.
    NOT verified: ``lock_buffer`` (where the floor stops trailing), news-trading rules, consistency rule,
    commissions, and what happens after passing (PA).

    * ``trailing_drawdown``: the liquidation floor trails the highest equity reached
      (including open-trade profit) by this many dollars.
    * ``lock_buffer``: the floor stops trailing once it reaches ``start_balance + lock_buffer``.
    * ``max_days``: trading days allowed to reach the target. The eval lasts 30 CALENDAR days (Apex page), about 22 weekdays.
    """

    start_balance: float = 50_000.0
    profit_target: float = 3_000.0
    trailing_drawdown: float = 2_000.0
    lock_buffer: float = 100.0
    min_days: int = 1
    max_days: int = 22

    def floor(self, peak_equity):
        """Liquidation floor given the peak equity (scalar or numpy array)."""
        import numpy as np

        return np.minimum(peak_equity - self.trailing_drawdown, self.start_balance + self.lock_buffer)

    @property
    def target_equity(self) -> float:
        return self.start_balance + self.profit_target
