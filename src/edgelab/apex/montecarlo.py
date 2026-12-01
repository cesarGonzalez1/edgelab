"""Monte Carlo of a trailing-drawdown evaluation.

One step = one trading day. On each day a trade is taken with probability ``p_trade_day``.
Within a trade the order of events is deliberately conservative:

1. the best open profit (``mfe``) is reached first and raises the peak equity and the floor;
2. then the worst open loss (``mae``) happens; if equity falls to or below the floor, the account is busted;
3. otherwise the trade closes at its final P&L and the target is checked on the closed balance.

The target needs ``min_days`` days. Unresolved simulations after ``max_days`` are "timeouts".
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from edgelab.apex.rules import ApexRules
from edgelab.apex.trades import ParametricTrades, TradeModel


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)


@dataclass(frozen=True)
class EvalResult:
    n: int
    passed: int
    busted: int
    timeout: int
    days_to_pass: np.ndarray  # one entry per passing simulation

    @property
    def pass_prob(self) -> float:
        return self.passed / self.n

    @property
    def bust_prob(self) -> float:
        return self.busted / self.n

    @property
    def timeout_prob(self) -> float:
        return self.timeout / self.n

    @property
    def pass_ci(self) -> tuple[float, float]:
        return wilson_ci(self.passed, self.n)

    @property
    def median_days_to_pass(self) -> float:
        return float(np.median(self.days_to_pass)) if self.days_to_pass.size else float("nan")


def simulate_eval(
    model: TradeModel,
    rules: ApexRules = ApexRules(),
    p_trade_day: float = 1.0,
    n_sims: int = 20_000,
    seed: int = 0,
) -> EvalResult:
    """Simulate ``n_sims`` independent evaluation attempts."""
    if not 0.0 <= p_trade_day <= 1.0:
        raise ValueError("p_trade_day must be in [0, 1]")
    rng = np.random.default_rng(seed)
    equity = np.full(n_sims, rules.start_balance, float)
    peak = equity.copy()
    status = np.zeros(n_sims, np.int8)  # 0 alive, 1 passed, 2 busted
    day_resolved = np.zeros(n_sims, np.int32)

    for day in range(1, rules.max_days + 1):
        alive = status == 0
        if not alive.any():
            break
        idx = np.flatnonzero(alive & (rng.random(n_sims) < p_trade_day))
        if idx.size == 0:
            continue
        pnl, mfe, mae = model.draw(rng, idx.size)
        eq = equity[idx]
        pk = np.maximum(peak[idx], eq + mfe)
        floor = rules.floor(pk)
        bust = (eq - mae) <= floor
        new_eq = eq + pnl
        passed = (~bust) & (new_eq >= rules.target_equity) & (day >= rules.min_days)

        status[idx[bust]] = 2
        status[idx[passed]] = 1
        day_resolved[idx[bust | passed]] = day
        survive = ~bust
        equity[idx[survive]] = new_eq[survive]
        peak[idx[survive]] = np.maximum(pk, new_eq)[survive]

    p = status == 1
    return EvalResult(n_sims, int(p.sum()), int((status == 2).sum()),
                      int((status == 0).sum()), day_resolved[p].astype(int))


def sweep(
    win_rates,
    reward_risk,
    risk: float,
    rules: ApexRules = ApexRules(),
    p_trade_day: float = 1.0,
    n_sims: int = 10_000,
    seed: int = 0,
    win_mae_frac: float = 0.0,
    loss_mfe_frac: float = 0.0,
) -> pd.DataFrame:
    """Grid of win rate x reward:risk at fixed dollar risk. ``avg_loss = risk``, ``avg_win = risk * rr``."""
    rows = []
    for wr, rr in itertools.product(win_rates, reward_risk):
        m = ParametricTrades(wr, risk * rr, risk, win_mae_frac, loss_mfe_frac)
        r = simulate_eval(m, rules, p_trade_day, n_sims, seed)
        lo, hi = r.pass_ci
        rows.append(dict(win_rate=wr, rr=rr, risk=risk,
                         expectancy=wr * risk * rr - (1 - wr) * risk,
                         pass_prob=r.pass_prob, pass_lo=lo, pass_hi=hi,
                         bust_prob=r.bust_prob, timeout_prob=r.timeout_prob,
                         median_days=r.median_days_to_pass))
    return pd.DataFrame(rows)
