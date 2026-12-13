"""Run a straddle parameter grid over many events and report it train/test by date."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from edgelab.news.straddle import StraddleConfig, net_pnl, simulate_straddle


@dataclass(frozen=True)
class Instrument:
    symbol: str
    point_value: float  # dollars per index/price point per contract


def prepare_ticks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Sort a tick frame and fill missing quotes with the trade price."""
    d = df.sort_values("ts", kind="stable")
    price = d["price"].to_numpy(float)
    return {
        "ts": d["ts"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]"),
        "price": price,
        "bid": d["bid_px_00"].fillna(d["price"]).to_numpy(float),
        "ask": d["ask_px_00"].fillna(d["price"]).to_numpy(float),
    }


def run_grid(
    events: Mapping[tuple[str, pd.Timestamp], dict[str, np.ndarray]],
    instruments: Mapping[str, Instrument],
    distances_usd: Iterable[float],
    take_profits_usd: Iterable[float],
    stop_losses_usd: Iterable[float],
    contracts: int = 3,
    commission_per_contract: float = 5.0,
    slippage_usd: Iterable[float] = (0.0,),
    latency_ms: float = 0.0,
) -> pd.DataFrame:
    """Simulate every (event, config, slippage). Grid values are in dollars for ``contracts``.

    Dollar levels are converted to price points per instrument, so NQ and ES use the same
    dollar risk and reward. One row per event x config x slippage.
    """
    rows = []
    slips = tuple(slippage_usd)
    for (sym, et), arr in events.items():
        inst = instruments[sym]
        usd_per_point = inst.point_value * contracts
        for d, tp, sl in itertools.product(distances_usd, take_profits_usd, stop_losses_usd):
            cfg = StraddleConfig(d / usd_per_point, tp / usd_per_point, sl / usd_per_point)
            res = simulate_straddle(arr["ts"], arr["price"], arr["bid"], arr["ask"],
                                    np.datetime64(et.tz_convert("UTC").tz_localize(None), "ns"), cfg,
                                    latency_ms=latency_ms)
            for s in slips:
                rows.append(
                    dict(sym=sym, event_t=et, distance=d, take_profit=tp, stop_loss=sl, slippage=s,
                         filled=int(res.filled), side=res.side, exit_reason=res.exit_reason,
                         premature=int(res.premature),
                         pnl=net_pnl(res, inst.point_value, contracts, commission_per_contract, s))
                )
    return pd.DataFrame(rows)


def split_by_year(df: pd.DataFrame, last_train_year: int) -> pd.DataFrame:
    """Add a ``split`` column: events up to ``last_train_year`` are train, later ones test."""
    out = df.copy()
    out["split"] = np.where(out["event_t"].dt.year <= last_train_year, "train", "test")
    return out


def bootstrap_ci(x, n: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean. With few events the interval is wide on purpose."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
