"""Tick-level simulator of a news straddle.

Rules (fixed in advance, so results are not tuned to the data):

* Reference price ``p0`` is the first trade at or after ``event_t - arm_seconds``.
* A buy-stop at ``p0 + distance`` and a sell-stop at ``p0 - distance`` are armed together
  (OCO: the first one triggered cancels the other).
* A stop triggers on the first trade that crosses its level and fills at the best
  ask (buy) or best bid (sell) quoted with that trade.
* Exit: take-profit is a limit order and fills at its level when a trade touches it;
  stop-loss is a stop-market and fills at the best bid/ask of the first trade that crosses it
  (so a gap through the stop costs more than planned); otherwise the position is closed at the
  market at the last tick.

Limitation: TBBO gives the best bid/offer quoted *with each trade*, not the book after it.
Real stop-market slippage during a news spike cannot be measured from this data, so extra
slippage is an explicit parameter (see :func:`net_pnl`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

_NEVER = np.iinfo(np.int64).max


@dataclass(frozen=True)
class StraddleConfig:
    """Distances in price points (not dollars)."""

    distance: float
    take_profit: float
    stop_loss: float


@dataclass(frozen=True)
class StraddleResult:
    filled: bool
    side: int = 0                   # +1 long, -1 short, 0 not filled
    entry_price: float = float("nan")
    exit_price: float = float("nan")
    exit_reason: Optional[str] = None   # "tp", "stop", "time"
    pnl_points: float = 0.0
    entry_index: int = -1
    premature: bool = False         # filled before the event time


def _first(mask: np.ndarray) -> int:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else _NEVER


def simulate_straddle(
    ts: np.ndarray,
    price: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    event_t: np.datetime64,
    cfg: StraddleConfig,
    arm_seconds: float = 60.0,
    latency_ms: float = 0.0,
) -> StraddleResult:
    """Simulate one event. Arrays must be time-sorted and aligned (same length).

    ``latency_ms`` delays every market-type order: when a stop is triggered (entry or
    stop-loss) the order reaches the market ``latency_ms`` later and fills at the best
    bid/ask quoted at the first tick at or after that moment. The take-profit limit is
    placed after the delayed entry. 0 reproduces the instant-fill model.
    """
    lat = np.timedelta64(int(latency_ms * 1e6), "ns")
    arm = np.datetime64(event_t, "ns") - np.timedelta64(int(arm_seconds * 1e9), "ns")
    keep = ts >= arm
    if not keep.any():
        return StraddleResult(filled=False)
    ts, price, bid, ask = ts[keep], price[keep], bid[keep], ask[keep]
    p0 = price[0]

    i_up = _first(price >= p0 + cfg.distance)
    i_dn = _first(price <= p0 - cfg.distance)
    if min(i_up, i_dn) == _NEVER:
        return StraddleResult(filled=False)

    long = i_up < i_dn
    i = i_up if long else i_dn
    premature = bool(ts[i] < np.datetime64(event_t, "ns"))
    if latency_ms > 0:
        i = int(np.searchsorted(ts, ts[i] + lat, side="left"))
        if i >= len(ts) - 1:
            return StraddleResult(filled=False)
    rest = price[i + 1:]

    if long:
        entry = float(ask[i])
        i_tp = _first(rest >= entry + cfg.take_profit)
        i_sl = _first(rest <= entry - cfg.stop_loss)
    else:
        entry = float(bid[i])
        i_tp = _first(rest <= entry - cfg.take_profit)
        i_sl = _first(rest >= entry + cfg.stop_loss)

    # tp and stop cannot be on the same tick (one trade price cannot satisfy both).
    if i_tp == _NEVER and i_sl == _NEVER:
        exit_price = float(bid[-1] if long else ask[-1]); reason = "time"
    elif i_tp < i_sl:
        exit_price = entry + cfg.take_profit if long else entry - cfg.take_profit; reason = "tp"
    else:
        j = i + 1 + i_sl
        if latency_ms > 0:
            j = min(int(np.searchsorted(ts, ts[j] + lat, side="left")), len(ts) - 1)
        exit_price = float(bid[j] if long else ask[j]); reason = "stop"

    pnl = (exit_price - entry) if long else (entry - exit_price)
    return StraddleResult(True, 1 if long else -1, entry, exit_price, reason, float(pnl), int(i), premature)


def net_pnl(
    res: StraddleResult,
    point_value: float,
    contracts: int,
    commission_per_contract: float = 5.0,
    slippage_dollars: float = 0.0,
) -> float:
    """Dollar P&L after costs.

    ``commission_per_contract`` is round-turn. ``slippage_dollars`` is EXTRA slippage (total, for
    all contracts) paid on the entry and on every market-type exit (stop or time exit); a
    take-profit limit pays none. Not-filled events return 0.
    """
    if not res.filled:
        return 0.0
    gross = res.pnl_points * point_value * contracts
    fills = 1 + (1 if res.exit_reason in ("stop", "time") else 0)
    return gross - commission_per_contract * contracts - slippage_dollars * fills
