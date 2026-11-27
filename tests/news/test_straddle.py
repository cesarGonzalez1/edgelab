import numpy as np
import pytest
from edgelab.news import StraddleConfig, net_pnl, simulate_straddle

T0 = np.datetime64("2026-01-28T19:00:00", "ns")


def ticks(prices, spread=0.0, start_offset_s=-60.0):
    n = len(prices)
    ts = T0 + (np.arange(n) * 1e9 + start_offset_s * 1e9).astype("timedelta64[ns]")
    p = np.asarray(prices, float)
    return ts, p, p - spread / 2, p + spread / 2


CFG = StraddleConfig(distance=10, take_profit=20, stop_loss=5)


def test_long_hits_take_profit_at_level():
    ts, p, b, a = ticks([100, 100, 105, 110, 120, 130, 131])
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.filled and r.side == 1 and r.exit_reason == "tp"
    assert r.entry_price == 110 and r.exit_price == 130 and r.pnl_points == 20


def test_short_symmetric():
    ts, p, b, a = ticks([100, 95, 90, 80, 70, 69])
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.side == -1 and r.exit_reason == "tp" and r.pnl_points == 20


def test_stop_gap_costs_more_than_planned():
    ts, p, b, a = ticks([100, 110, 90, 90])
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.exit_reason == "stop"
    assert r.pnl_points == -20  # entry 110, filled at 90, planned -5


def test_no_fill():
    ts, p, b, a = ticks([100, 101, 99, 100])
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert not r.filled and net_pnl(r, 1, 1) == 0.0


def test_time_exit_uses_last_tick():
    ts, p, b, a = ticks([100, 110, 112, 108])
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.exit_reason == "time" and r.exit_price == 108 and r.pnl_points == -2


def test_oco_only_one_side_trades():
    ts, p, b, a = ticks([100, 110, 90, 70])
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.side == 1  # first triggered side wins, short never opens


def test_premature_fill_flagged():
    ts, p, b, a = ticks([100, 111, 112], start_offset_s=-30.0)
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.filled and r.premature


def test_entry_uses_ask_and_exit_stop_uses_bid_for_long():
    ts, p, b, a = ticks([100, 110, 104], spread=2.0)
    r = simulate_straddle(ts, p, b, a, T0, CFG)
    assert r.entry_price == 111 and r.exit_price == 103 and r.exit_reason == "stop"


def test_net_pnl_costs():
    ts, p, b, a = ticks([100, 110, 130])
    tp = simulate_straddle(ts, p, b, a, T0, CFG)
    assert net_pnl(tp, 2.0, 3, 5.0, 0.0) == 20 * 2 * 3 - 15
    assert net_pnl(tp, 2.0, 3, 5.0, 100.0) == 20 * 2 * 3 - 15 - 100  # entry slippage only
    ts, p, b, a = ticks([100, 110, 90])
    sl = simulate_straddle(ts, p, b, a, T0, CFG)
    assert net_pnl(sl, 1.0, 1, 5.0, 10.0) == -20 - 5 - 20  # entry + stop slippage


def test_no_ticks_after_arm():
    ts, p, b, a = ticks([100, 110], start_offset_s=-3600)
    r = simulate_straddle(ts[:1], p[:1], b[:1], a[:1], T0, CFG)
    assert not r.filled
