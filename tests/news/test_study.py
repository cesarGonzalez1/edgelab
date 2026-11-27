import numpy as np
import pandas as pd
from edgelab.news import Instrument, bootstrap_ci, prepare_ticks, run_grid, split_by_year


def _event(prices):
    t0 = pd.Timestamp("2026-01-28 19:00", tz="UTC")
    ts = [t0 + pd.Timedelta(seconds=i - 60) for i in range(len(prices))]
    df = pd.DataFrame({"ts": ts, "price": prices, "bid_px_00": np.nan, "ask_px_00": np.nan})
    return t0, prepare_ticks(df)


def test_prepare_fills_quotes_and_sorts():
    t0 = pd.Timestamp("2026-01-28 19:00", tz="UTC")
    df = pd.DataFrame({"ts": [t0 + pd.Timedelta(seconds=1), t0], "price": [2.0, 1.0],
                       "bid_px_00": [np.nan, np.nan], "ask_px_00": [np.nan, np.nan]})
    a = prepare_ticks(df)
    assert list(a["price"]) == [1.0, 2.0] and list(a["bid"]) == [1.0, 2.0]


def test_run_grid_rows_and_dollar_conversion():
    t0, arr = _event([100, 100, 110, 130, 131])
    inst = {"NQ": Instrument("NQ", 20.0)}
    # 3 contracts -> $60/pt; distance $600 = 10 pts, tp $1200 = 20 pts, sl $300 = 5 pts
    g = run_grid({("NQ", t0): arr}, inst, [600], [1200], [300], contracts=3,
                 commission_per_contract=5.0, slippage_usd=(0.0, 100.0))
    assert len(g) == 2
    assert g.exit_reason.iloc[0] == "tp"
    assert g.pnl.iloc[0] == 1200 - 15 and g.pnl.iloc[1] == 1200 - 15 - 100


def test_split_and_bootstrap():
    df = pd.DataFrame({"event_t": pd.to_datetime(["2024-05-01", "2025-05-01"], utc=True)})
    s = split_by_year(df, 2024)
    assert list(s.split) == ["train", "test"]
    x = [1, 2, 3, 4, 5]
    assert bootstrap_ci(x) == bootstrap_ci(x)
    lo, hi = bootstrap_ci(x)
    assert lo < 3 < hi
