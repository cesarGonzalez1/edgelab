"""Event studies around scheduled news and a tick-level straddle simulator."""

from edgelab.news.events import et_to_utc, load_calendar
from edgelab.news.straddle import StraddleConfig, StraddleResult, net_pnl, simulate_straddle
from edgelab.news.study import Instrument, bootstrap_ci, prepare_ticks, run_grid, split_by_year

__all__ = [
    "et_to_utc", "load_calendar", "StraddleConfig", "StraddleResult", "net_pnl",
    "simulate_straddle", "Instrument", "bootstrap_ci", "prepare_ticks", "run_grid", "split_by_year",
]
