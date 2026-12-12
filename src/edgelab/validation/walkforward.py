"""Walk-forward splits: parameters are chosen on the past and judged on the future, never the reverse."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd


def walk_forward_splits(
    n: int, train: int, test: int, step: int | None = None, expanding: bool = False, embargo: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, test_idx)`` over ``n`` time-ordered observations.

    ``embargo`` observations are dropped between train and test (use it when a trade can last several
    observations, so train results do not leak into the test window). ``step`` defaults to ``test``,
    which makes test windows non-overlapping.
    """
    if min(train, test) < 1 or embargo < 0:
        raise ValueError("train and test must be >= 1 and embargo >= 0")
    step = test if step is None else step
    start = 0
    while True:
        train_end = start + train
        test_start = train_end + embargo
        test_end = test_start + test
        if test_end > n:
            return
        tr_start = 0 if expanding else start
        yield np.arange(tr_start, train_end), np.arange(test_start, test_end)
        start += step


def date_walk_forward_splits(
    ts, train_months: int, test_months: int, step_months: int | None = None, expanding: bool = False
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Calendar version: yield positional index arrays for windows defined in months.

    ``ts`` is any datetime-like array. Windows are [start, start+train) and [start+train, start+train+test).
    """
    t = pd.DatetimeIndex(pd.to_datetime(ts))
    if not t.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted ascending")
    step_months = test_months if step_months is None else step_months
    origin = t[0].normalize()
    start = origin
    while True:
        train_end = start + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if test_end > t[-1] + pd.Timedelta(days=1):
            return
        tr_from = origin if expanding else start
        tr = np.flatnonzero((t >= tr_from) & (t < train_end))
        te = np.flatnonzero((t >= train_end) & (t < test_end))
        if tr.size and te.size:
            yield tr, te
        start = start + pd.DateOffset(months=step_months)
