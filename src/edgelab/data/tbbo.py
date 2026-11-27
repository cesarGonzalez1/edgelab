"""TBBO (trades with best bid/offer) files cut around scheduled news events."""

from __future__ import annotations

import re

import pandas as pd

# Directory names written by the download script: NQ_tbbo_20260128T1900_FOMC
_EVENT_DIR = re.compile(r"^(?P<sym>[A-Z0-9]+)_(?P<schema>tbbo|trades)_(?P<day>\d{8})T(?P<hm>\d{4})_(?P<name>\w+)$")


def parse_event_dirname(name: str) -> dict:
    """Parse ``SYM_schema_YYYYMMDDThhmm_NAME`` into symbol, schema, UTC time and name."""
    m = _EVENT_DIR.match(name)
    if not m:
        raise ValueError(f"unexpected event directory name: {name!r}")
    hm = m["hm"]
    t = pd.Timestamp(f"{m['day']} {hm[:2]}:{hm[2:]}", tz="UTC")
    return {"sym": m["sym"], "schema": m["schema"], "event_t": t, "name": m["name"]}


def validate_event_window(
    df: pd.DataFrame,
    event_t: pd.Timestamp,
    pre_min: float,
    post_min: float,
    tol_min: float = 1.0,
) -> dict:
    """Check that a tick frame really covers [event_t - pre, event_t + post].

    ``tol_min`` allows for quiet markets whose first/last tick is a bit inside the window.
    Also flags contract changes inside the window (more than one ``instrument_id``).
    """
    if df.empty:
        return {"ok": False, "reason": "empty", "ticks": 0}
    first = (event_t - df["ts"].min()).total_seconds() / 60
    last = (df["ts"].max() - event_t).total_seconds() / 60
    multi = int(df["instrument_id"].nunique()) > 1
    ok = (first >= pre_min - tol_min) and (last >= post_min - tol_min) and not multi
    return {
        "ok": bool(ok),
        "ticks": int(len(df)),
        "min_before": round(first, 2),
        "min_after": round(last, 2),
        "roll_in_window": multi,
    }
