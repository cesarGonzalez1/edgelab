"""Scheduled-news calendars: convert exchange-local release times to UTC.

Release times are published in New York time (e.g. FOMC 14:00 ET, CPI/NFP 08:30 ET).
Converting by hand is error-prone because US daylight-saving time changes the UTC offset,
so the conversion uses the IANA time-zone database.
"""

from __future__ import annotations

import pandas as pd

NY = "America/New_York"


def et_to_utc(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a calendar with columns ``fecha, hora_et, nombre`` to ``event_utc, name``.

    Raises on ambiguous/non-existent local times. Weekend dates are kept but flagged in
    the ``weekend`` column so the caller can inspect them.
    """
    local = pd.to_datetime(df["fecha"].astype(str) + " " + df["hora_et"].astype(str))
    local = local.dt.tz_localize(NY, ambiguous="raise", nonexistent="raise")
    out = pd.DataFrame(
        {
            "event_utc": local.dt.tz_convert("UTC"),
            "name": df["nombre"].to_numpy(),
            "weekend": (local.dt.day_of_week >= 5).to_numpy(),
        }
    )
    return out.drop_duplicates(["event_utc", "name"]).sort_values("event_utc").reset_index(drop=True)


def load_calendar(path: str) -> pd.DataFrame:
    """Read an ET calendar CSV (``#`` comments allowed) and return it in UTC."""
    raw = pd.read_csv(path, comment="#").dropna(how="all")
    return et_to_utc(raw)
