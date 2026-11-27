"""OHLCV-1m bars: loading, roll detection and quality report.

Databento continuous symbols (e.g. ``NQ.v.0``) are NOT back-adjusted. When the
front contract changes, ``instrument_id`` changes and the price jumps by the
spread between contracts. That jump is not market movement, so rolls are
detected and reported explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

COLUMNS = ["ts", "open", "high", "low", "close", "volume", "instrument_id"]


def load_ohlcv_dbn(files: Iterable[str | Path]) -> pd.DataFrame:
    """Load monthly ``.dbn.zst`` OHLCV files into one UTC-indexed-by-column frame.

    Requires the optional ``databento`` dependency (``pip install edgelab[databento]``).
    """
    import databento as db  # imported lazily: tests and analysis do not need it

    frames = []
    for f in sorted(map(str, files)):
        df = db.DBNStore.from_file(f).to_df(
            price_type="float", pretty_ts=True, map_symbols=False
        ).reset_index()
        frames.append(df.rename(columns={"ts_event": "ts"})[COLUMNS])
    if not frames:
        raise ValueError("no files given")
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def detect_rolls(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per contract change: ``ts`` of the first new bar and the price ``gap``.

    ``gap`` = first open of the new contract minus last close of the old one.
    """
    changed = df["instrument_id"].ne(df["instrument_id"].shift()) & (df.index > 0)
    idx = df.index[changed]
    return pd.DataFrame(
        {
            "ts": df.loc[idx, "ts"].to_numpy(),
            "gap": df.loc[idx, "open"].to_numpy() - df.loc[idx - 1, "close"].to_numpy(),
        }
    )


def quality_report(df: pd.DataFrame) -> dict:
    """Summarise integrity problems of an OHLCV frame (does not modify it)."""
    dup_ts = int(df["ts"].duplicated().sum())
    hi_bad = df["high"] < df[["open", "close", "low"]].max(axis=1)
    lo_bad = df["low"] > df[["open", "close", "high"]].min(axis=1)
    rolls = detect_rolls(df)
    return {
        "bars": int(len(df)),
        "start": str(df["ts"].min()),
        "end": str(df["ts"].max()),
        "duplicate_timestamps": dup_ts,
        "ohlc_inconsistent": int((hi_bad | lo_bad).sum()),
        "monotonic_time": bool(df["ts"].is_monotonic_increasing),
        "rolls": int(len(rolls)),
        "max_abs_roll_gap": float(rolls["gap"].abs().max()) if len(rolls) else 0.0,
    }
