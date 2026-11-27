import pandas as pd
import pytest

from edgelab.data.tbbo import parse_event_dirname, validate_event_window

T = pd.Timestamp("2026-01-28 19:00", tz="UTC")


def ticks(start_min, end_min, instrument=1, step_s=30):
    ts = pd.date_range(T + pd.Timedelta(minutes=start_min), T + pd.Timedelta(minutes=end_min),
                       freq=f"{step_s}s")
    return pd.DataFrame({"ts": ts, "instrument_id": instrument})


def test_parse_event_dirname():
    p = parse_event_dirname("NQ_tbbo_20260128T1900_FOMC")
    assert p["sym"] == "NQ" and p["schema"] == "tbbo" and p["name"] == "FOMC"
    assert p["event_t"] == T


@pytest.mark.parametrize("bad", ["NQ_tbbo_2026_FOMC", "random", "NQ_foo_20260128T1900_FOMC"])
def test_parse_rejects_bad_names(bad):
    with pytest.raises(ValueError):
        parse_event_dirname(bad)


def test_window_ok():
    r = validate_event_window(ticks(-5, 45), T, 5, 45)
    assert r["ok"] and r["min_before"] == 5.0 and r["min_after"] == 45.0


def test_window_too_short_after():
    assert not validate_event_window(ticks(-5, 20), T, 5, 45)["ok"]


def test_window_with_roll_is_flagged():
    df = ticks(-5, 45)
    df.loc[len(df) // 2:, "instrument_id"] = 2
    r = validate_event_window(df, T, 5, 45)
    assert r["roll_in_window"] and not r["ok"]


def test_empty_window():
    assert not validate_event_window(pd.DataFrame({"ts": [], "instrument_id": []}), T, 5, 45)["ok"]
