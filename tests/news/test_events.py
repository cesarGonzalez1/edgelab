import pandas as pd
from edgelab.news import et_to_utc


def _cal(rows):
    return pd.DataFrame(rows, columns=["fecha", "hora_et", "nombre"])


def test_winter_fomc_is_utc_plus5():
    out = et_to_utc(_cal([("2026-01-28", "14:00", "FOMC")]))
    assert out.event_utc[0] == pd.Timestamp("2026-01-28 19:00", tz="UTC")


def test_summer_is_utc_plus4():
    out = et_to_utc(_cal([("2026-07-29", "14:00", "FOMC")]))
    assert out.event_utc[0] == pd.Timestamp("2026-07-29 18:00", tz="UTC")


def test_dst_switch_days():
    out = et_to_utc(_cal([("2026-10-28", "14:00", "A"), ("2026-11-04", "08:30", "B")]))
    assert out.event_utc[0] == pd.Timestamp("2026-10-28 18:00", tz="UTC")
    assert out.event_utc[1] == pd.Timestamp("2026-11-04 13:30", tz="UTC")


def test_weekend_flag_and_sorting_and_dedupe():
    out = et_to_utc(_cal([("2026-03-14", "08:30", "X"), ("2026-03-13", "08:30", "Y"),
                          ("2026-03-13", "08:30", "Y")]))
    assert len(out) == 2
    assert list(out.name) == ["Y", "X"]
    assert list(out.weekend) == [False, True]
