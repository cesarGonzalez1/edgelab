import pandas as pd

from edgelab.data.bars import detect_rolls, quality_report


def make_bars(n=6):
    ts = pd.date_range("2026-01-05 00:00", periods=n, freq="min", tz="UTC")
    return pd.DataFrame(
        {
            "ts": ts,
            "open": [100.0 + i for i in range(n)],
            "high": [101.0 + i for i in range(n)],
            "low": [99.0 + i for i in range(n)],
            "close": [100.5 + i for i in range(n)],
            "volume": [10] * n,
            "instrument_id": [1] * n,
        }
    )


def test_detect_rolls_reports_gap():
    df = make_bars()
    df.loc[3:, "instrument_id"] = 2
    df.loc[3:, ["open", "high", "low", "close"]] += 50  # jump caused by the contract change
    rolls = detect_rolls(df)
    assert len(rolls) == 1
    assert rolls.loc[0, "ts"] == df.loc[3, "ts"]
    # gap = new open (103+50) - old close (102.5)
    assert abs(rolls.loc[0, "gap"] - (153.0 - 102.5)) < 1e-9


def test_no_rolls_in_clean_data():
    assert len(detect_rolls(make_bars())) == 0


def test_quality_report_clean():
    r = quality_report(make_bars())
    assert r["bars"] == 6
    assert r["duplicate_timestamps"] == 0
    assert r["ohlc_inconsistent"] == 0
    assert r["monotonic_time"] is True
    assert r["rolls"] == 0


def test_quality_report_flags_problems():
    df = make_bars()
    df.loc[2, "high"] = 50.0          # high below open/close
    df.loc[4, "ts"] = df.loc[3, "ts"]  # duplicate timestamp
    r = quality_report(df)
    assert r["ohlc_inconsistent"] == 1
    assert r["duplicate_timestamps"] == 1
