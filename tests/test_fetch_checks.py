"""
Tests for the data-quality checks in fetch_data.py: partial bars, stale data, gaps and basic validation.
Nothing here downloads anything; the checks are plain functions on a DataFrame.
"""

from datetime import date

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

import fetch_data as fd

CAL = mcal.get_calendar("NYSE")


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def sessions(start: str, end: str) -> list:
    return [d.date() for d in CAL.schedule(start_date=start, end_date=end).index]


def frame(start: str, end: str, drop: dict | None = None) -> pd.DataFrame:
    """Rows (Date, Ticker) for every configured ticker on every NYSE session; `drop` = {ticker: [dates]}."""
    drop = drop or {}
    rows = [{"Date": d, "Ticker": t} for t in fd.TICKERS for d in sessions(start, end) if d not in drop.get(t, [])]
    return pd.DataFrame(rows)


# --------------------------------------------------
# 1. Which session is the latest COMPLETED one?
# --------------------------------------------------

@pytest.mark.parametrize("now, expected", [
    ("2026-10-21T23:30:00Z", date(2026, 10, 21)),   # Wednesday evening, session closed
    ("2026-10-22T15:00:00Z", date(2026, 10, 21)),   # Thursday, session still open: it is not completed
    ("2026-10-24T12:00:00Z", date(2026, 10, 23)),   # Saturday: Friday is the latest
    ("2026-11-26T18:00:00Z", date(2026, 11, 25)),   # Thanksgiving: market closed all day
    ("2026-11-27T17:00:00Z", date(2026, 11, 25)),   # day after Thanksgiving, before the early 1 pm ET close
    ("2026-11-27T18:30:00Z", date(2026, 11, 27)),   # after the early close
])
def test_latest_completed_session(now, expected):
    assert fd.latest_completed_session(utc(now)) == expected


# --------------------------------------------------
# 2. Partial bars, stale data, gaps
# --------------------------------------------------

def test_partial_bar_from_an_open_session_is_dropped():
    df = frame("2026-10-01", "2026-10-22")            # includes Thursday 10-22
    kept = fd.drop_partial_bars(df, date(2026, 10, 21))
    assert kept["Date"].max() == date(2026, 10, 21)
    assert len(kept) == len(df) - len(fd.TICKERS)     # exactly one row per ticker removed


def test_stale_ticker_is_reported():
    df = frame("2026-10-01", "2026-10-21")
    behind = fd.TICKERS[0]
    df = df[~((df["Ticker"] == behind) & (df["Date"] == date(2026, 10, 21)))]
    assert fd.find_stale_tickers(df, date(2026, 10, 21)) == [behind]


def test_no_gaps_in_a_complete_history():
    df = frame("2026-05-01", "2026-10-21")
    assert fd.find_gaps(df, date(2026, 10, 21)) == {}


def test_missing_recent_session_is_reported_only_for_the_ticker_that_lacks_it():
    hole = date(2026, 10, 8)
    df = frame("2026-05-01", "2026-10-21", drop={fd.TICKERS[1]: [hole]})
    gaps = fd.find_gaps(df, date(2026, 10, 21))
    assert list(gaps) == [fd.TICKERS[1]]
    assert gaps[fd.TICKERS[1]] == [hole]


def test_old_hole_outside_the_checked_window_is_ignored():
    # The models only read the last 60 sessions; the check looks back GAP_CHECK_DAYS calendar days.
    df = frame("2026-05-01", "2026-10-21", drop={fd.TICKERS[0]: [date(2026, 6, 1)]})
    assert fd.find_gaps(df, date(2026, 10, 21)) == {}


# --------------------------------------------------
# 3. Basic validation of the downloaded table
# --------------------------------------------------

def good_prices(n: int = 1100) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = [d.date() for d in pd.bdate_range("2021-01-04", periods=n)]
    frames = []
    for t in fd.TICKERS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        frames.append(pd.DataFrame({"Date": dates, "Ticker": t, "Open": close, "High": close * 1.01,
                                    "Low": close * 0.99, "Close": close, "Volume": 1_000_000.0}))
    return pd.concat(frames, ignore_index=True)


def test_validate_accepts_clean_data():
    fd.validate_data(good_prices())


def test_validate_rejects_duplicates():
    df = good_prices()
    with pytest.raises(ValueError, match="Duplicate"):
        fd.validate_data(pd.concat([df, df.iloc[[0]]], ignore_index=True))


def test_validate_rejects_a_truncated_download():
    with pytest.raises(ValueError, match="truncated"):
        fd.validate_data(good_prices(n=500))


def test_validate_rejects_non_positive_prices_and_inconsistent_ohlc():
    df = good_prices()
    bad = df.copy()
    bad.loc[10, "Close"] = 0.0
    with pytest.raises(ValueError):
        fd.validate_data(bad)

    bad = df.copy()
    bad.loc[10, "High"] = bad.loc[10, "Low"] * 0.5     # High below Low
    with pytest.raises(ValueError, match="Inconsistent OHLC"):
        fd.validate_data(bad)
