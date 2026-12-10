"""
Tests for fetch_data_v2.py. Yahoo is replaced by a fake downloader, so these run offline.

The NYSE calendar is the real one (pandas_market_calendars), so holidays are in the synthetic data like in the real data.
The last test feeds the downloaded file straight into build_features_v2, because those two scripts must agree.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import build_features_v2 as bf2
import fetch_data_v2 as fd

NOW = pd.Timestamp("2026-12-10T23:30:00Z")          # Thursday, after the NYSE close
LATEST = pd.Timestamp("2026-12-10").date()
N_SESSIONS = 800


def sessions(n=N_SESSIONS, end=LATEST):
    start = pd.Timestamp(end) - pd.Timedelta(days=int(n * 1.6))
    return fd.nyse_sessions(start, end)[-n:]


def make_frame(days, seed=0, vol=0.012):
    """What download_batch returns for one ticker: a Date column and the five price columns."""
    rng = np.random.default_rng(seed)
    n = len(days)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum.reduce([close * (1 + rng.uniform(0.001, 0.01, n)), open_, close])
    low = np.minimum.reduce([close * (1 - rng.uniform(0.001, 0.01, n)), open_, close])
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"Date": days, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume})


def write_universe(tmp_path, stocks=("AAA", "BBB"), references=("SPY",)):
    path = tmp_path / "universe.json"
    path.write_text(json.dumps({
        "stocks": [{"ticker": t, "name": t, "sector": "Test"} for t in stocks],
        "references": [{"ticker": t, "name": t, "type": "index_etf"} for t in references],
    }), encoding="utf-8")
    return path


def make_args(tmp_path, universe, **overrides):
    values = dict(universe=universe, output=tmp_path / "out" / "prices.csv", report=tmp_path / "out" / "report.csv",
                  period="10y", batch_size=10, pause=0, min_rows=500, limit=0)
    values.update(overrides)
    return argparse.Namespace(**values)


class FakeDownloader:
    def __init__(self, frames):
        self.frames = frames
        self.batches = []

    def __call__(self, tickers, period):
        self.batches.append(list(tickers))
        return {t: self.frames[t].copy() for t in tickers if t in self.frames}


def good_frames(tickers=("AAA", "BBB", "SPY")):
    days = sessions()
    return {t: make_frame(days, seed=i, vol=0.01 + 0.01 * i) for i, t in enumerate(tickers)}


def run(tmp_path, frames, **overrides):
    args = make_args(tmp_path, write_universe(tmp_path), **overrides)
    code = fd.run(args, downloader=FakeDownloader(frames), now=NOW)
    report = pd.read_csv(args.report).set_index("ticker")
    return code, args, report


# --------------------------------------------------
# 1. The good path
# --------------------------------------------------

def test_good_download_is_saved_sorted_and_complete(tmp_path):
    code, args, report = run(tmp_path, good_frames())
    assert code == 0
    saved = pd.read_csv(args.output, parse_dates=["Date"])
    assert list(saved.columns) == fd.OUTPUT_COLUMNS
    assert set(saved["Ticker"]) == {"AAA", "BBB", "SPY"}
    assert saved.equals(saved.sort_values(["Ticker", "Date"]).reset_index(drop=True))
    assert not saved.duplicated(["Ticker", "Date"]).any()
    assert (report["status"] == "ok").all()
    assert (saved.groupby("Ticker")["Date"].max() == pd.Timestamp(LATEST)).all()


def test_tickers_are_downloaded_in_batches(tmp_path):
    frames = good_frames()
    downloader = FakeDownloader(frames)
    args = make_args(tmp_path, write_universe(tmp_path), batch_size=2)
    assert fd.run(args, downloader=downloader, now=NOW) == 0
    assert downloader.batches == [["AAA", "BBB"], ["SPY"]]


def test_a_partial_bar_is_dropped(tmp_path):
    frames = good_frames()
    today = pd.Timestamp("2026-12-11").date()      # a Friday whose session has not closed yet
    extra = frames["AAA"].iloc[[-1]].copy()
    extra["Date"] = today
    frames["AAA"] = pd.concat([frames["AAA"], extra], ignore_index=True)
    code, args, report = run(tmp_path, frames)
    assert code == 0
    saved = pd.read_csv(args.output, parse_dates=["Date"])
    assert saved["Date"].max() == pd.Timestamp(LATEST)
    assert report.loc["AAA", "dropped_closed_day_rows"] == 0, "a partial bar is not a closed-day row"


# --------------------------------------------------
# 2. Things that must stop the save
# --------------------------------------------------

def assert_nothing_saved(args):
    assert not args.output.exists(), "a file was written although a check failed"
    assert not args.output.with_suffix(".csv.tmp").exists()


def test_a_missing_session_is_refused(tmp_path):
    frames = good_frames()
    frames["BBB"] = frames["BBB"].drop(index=400).reset_index(drop=True)
    code, args, report = run(tmp_path, frames)
    assert code == 1
    assert report.loc["BBB", "holes"] == 1 and report.loc["BBB", "status"] == "fail"
    assert report.loc["AAA", "status"] == "ok"
    assert_nothing_saved(args)


def test_a_stale_ticker_means_not_ready_with_exit_code_3(tmp_path):
    frames = good_frames()
    frames["AAA"] = frames["AAA"].iloc[:-1].reset_index(drop=True)      # Yahoo has not posted the latest session
    code, args, report = run(tmp_path, frames)
    assert code == 3
    assert report.loc["AAA", "status"] == "stale"
    assert_nothing_saved(args)


def test_stale_plus_a_real_problem_is_exit_code_1(tmp_path):
    frames = good_frames()
    frames["AAA"] = frames["AAA"].iloc[:-1].reset_index(drop=True)
    frames["BBB"] = frames["BBB"].drop(index=300).reset_index(drop=True)
    code, args, _ = run(tmp_path, frames)
    assert code == 1
    assert_nothing_saved(args)


def test_a_ticker_with_no_data_is_refused(tmp_path):
    frames = good_frames()
    del frames["SPY"]
    code, args, report = run(tmp_path, frames)
    assert code == 1 and report.loc["SPY", "problems"] == "no data returned"
    assert_nothing_saved(args)


@pytest.mark.parametrize("damage, message", [
    (lambda f: f.__setitem__("Close", f["Close"].where(f.index != 10, -1.0)), "non-positive"),
    (lambda f: f.__setitem__("Volume", f["Volume"].where(f.index != 10, np.nan)), "missing values"),
    (lambda f: f.__setitem__("Volume", f["Volume"].where(f.index != 10, -5.0)), "negative volume"),
    (lambda f: f.__setitem__("Date", f["Date"].where(f.index != 11, f["Date"].iloc[10])), "duplicate dates"),
])
def test_bad_values_are_refused(tmp_path, damage, message):
    frames = good_frames()
    damage(frames["AAA"])
    code, args, report = run(tmp_path, frames)
    assert code == 1
    assert message in report.loc["AAA", "problems"]
    assert_nothing_saved(args)


def test_too_little_history_is_refused(tmp_path):
    frames = good_frames()
    frames["BBB"] = frames["BBB"].iloc[-300:].reset_index(drop=True)
    code, args, report = run(tmp_path, frames)
    assert code == 1 and "only 300 rows" in report.loc["BBB", "problems"]
    assert_nothing_saved(args)


def test_a_failed_run_leaves_the_last_good_file_alone(tmp_path):
    code, args, _ = run(tmp_path, good_frames())
    assert code == 0
    before = args.output.read_bytes()

    broken = good_frames()
    broken["AAA"] = broken["AAA"].drop(index=100).reset_index(drop=True)
    fd.run(args, downloader=FakeDownloader(broken), now=NOW)
    assert args.output.read_bytes() == before


# --------------------------------------------------
# 3. Things that are fixed and counted
# --------------------------------------------------

def test_rows_on_closed_days_are_dropped_and_counted(tmp_path):
    frames = good_frames()
    saturday = pd.Timestamp("2026-12-05").date()
    extra = frames["AAA"].iloc[[-5]].copy()
    extra["Date"] = saturday
    frames["AAA"] = pd.concat([frames["AAA"], extra], ignore_index=True)
    code, args, report = run(tmp_path, frames)
    assert code == 0
    assert report.loc["AAA", "dropped_closed_day_rows"] == 1
    saved = pd.read_csv(args.output, parse_dates=["Date"])
    assert pd.Timestamp(saturday) not in set(saved["Date"])


def test_a_few_inconsistent_high_low_rows_are_clipped(tmp_path):
    frames = good_frames()
    frames["AAA"].loc[50, "High"] = frames["AAA"].loc[50, "Close"] * 0.98
    code, args, report = run(tmp_path, frames)
    assert code == 0 and report.loc["AAA", "ohlc_repaired"] == 1
    saved = pd.read_csv(args.output, parse_dates=["Date"])
    ok = saved[["Open", "Low", "Close"]].max(axis=1) <= saved["High"]
    assert ok.all()


def test_many_inconsistent_rows_are_refused(tmp_path):
    frames = good_frames()
    frames["AAA"].loc[20:60, "High"] = frames["AAA"].loc[20:60, "Close"] * 0.9
    code, args, report = run(tmp_path, frames)
    assert code == 1 and "inconsistent" in report.loc["AAA", "problems"]
    assert_nothing_saved(args)


# --------------------------------------------------
# 4. Agreement with build_features_v2
# --------------------------------------------------

def test_the_saved_file_goes_straight_into_the_feature_builder(tmp_path):
    code, args, _ = run(tmp_path, good_frames())
    assert code == 0
    raw = pd.read_csv(args.output, parse_dates=["Date"])
    df = bf2.build_dataset(raw, ["AAA", "BBB"])        # raises if holidays or row counts confuse the 21-session targets
    assert set(df["Ticker"]) == {"AAA", "BBB"}
    assert set(df["split"]) >= {"train", "val", "test", "inference"}


def test_the_real_universe_file_can_be_read():
    path = Path(__file__).resolve().parents[1] / "config" / "universe_v2.json"
    tickers = fd.load_tickers(path)
    assert tickers[-2:] == ["SPY", "QQQ"] and len(tickers) == 52
    assert tickers[:-2] == bf2.load_universe(path)
