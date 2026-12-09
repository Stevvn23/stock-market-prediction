"""
Tests for the rules that protect the live track record in predict.py.

predict.run() is exercised for real. Only the parts that need trained models are replaced: the frozen files
are fake numbers, and predict_seeds returns zeros instead of loading a .keras file.

A forecast may be written as live only if it is built on a COMPLETED session and issued BEFORE the target session opens.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

import predict
import score_live
from build_features import FEATURE_COLUMNS

CAL = mcal.get_calendar("NYSE")
TICKERS = predict.TICKERS
WINDOW = 60
ROWS_PER_TICKER_PER_DAY = 6        # 3 close_1d models + 3 vol_5d models


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def session_dates(last: str, n: int = 80) -> list:
    sched = CAL.schedule(start_date=pd.Timestamp(last) - pd.Timedelta(days=200), end_date=pd.Timestamp(last))
    return list(sched.index[-n:])


def write_features(path, last: str, hole_from_end: int | None = None) -> None:
    """A fake features.csv: consecutive NYSE sessions ending on `last`, optionally with one session missing."""
    dates = session_dates(last)
    if hole_from_end:
        del dates[-hole_from_end]
    rng = np.random.default_rng(0)
    frames = []
    for ticker in TICKERS:
        f = pd.DataFrame(rng.normal(0, 0.01, (len(dates), len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        f.insert(0, "Close", 100 + 0.1 * np.arange(len(dates)))
        f.insert(0, "Ticker", ticker)
        f.insert(0, "Date", dates)
        frames.append(f)
    pd.concat(frames).to_csv(path, index=False)


def fake_frozen() -> dict:
    n_features = len(FEATURE_COLUMNS)
    return {
        "scalers": {"feature_columns": FEATURE_COLUMNS, "window": WINDOW,
                    "scalers": {t: {"mean": [0.0] * n_features, "scale": [1.0] * n_features,
                                    "fit_end_date": "2025-06-30", "fit_rows": 900} for t in TICKERS}},
        "ret_meta": {t: {"n_seeds": 2, "y_std": 0.015, "y_mean": 0.0004, "model_version": "lstm_v1"} for t in TICKERS},
        "vol_meta": {t: {"n_seeds": 2, "y_std": 0.4, "y_mean": -4.1, "model_version": "lstm_vol_v1"} for t in TICKERS},
        "vol_base": {"tickers": {t: {"har_intercept": -1.0, "har_coef": [0.1, 0.2, 0.3], "const": -4.1}
                                 for t in TICKERS}},
    }


@pytest.fixture
def env(tmp_path, monkeypatch):
    pred_dir = tmp_path / "predictions"
    lookup_index = pd.MultiIndex.from_product(
        [TICKERS, [d.strftime("%Y-%m-%d") for d in session_dates("2026-12-31", 300)]], names=["Ticker", "date_str"])
    lookup = pd.DataFrame({"h1": -4.0, "h5": -4.1, "h20": -4.2}, index=lookup_index).sort_index()

    monkeypatch.setattr(predict, "FEATURES_FILE", tmp_path / "features.csv")
    monkeypatch.setattr(predict, "PRED_DIR", pred_dir)
    monkeypatch.setattr(predict, "PRED_FILE", pred_dir / "stock_predictions.csv")
    monkeypatch.setattr(predict, "LOG_FILE", pred_dir / "pipeline_logs.csv")
    monkeypatch.setattr(predict, "load_frozen", fake_frozen)
    monkeypatch.setattr(predict, "check_frozen_files_belong_together", lambda *a, **k: None)
    monkeypatch.setattr(predict, "predict_seeds", lambda prefix, ticker, n_seeds, X: np.zeros(n_seeds))
    monkeypatch.setattr(predict, "load_vol20_lookup", lambda: lookup)
    return SimpleNamespace(features=tmp_path / "features.csv", preds=pred_dir / "stock_predictions.csv")


def go(env, last: str, now: str, allow_backfill=False, overwrite=False, hole_from_end=None):
    write_features(env.features, last, hole_from_end)
    args = SimpleNamespace(allow_backfill=allow_backfill, overwrite=overwrite)
    return predict.run(utc(now), args)


# --------------------------------------------------
# 1. When a forecast is live
# --------------------------------------------------

def test_forecast_after_the_close_and_before_the_open_is_live(env):
    status, msg, added, fdates, rows = go(env, last="2026-10-21", now="2026-10-21T23:30:00Z")
    assert status == "ok"
    assert added == len(TICKERS) * ROWS_PER_TICKER_PER_DAY
    assert rows["is_live"].all()

    close = rows[(rows["target_type"] == "close_1d") & (rows["model"] == "lstm_ens")]
    assert set(close["forecast_date"]) == {"2026-10-21"}
    assert set(close["target_date"]) == {"2026-10-22"}                 # next session, a different date

    vol = rows[rows["target_type"] == "vol_5d"]
    assert set(vol["target_date"]) == {"2026-10-28"}                    # fifth session after the forecast date

    persistence = rows[rows["model"] == "persistence"]
    assert (persistence["predicted_close"] == persistence["close_at_forecast"]).all()


def test_nothing_is_written_when_the_target_session_has_already_opened(env):
    # Thursday 15:00 UTC: Thursday's session is open (it opened 13:30 UTC), but the data ends on Wednesday.
    status, msg, added, fdates, rows = go(env, last="2026-10-21", now="2026-10-22T15:00:00Z")
    assert status == "not_live" and added == 0 and rows.empty
    assert "already opened" in msg
    assert not env.preds.exists()


def test_nothing_is_written_for_stale_data(env):
    status, msg, added, fdates, rows = go(env, last="2026-10-20", now="2026-10-21T23:30:00Z")
    assert status == "not_live" and rows.empty
    assert "stale" in msg
    assert not env.preds.exists()


def test_nothing_is_written_for_a_partial_bar(env):
    # The last bar is Thursday's, but Thursday's session has not closed yet.
    status, msg, added, fdates, rows = go(env, last="2026-10-22", now="2026-10-22T15:00:00Z")
    assert status == "not_live" and rows.empty
    assert "partial" in msg
    assert not env.preds.exists()


def test_a_gap_inside_the_input_window_stops_the_run(env):
    with pytest.raises(RuntimeError, match="consecutive"):
        go(env, last="2026-10-21", now="2026-10-21T23:30:00Z", hole_from_end=10)


# --------------------------------------------------
# 2. Backfill rows exist but never count
# --------------------------------------------------

def test_backfill_rows_are_marked_not_live_and_never_scored(env):
    status, msg, added, fdates, rows = go(env, last="2026-10-21", now="2026-10-22T15:00:00Z", allow_backfill=True)
    assert status == "backfill" and added == len(TICKERS) * ROWS_PER_TICKER_PER_DAY
    assert not rows["is_live"].any()

    # The scorer reads the saved file and must see zero live rows.
    assert score_live.load_live_predictions(env.preds).empty


# --------------------------------------------------
# 3. History is append-only
# --------------------------------------------------

def test_running_twice_adds_nothing_and_leaves_the_file_byte_for_byte_identical(env):
    first = go(env, last="2026-10-21", now="2026-10-21T23:30:00Z")
    before = env.preds.read_bytes()

    status, msg, added, fdates, rows = go(env, last="2026-10-21", now="2026-10-22T02:30:00Z")
    assert first[0] == "ok"
    assert status == "no_new_rows" and added == 0
    # Re-saving must not rewrite old forecasts (the float round-trip bug found in the first live runs).
    assert env.preds.read_bytes() == before


def test_an_existing_forecast_is_kept_unless_overwrite_is_requested(env):
    _, _, _, _, rows = go(env, last="2026-10-21", now="2026-10-21T23:30:00Z")
    original = pd.read_csv(env.preds, float_precision="round_trip")

    changed = rows.copy()
    changed["predicted_ret"] = changed["predicted_ret"] + 0.5
    assert predict.merge_and_save(changed, overwrite=False) == 0
    kept = pd.read_csv(env.preds, float_precision="round_trip")
    pd.testing.assert_frame_equal(original, kept)

    assert predict.merge_and_save(changed, overwrite=True) == len(changed)
    replaced = pd.read_csv(env.preds, float_precision="round_trip")
    assert not replaced["predicted_ret"].equals(original["predicted_ret"])
