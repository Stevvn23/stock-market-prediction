"""
Tests for score_live.py: only live forecasts are scored, outcomes match the stated horizon, and the track record
says "accumulating" until enough distinct forecast DAYS exist.
"""

import numpy as np
import pandas as pd
import pytest

import score_live as sl


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def make_features(n: int = 30, ticker: str = "AAA") -> pd.DataFrame:
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"Date": pd.bdate_range("2026-01-05", periods=n), "Ticker": ticker,
                       "target_ret": rng.normal(0, 0.01, n), "target_logvol5": rng.normal(-4.1, 0.2, n)})
    df.loc[n - 1, "target_ret"] = np.nan                  # the newest session has no outcome yet
    df.loc[n - 5:, "target_logvol5"] = np.nan             # the newest 5 have no 5-day outcome yet
    return df


def date_str(features: pd.DataFrame, i: int) -> str:
    return features["Date"].iloc[i].strftime("%Y-%m-%d")


def pred_row(features, i, target_type, model, value, is_live=True, end_offset=None, ticker="AAA") -> dict:
    offset = end_offset if end_offset is not None else (1 if target_type == "close_1d" else 5)
    return {"ticker": ticker, "forecast_date": date_str(features, i), "target_type": target_type, "model": model,
            "model_version": "v1", "target_date": date_str(features, i + offset), "is_live": is_live,
            "predicted_ret": value if target_type == "close_1d" else np.nan,
            "predicted_logvol": value if target_type == "vol_5d" else np.nan}


def scored(features, rows) -> pd.DataFrame:
    return sl.build_scores(pd.DataFrame(rows), sl.realized_outcomes(features))


# --------------------------------------------------
# 1. Which forecasts are scored
# --------------------------------------------------

def test_only_live_rows_are_loaded(tmp_path):
    f = make_features()
    rows = [pred_row(f, 5, "close_1d", "persistence", 0.0, is_live=True),
            pred_row(f, 6, "close_1d", "persistence", 0.0, is_live=False)]
    path = tmp_path / "preds.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    live = sl.load_live_predictions(path)
    assert list(live["forecast_date"]) == [date_str(f, 5)]


def test_forecast_is_scored_against_the_outcome_of_its_own_horizon():
    f = make_features()
    rows = [pred_row(f, 10, "close_1d", "lstm_ens", 0.002),
            pred_row(f, 10, "vol_5d", "har", -4.0)]
    s = scored(f, rows).set_index("target_type")

    assert s.loc["close_1d", "actual"] == pytest.approx(f.loc[10, "target_ret"])
    assert s.loc["close_1d", "error"] == pytest.approx(0.002 - f.loc[10, "target_ret"])
    assert s.loc["vol_5d", "actual"] == pytest.approx(f.loc[10, "target_logvol5"])
    assert s.loc["vol_5d", "target_date"] == date_str(f, 15)       # fifth session after the forecast date


def test_a_forecast_without_an_outcome_yet_is_not_scored():
    f = make_features(n=30)      # day 29 has no 1-day outcome; days 25 to 29 have no 5-day outcome
    ready_1d = pred_row(f, 28, "close_1d", "persistence", 0.0)
    waiting_1d = {**pred_row(f, 29, "close_1d", "persistence", 0.0, end_offset=0), "target_date": "2026-02-20"}
    ready_5d = pred_row(f, 24, "vol_5d", "har", -4.0)
    waiting_5d = {**pred_row(f, 25, "vol_5d", "har", -4.0, end_offset=4), "target_date": "2026-02-20"}

    s = scored(f, [ready_1d, waiting_1d, ready_5d, waiting_5d])
    assert sorted(zip(s["target_type"], s["forecast_date"])) == sorted([("close_1d", date_str(f, 28)),
                                                                         ("vol_5d", date_str(f, 24))])


def test_a_forecast_whose_target_date_disagrees_with_the_calendar_is_rejected():
    f = make_features()
    good = pred_row(f, 10, "close_1d", "persistence", 0.0)
    wrong = pred_row(f, 11, "close_1d", "persistence", 0.0, end_offset=2)    # claims 2 sessions ahead for a 1-day target
    s = scored(f, [good, wrong])
    assert list(s["forecast_date"]) == [date_str(f, 10)]


# --------------------------------------------------
# 2. The summary
# --------------------------------------------------

def make_scores(tickers, n_days, target_type="close_1d", seed=5) -> pd.DataFrame:
    """Scores for persistence (predicts 0) and lstm_ens (predicts a small number), same days for every ticker."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-05", periods=n_days).strftime("%Y-%m-%d")
    reference = "persistence" if target_type == "close_1d" else "har"
    rows = []
    for t in tickers:
        actual = rng.normal(0, 0.01, n_days)
        for model, pred in ((reference, np.zeros(n_days)), ("lstm_ens", np.full(n_days, 0.001))):
            for d, a, p in zip(dates, actual, pred):
                rows.append({"ticker": t, "forecast_date": d, "target_type": target_type, "model": model,
                             "model_version": "v1", "target_date": d, "predicted": p, "actual": a, "error": p - a})
    return pd.DataFrame(rows)[sl.SCORE_COLUMNS]


def test_summary_counts_days_not_rows_and_pools_tickers():
    s = sl.summarize(make_scores(["AAA", "BBB"], n_days=10))
    pooled = s[(s["ticker"] == "ALL") & (s["model"] == "lstm_ens")].iloc[0]
    assert pooled["n"] == 20                    # 2 tickers x 10 days
    assert pooled["n_days"] == 10               # but only 10 distinct days: tickers on one day move together
    assert pooled["n_effective"] == 10


def test_status_stays_accumulating_until_enough_days():
    few = sl.summarize(make_scores(["AAA"], n_days=sl.MIN_DAYS_FOR_READING["close_1d"] - 1))
    assert (few["status"] == "accumulating").all()

    enough = sl.summarize(make_scores(["AAA"], n_days=sl.MIN_DAYS_FOR_READING["close_1d"]))
    assert (enough["status"] == "readable").all()

    # Volatility needs more days: 5-day windows overlap, so 60 days is still not enough.
    vol = sl.summarize(make_scores(["AAA"], n_days=60, target_type="vol_5d"))
    assert (vol["status"] == "accumulating").all()
    assert vol["n_effective"].iloc[0] == 12     # 60 days / 5


def test_rmse_vs_reference_is_the_ratio_of_the_two_rmse_on_the_same_forecasts():
    scores = make_scores(["AAA"], n_days=40)
    s = sl.summarize(scores)
    lstm = s[(s["ticker"] == "AAA") & (s["model"] == "lstm_ens")].iloc[0]

    err_lstm = scores[scores["model"] == "lstm_ens"]["error"].to_numpy()
    err_ref = scores[scores["model"] == "persistence"]["error"].to_numpy()
    expected = np.sqrt(np.mean(err_lstm ** 2)) / np.sqrt(np.mean(err_ref ** 2))

    assert lstm["rmse_vs_reference"] == pytest.approx(expected)
    assert lstm["reference_model"] == "persistence"
    ref = s[(s["ticker"] == "AAA") & (s["model"] == "persistence")].iloc[0]
    assert np.isnan(ref["rmse_vs_reference"])               # the reference is not compared with itself


def test_direction_accuracy_skips_zero_forecasts():
    s = sl.summarize(make_scores(["AAA"], n_days=40))
    persistence = s[(s["ticker"] == "AAA") & (s["model"] == "persistence")].iloc[0]
    assert np.isnan(persistence["direction_acc"])           # "no change" has no direction


def test_empty_scores_give_an_empty_summary():
    assert sl.summarize(pd.DataFrame(columns=sl.SCORE_COLUMNS)).empty
