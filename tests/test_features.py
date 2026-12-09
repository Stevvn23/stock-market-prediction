"""
Leakage and definition tests for build_features.py and the feature selection in build_sequences.py.

The main promise of the project is "no peeking at the future". These tests check it directly:
change the prices AFTER a cut-off day and confirm that no feature on or before that day moves.
"""

import numpy as np
import pandas as pd
import pytest

import build_features as bf
import build_sequences as bs


def make_prices(ticker: str, n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily OHLCV for one ticker (a random walk with consistent High / Low)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum.reduce([close * (1 + rng.uniform(0.001, 0.01, n)), open_, close])
    low = np.minimum.reduce([close * (1 - rng.uniform(0.001, 0.01, n)), open_, close])
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"Date": dates, "Ticker": ticker, "Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume})


# --------------------------------------------------
# 1. Features never use the future
# --------------------------------------------------

def test_features_do_not_depend_on_future_prices():
    prices = make_prices("AAA")
    cut = 250
    base = bf.build_ticker_features(prices)

    altered = prices.copy()
    future = altered.index > cut
    rng = np.random.default_rng(1)
    for col in ["Open", "High", "Low", "Close"]:
        altered.loc[future, col] = altered.loc[future, col].to_numpy() * rng.uniform(0.5, 2.0, int(future.sum()))
    altered.loc[future, "Volume"] = altered.loc[future, "Volume"].to_numpy() * 7
    new = bf.build_ticker_features(altered)

    # Every feature on or before the cut-off day is identical.
    pd.testing.assert_frame_equal(base.loc[:cut, bf.FEATURE_COLUMNS], new.loc[:cut, bf.FEATURE_COLUMNS])

    # Sanity check that the test can see a change: the TARGET of the cut-off day does depend on the future.
    assert not np.isclose(base.loc[cut, "target_ret"], new.loc[cut, "target_ret"])


def test_feature_columns_never_include_a_target():
    assert not any(c.startswith("target_") for c in bf.FEATURE_COLUMNS)

    columns = ["Date", "Ticker", "Close", *bf.FEATURE_COLUMNS,
               "target_date", "target_close", "target_ret", "target_logvol5", "split"]
    assert bs.select_feature_columns(columns) == bf.FEATURE_COLUMNS

    # A target column added later (for example a 21-day target) is excluded without touching any code.
    assert bs.select_feature_columns(columns + ["target_ret21"]) == bf.FEATURE_COLUMNS


# --------------------------------------------------
# 2. Targets are defined from the NEXT sessions
# --------------------------------------------------

def test_target_definitions():
    prices = make_prices("AAA", n=120)
    g = bf.build_ticker_features(prices)
    close = prices["Close"].to_numpy()
    t = 70

    assert g.loc[t, "target_ret"] == pytest.approx(np.log(close[t + 1] / close[t]))

    next_five = [np.log(close[t + k] / close[t + k - 1]) for k in range(1, 6)]
    expected = 0.5 * np.log(np.mean(np.square(next_five)) + 1e-12)
    assert g.loc[t, "target_logvol5"] == pytest.approx(expected)

    # The newest session has no outcome yet; the volatility target needs 5 future returns.
    assert pd.isna(g["target_ret"].iloc[-1]) and g["target_ret"].isna().sum() == 1
    assert g["target_logvol5"].iloc[-5:].isna().all() and g["target_logvol5"].isna().sum() == 5


# --------------------------------------------------
# 3. The chronological split
# --------------------------------------------------

def build_table(tickers=("AAA", "BBB", "CCC")) -> pd.DataFrame:
    frames = [bf.build_ticker_features(make_prices(t, 500, seed=i)) for i, t in enumerate(tickers)]
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=bf.FEATURE_COLUMNS).reset_index(drop=True)
    return bf.assign_split(df)


def test_split_is_chronological_and_shared_by_all_tickers():
    df = build_table()
    bounds = df[df["split"] != "inference"].groupby("split")["Date"].agg(["min", "max"])
    assert bounds.loc["train", "max"] < bounds.loc["val", "min"]
    assert bounds.loc["val", "max"] < bounds.loc["test", "min"]

    # The same cut-off dates for every ticker.
    last_date = df[df["split"] != "inference"].groupby(["Ticker", "split"])["Date"].max().unstack()
    assert all(last_date[col].nunique() == 1 for col in last_date.columns)

    # Exactly one inference row per ticker (the newest session, which has no outcome yet).
    inference = df[df["split"] == "inference"]
    assert (inference.groupby("Ticker").size() == 1).all()
    assert inference["target_ret"].isna().all()

    # Roughly 70 / 15 / 15 of the labelled dates.
    share = df[df["split"] != "inference"]["split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.02)
    assert share["val"] == pytest.approx(0.15, abs=0.02)


def test_validate_output_accepts_clean_data_and_rejects_an_overlapping_split():
    df = build_table()
    bf.validate_output(df)  # must not raise

    broken = df.copy()
    last_val_row = broken[broken["split"] == "val"].index[-1]
    broken.loc[last_val_row, "split"] = "train"   # a train row that is later than a validation row
    with pytest.raises(AssertionError, match="Train overlaps"):
        bf.validate_output(broken)
