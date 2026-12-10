"""
Tests for build_features_v2.py (targets, market features, the purge gap) and config/universe_v2.json.

The two things that must not break:
  1. no feature may use the future;
  2. no training label may be built from validation days, and no validation label from test days.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import build_features as v1
import build_features_v2 as bf2

UNIVERSE_V2 = Path(__file__).resolve().parents[1] / "config" / "universe_v2.json"


def make_prices(ticker: str, n: int = 800, seed: int = 0, start: str = "2020-01-01", vol: float = 0.015) -> pd.DataFrame:
    """Synthetic daily OHLCV (a random walk with consistent High / Low)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, vol, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum.reduce([close * (1 + rng.uniform(0.001, 0.01, n)), open_, close])
    low = np.minimum.reduce([close * (1 - rng.uniform(0.001, 0.01, n)), open_, close])
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"Date": dates, "Ticker": ticker, "Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume})


@pytest.fixture(scope="module")
def raw():
    return pd.concat([make_prices("AAA", seed=1, vol=0.01), make_prices("BBB", seed=2, vol=0.03),
                      make_prices("SPY", seed=3, vol=0.01)], ignore_index=True)


@pytest.fixture(scope="module")
def dataset(raw):
    return bf2.build_dataset(raw, ["AAA", "BBB"])


# --------------------------------------------------
# 1. Targets are what they say they are
# --------------------------------------------------

def test_targets_match_a_hand_computed_example():
    prices = make_prices("AAA", n=300)
    out = bf2.build_ticker_features(prices)
    t = 150
    close = prices["Close"].to_numpy()
    r = np.diff(np.log(close))  # r[i] is the return into day i+1

    nxt10 = r[t:t + 10]    # returns of days t+1 .. t+10
    nxt21 = r[t:t + 21]
    assert out.loc[t, "target_logvol10"] == pytest.approx(0.5 * np.log(np.mean(nxt10 ** 2) + 1e-12))
    assert out.loc[t, "target_logvol21"] == pytest.approx(0.5 * np.log(np.mean(nxt21 ** 2) + 1e-12))
    assert out.loc[t, "target_ret21"] == pytest.approx(np.log(close[t + 21] / close[t]))
    assert out.loc[t, "target_date21"] == prices.loc[t + 21, "Date"]
    assert out.loc[t, "target_date10"] == prices.loc[t + 10, "Date"]


def test_the_last_rows_have_no_target_yet():
    out = bf2.build_ticker_features(make_prices("AAA", n=300))
    assert out["target_logvol10"].isna().sum() == 10
    assert out["target_logvol21"].isna().sum() == 21
    assert out["target_ret21"].isna().sum() == 21
    assert out["target_logvol21"].iloc[-22:-21].notna().all()


def test_v1_targets_are_not_carried_over():
    out = bf2.build_ticker_features(make_prices("AAA", n=300))
    targets = {c for c in out.columns if c.startswith("target_")}
    assert targets == set(bf2.TARGET_COLUMNS) | set(bf2.TARGET_DATE_COLUMNS)


# --------------------------------------------------
# 2. Features never use the future
# --------------------------------------------------

def test_v2_features_do_not_depend_on_future_prices():
    prices = make_prices("AAA", n=500)
    cut = 300
    base = bf2.build_ticker_features(prices)

    altered = prices.copy()
    future = altered.index > cut
    rng = np.random.default_rng(9)
    for col in ["Open", "High", "Low", "Close"]:
        altered.loc[future, col] = altered.loc[future, col].to_numpy() * rng.uniform(0.5, 2.0, int(future.sum()))
    altered.loc[future, "Volume"] = altered.loc[future, "Volume"].to_numpy() * 5
    new = bf2.build_ticker_features(altered)

    ticker_features = v1.FEATURE_COLUMNS + [bf2.LEVEL_COLUMN]
    pd.testing.assert_frame_equal(base.loc[:cut, ticker_features], new.loc[:cut, ticker_features])
    # The test can see a change: the targets of the cut-off day do depend on the future.
    assert not np.isclose(base.loc[cut, "target_logvol21"], new.loc[cut, "target_logvol21"])


def test_market_features_do_not_depend_on_future_prices():
    spy = make_prices("SPY", n=400, seed=5)
    cut = 250
    base = bf2.build_market_features(spy)

    altered = spy.copy()
    altered.loc[altered.index > cut, "Close"] *= 3.0
    new = bf2.build_market_features(altered)

    pd.testing.assert_frame_equal(base.loc[:cut], new.loc[:cut])
    assert not np.isclose(base.loc[cut + 1, "mkt_ret_5"], new.loc[cut + 1, "mkt_ret_5"])


def test_no_feature_is_a_target():
    assert not any(c.startswith("target_") for c in bf2.FEATURE_COLUMNS)
    assert len(bf2.FEATURE_COLUMNS) == len(set(bf2.FEATURE_COLUMNS))


# --------------------------------------------------
# 3. The whole table
# --------------------------------------------------

def test_reference_ticker_is_not_a_row_in_the_output(dataset):
    assert set(dataset["Ticker"]) == {"AAA", "BBB"}


def test_output_has_the_expected_columns_and_no_gaps(dataset):
    expected = ["Date", "Ticker", "Close"] + bf2.FEATURE_COLUMNS + bf2.TARGET_COLUMNS + bf2.TARGET_DATE_COLUMNS + ["split"]
    assert list(dataset.columns) == expected
    labelled = dataset[dataset["split"].isin(["train", "purge", "val", "test"])]
    assert labelled[bf2.TARGET_COLUMNS].notna().all().all()
    assert np.isfinite(dataset[bf2.FEATURE_COLUMNS].to_numpy(dtype=float)).all()


def test_missing_ticker_or_market_data_is_an_error(raw):
    with pytest.raises(ValueError, match="ZZZ"):
        bf2.build_dataset(raw, ["AAA", "ZZZ"])
    with pytest.raises(ValueError, match="SPY"):
        bf2.build_dataset(raw[raw["Ticker"] != "SPY"], ["AAA", "BBB"])


def test_volatility_level_separates_calm_and_wild_stocks(dataset):
    level = dataset.groupby("Ticker")[bf2.LEVEL_COLUMN].mean()
    assert level["BBB"] - level["AAA"] == pytest.approx(np.log(0.03 / 0.01), abs=0.15)


# --------------------------------------------------
# 4. The purge gap
# --------------------------------------------------

def test_every_split_label_is_used(dataset):
    assert set(dataset["split"]) == {"train", "purge", "val", "test", "unresolved", "inference"}


def test_no_label_reaches_into_the_next_split(dataset):
    for first, second in (("train", "val"), ("val", "test")):
        a, b = dataset[dataset["split"] == first], dataset[dataset["split"] == second]
        for col in bf2.TARGET_DATE_COLUMNS:
            assert a[col].max() < b["Date"].min(), f"{first} labels reach into {second} via {col}"


def test_purge_gap_is_21_sessions_wide(dataset):
    dates = np.sort(dataset["Date"].unique())
    index = {d: i for i, d in enumerate(dates)}
    for first, second in (("train", "val"), ("val", "test")):
        last_first = dataset.loc[dataset["split"] == first, "Date"].max()
        first_second = dataset.loc[dataset["split"] == second, "Date"].min()
        assert index[first_second] - index[last_first] - 1 == bf2.PURGE
    purged = dataset.loc[dataset["split"] == "purge", "Date"].nunique()
    assert purged == 2 * bf2.PURGE


def test_all_tickers_share_the_same_cut_dates(dataset):
    labelled = dataset[dataset["split"].isin(bf2.LABELLED_SPLITS)]
    assert (labelled.groupby("Date")["split"].nunique() == 1).all()
    bounds = labelled.groupby(["Ticker", "split"])["Date"].agg(["min", "max"])
    for split in bf2.LABELLED_SPLITS:
        assert bounds.xs(split, level="split")["min"].nunique() == 1
        assert bounds.xs(split, level="split")["max"].nunique() == 1


def test_most_recent_rows_are_inference_and_unresolved(dataset):
    per_ticker = dataset.groupby("Ticker")["split"].value_counts().unstack(fill_value=0)
    assert (per_ticker["inference"] == 1).all()
    assert (per_ticker["unresolved"] == bf2.RETURN_HORIZON - 1).all()
    last = dataset.sort_values("Date").groupby("Ticker").tail(1)
    assert (last["split"] == "inference").all()


def test_validation_catches_a_split_without_the_gap(raw):
    """Mutation check: with no purge the labels leak, and validate_output must refuse the table."""
    with pytest.raises(AssertionError, match="reach into"):
        bf2.build_dataset(raw, ["AAA", "BBB"], purge=0)


def test_validation_catches_a_missing_session(raw):
    """A deleted trading day shifts every 21-row target by one session. The calendar-day check should notice."""
    holes = raw[(raw["Ticker"] != "AAA") | (~raw["Date"].between("2021-03-01", "2021-04-30"))]
    with pytest.raises(AssertionError, match="calendar days"):
        bf2.build_dataset(holes, ["AAA", "BBB"])


def test_too_little_history_is_a_clear_error():
    short = pd.concat([make_prices("AAA", n=150), make_prices("SPY", n=150, seed=3)], ignore_index=True)
    with pytest.raises(ValueError, match="Not enough history"):
        bf2.build_dataset(short, ["AAA"])


# --------------------------------------------------
# 5. The v2 universe file
# --------------------------------------------------

def test_universe_v2_is_valid():
    data = json.loads(UNIVERSE_V2.read_text(encoding="utf-8"))
    tickers = bf2.load_universe(UNIVERSE_V2)
    assert len(tickers) == len(set(tickers)) >= 50
    assert all(t == t.upper() and t.strip() == t for t in tickers)
    assert {"AAPL", "MSFT", "NVDA"} <= set(tickers), "v1 stocks must stay so v1 and v2 can be compared"
    references = {r["ticker"] for r in data["references"]}
    assert bf2.MARKET_TICKER in references
    assert not references & set(tickers), "reference ETFs must not be forecast targets"
    assert all(s["sector"] for s in data["stocks"])


def test_universe_v1_is_unchanged_by_v2():
    v1_file = UNIVERSE_V2.parent / "universe.json"
    assert json.loads(v1_file.read_text(encoding="utf-8"))["tickers"] == ["AAPL", "MSFT", "NVDA"]
