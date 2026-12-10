"""
Tests for eval_v2.py: the baselines, and the date-clustered evaluation with a block bootstrap.

Synthetic stocks are used on purpose. With GARCH-style returns the volatility really is predictable, so the baselines
must beat a constant. With constant-volatility returns it is not, so no baseline may claim a big win.
"""

import numpy as np
import pandas as pd
import pytest

import build_features_v2 as bf2
import eval_v2 as ev

N = 1500


def garch_prices(ticker: str, seed: int, n: int = N, persistent: bool = True) -> pd.DataFrame:
    """Daily OHLCV from GARCH(1,1) returns (volatility clusters) or from constant-volatility returns."""
    rng = np.random.default_rng(seed)
    omega, alpha, beta = (2e-6, 0.10, 0.88) if persistent else (0.0, 0.0, 0.0)
    r = np.empty(n)
    var = 1.5e-4 if persistent else 1.5e-4
    for t in range(n):
        r[t] = np.sqrt(var) * rng.normal()
        if persistent:
            var = omega + alpha * r[t] ** 2 + beta * var
    dates = pd.bdate_range("2018-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[100, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0005, 0.004, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0005, 0.004, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"Date": dates, "Ticker": ticker, "Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume})


def dataset(persistent: bool, tickers=("AAA", "BBB", "CCC", "DDD")) -> pd.DataFrame:
    raw = pd.concat([garch_prices(t, seed=i, persistent=persistent) for i, t in enumerate(tickers)]
                    + [garch_prices("SPY", seed=99, persistent=persistent)], ignore_index=True)
    return bf2.build_dataset(raw, list(tickers))


@pytest.fixture(scope="module")
def clustered():
    return dataset(persistent=True)


@pytest.fixture(scope="module")
def flat():
    return dataset(persistent=False)


def metric(table, task, split, model, column="rmse_vs_ref"):
    row = table[(table["task"] == task) & (table["split"] == split) & (table["model"] == model)]
    assert len(row) == 1
    return float(row[column].iloc[0])


# --------------------------------------------------
# 1. The block bootstrap
# --------------------------------------------------

def test_identical_losses_give_ratio_one_and_no_width():
    loss = np.abs(np.random.default_rng(0).normal(size=200)) + 0.1
    ratio, lo, hi = ev.block_bootstrap_ratio(loss, loss, block=21)
    assert ratio == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_a_constant_improvement_is_recovered():
    den = np.abs(np.random.default_rng(1).normal(size=200)) + 0.5
    ratio, lo, hi = ev.block_bootstrap_ratio(0.8 * den, den, block=21)
    assert ratio == pytest.approx(0.8) and lo == pytest.approx(0.8) and hi == pytest.approx(0.8)


def test_blocks_widen_the_interval_when_neighbouring_dates_are_related():
    """With strongly autocorrelated losses, resampling single dates (block 1) is overconfident."""
    rng = np.random.default_rng(3)
    n = 400

    def ar1(phi):
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.normal()
        return np.exp(0.3 * x)

    num, den = ar1(0.95), ar1(0.95)
    _, lo1, hi1 = ev.block_bootstrap_ratio(num, den, block=1)
    _, lo21, hi21 = ev.block_bootstrap_ratio(num, den, block=21)
    assert (hi21 - lo21) > 1.5 * (hi1 - lo1)


def test_bootstrap_is_reproducible():
    a = np.random.default_rng(4).random(100) + 0.1
    b = np.random.default_rng(5).random(100) + 0.1
    assert ev.block_bootstrap_ratio(a, b, 10) == ev.block_bootstrap_ratio(a, b, 10)


# --------------------------------------------------
# 2. Baseline inputs never use the future
# --------------------------------------------------

def test_har_components_do_not_depend_on_future_returns(clustered):
    base = ev.add_har_components(clustered)
    cut = base["Date"].sort_values().unique()[900]
    altered = clustered.copy()
    altered.loc[altered["Date"] > cut, "ret_1"] *= 5.0
    new = ev.add_har_components(altered)
    before = base["Date"] <= cut
    pd.testing.assert_frame_equal(base.loc[before, ["h1", "h5", "h20"]], new.loc[before, ["h1", "h5", "h20"]])
    assert not np.allclose(base.loc[~before, "h5"], new.loc[~before, "h5"], equal_nan=True)


# --------------------------------------------------
# 3. Baselines are fitted on train only
# --------------------------------------------------

def vol_preds(df):
    return ev.vol_baselines(ev.add_har_components(df), "target_logvol21")


def test_changing_test_targets_changes_no_prediction(clustered):
    base = vol_preds(clustered)
    altered = clustered.copy()
    altered.loc[altered["split"] == "test", ["target_logvol21", "target_logvol10", "target_ret21"]] += 3.0
    new = vol_preds(altered)
    pd.testing.assert_frame_equal(base, new)


def test_changing_validation_targets_changes_only_the_ridge_alpha_choice(clustered):
    base = vol_preds(clustered)
    altered = clustered.copy()
    altered.loc[altered["split"] == "val", "target_logvol21"] += 3.0
    new = vol_preds(altered)
    for model in ["const_pool", "const", "persist", "har"]:
        pd.testing.assert_series_equal(base[model], new[model])


def test_changing_train_targets_does_change_predictions(clustered):
    """The check above could pass for the wrong reason, so confirm the baselines do read the train targets."""
    base = vol_preds(clustered)
    altered = clustered.copy()
    altered.loc[altered["split"] == "train", "target_logvol21"] += 1.0
    new = vol_preds(altered)
    for model in ["const_pool", "const", "persist", "har", "ridge_last"]:
        assert not np.allclose(base[model], new[model]), model


# --------------------------------------------------
# 4. What the baselines should and should not achieve
# --------------------------------------------------

def test_with_clustering_volatility_har_and_persist_beat_a_constant(clustered):
    table = ev.run_baselines(clustered, n_boot=200)
    for task in ("vol10", "vol21"):
        rmse = lambda m: metric(table, task, "test", m, "rmse")
        assert rmse("har") < 0.95 * rmse("const_pool")
        assert rmse("persist") < 0.97 * rmse("const_pool")


def test_without_clustering_nothing_wins_big(flat):
    """Constant volatility: the best forecast is a constant. A model that claims to be 10% better is fooling itself."""
    table = ev.run_baselines(flat, n_boot=200)
    for task in ("vol10", "vol21"):
        floor = metric(table, task, "test", "const_pool", "rmse")
        for model in ("har", "persist", "ridge_last"):
            assert metric(table, task, "test", model, "rmse") > 0.9 * floor, f"{task} {model}"


def test_returns_have_zero_and_mean_baselines_and_the_reference_is_exactly_one(clustered):
    table = ev.run_baselines(clustered, n_boot=200)
    r = table[(table["task"] == "ret21") & (table["split"] == "test")].set_index("model")
    assert set(r.index) == {"zero", "train_mean"}
    assert r.loc["zero", ["rmse_vs_ref", "ci_low", "ci_high"]].tolist() == pytest.approx([1.0, 1.0, 1.0])


# --------------------------------------------------
# 5. The evaluation counts dates, not rows
# --------------------------------------------------

def test_sample_size_is_reported_in_dates_and_windows(clustered):
    table = ev.run_baselines(clustered, n_boot=100)
    row = table[(table["task"] == "vol21") & (table["split"] == "test") & (table["model"] == "har")].iloc[0]
    test = clustered[clustered["split"] == "test"]
    assert row["n_dates"] == test["Date"].nunique()
    assert row["n_rows"] == len(test) == row["n_dates"] * 4
    assert row["independent_windows"] == pytest.approx(row["n_dates"] / 21, abs=0.05)


def test_the_interval_contains_the_point_estimate(clustered):
    table = ev.run_baselines(clustered, n_boot=300)
    ok = (table["ci_low"] <= table["rmse_vs_ref"] + 1e-9) & (table["rmse_vs_ref"] <= table["ci_high"] + 1e-9)
    assert ok.all()


def test_ridge_alpha_never_sees_the_test_split(clustered):
    """Mutation guard for the one place a validation split is used: changing test targets must not move ridge_last."""
    altered = clustered.copy()
    altered.loc[altered["split"] == "test", "target_logvol21"] += 2.0
    a = vol_preds(clustered)["ridge_last"]
    b = vol_preds(altered)["ridge_last"]
    pd.testing.assert_series_equal(a, b)


def test_ridge_scaler_ignores_test_features(clustered):
    """Feature scaling is fitted on train. Different test-period features must not move any earlier prediction."""
    base = vol_preds(clustered)
    altered = clustered.copy()
    in_test = altered["split"] == "test"
    altered.loc[in_test, "rsi_14"] = altered.loc[in_test, "rsi_14"] * 0.3 + 5.0
    new = vol_preds(altered)
    earlier = clustered.loc[base.index, "split"].isin(["train", "val"])
    pd.testing.assert_series_equal(base.loc[earlier, "ridge_last"], new.loc[earlier, "ridge_last"])
    assert not np.allclose(base.loc[~earlier, "ridge_last"], new.loc[~earlier, "ridge_last"])  # the test can see a change


def test_return_baselines_are_exactly_zero_and_the_train_average(clustered):
    preds = ev.return_baselines(clustered, "target_ret21")
    assert (preds["zero"] == 0.0).all()
    train = clustered[clustered["split"] == "train"]
    mean = train.groupby("Ticker")["target_ret21"].mean()
    expected = clustered.loc[preds.index, "Ticker"].map(mean)
    pd.testing.assert_series_equal(preds["train_mean"], expected, check_names=False)
    assert set(clustered.loc[preds.index, "split"]) == {"train", "val", "test"}


def test_main_writes_the_metrics_file(tmp_path, clustered, monkeypatch):
    features = tmp_path / "features_v2.csv"
    clustered.to_csv(features, index=False)
    out = tmp_path / "pred" / "metrics.csv"
    monkeypatch.setattr("sys.argv", ["eval_v2.py", "--features", str(features), "--output", str(out)])
    monkeypatch.setattr(ev, "N_BOOT", 50)
    ev.main()
    written = pd.read_csv(out)
    assert {"task", "split", "model", "rmse", "rmse_vs_ref", "ci_low", "ci_high", "independent_windows"} <= set(written.columns)
    assert set(written["task"]) == {"vol10", "vol21", "ret21"}
