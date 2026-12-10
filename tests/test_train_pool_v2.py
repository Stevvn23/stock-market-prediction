"""
Tests for train_pool_v2.py.

The windowing and scaling tests need no TensorFlow. The training tests do, and are skipped where keras is not installed
(the lightweight CI job); they run in the project's own environment.

What must not break: a window holds only past rows of ONE stock, scaling is fitted on train only, and the target is the
change from the stock's own level.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

import eval_v2 as ev
import train_pool_v2 as tp
from build_sequences import select_feature_columns
from test_eval_v2 import dataset


def has_keras() -> bool:
    return hasattr(sys.modules.get("keras"), "Sequential")


needs_keras = pytest.mark.skipif(not has_keras(), reason="keras is not installed")


@pytest.fixture(scope="module")
def df():
    out = dataset(persistent=True)
    return out.sort_values(["Ticker", "Date"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def cols(df):
    return select_feature_columns(df.columns)


# --------------------------------------------------
# 1. Scaling
# --------------------------------------------------

def test_there_are_16_features_and_no_target(cols):
    assert len(cols) == 16 and not any(c.startswith("target_") for c in cols)
    assert tp.LEVEL_COLUMN in cols and "mkt_vol_20" in cols


def test_scaler_is_fitted_on_train_only(df, cols):
    base = tp.fit_scaler(df, cols)
    altered = df.copy()
    altered.loc[altered["split"] != "train", cols] = 1e6
    new = tp.fit_scaler(altered, cols)
    np.testing.assert_array_equal(base["mean"], new["mean"])
    np.testing.assert_array_equal(base["std"], new["std"])
    train_scaled = (df.loc[df["split"] == "train", cols].to_numpy() - base["mean"]) / base["std"]
    np.testing.assert_allclose(train_scaled.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(train_scaled.std(axis=0, ddof=1), 1, atol=1e-9)


# --------------------------------------------------
# 2. Windows
# --------------------------------------------------

def test_window_shape_and_contents(df, cols):
    scaler = tp.fit_scaler(df, cols)
    x, idx = tp.make_windows(df, cols, scaler, ["val"])
    assert x.shape == (len(idx), tp.SEQ_LEN, len(cols)) and x.dtype == np.float32
    assert set(idx) == set(df.index[df["split"] == "val"])
    for i in (0, len(idx) // 2, len(idx) - 1):
        row = idx[i]
        g = df[df["Ticker"] == df.loc[row, "Ticker"]]
        pos = list(g.index).index(row)
        expected = (g[cols].iloc[pos - tp.SEQ_LEN + 1:pos + 1].to_numpy() - scaler["mean"]) / scaler["std"]
        np.testing.assert_allclose(x[i], expected, rtol=1e-5, atol=1e-6)


def test_a_window_is_consecutive_rows_of_one_stock_ending_at_its_own_row(df, cols):
    marked = df.copy()
    marked["rsi_14"] = np.arange(len(marked), dtype=float)             # a row number as a feature
    identity = {"mean": np.zeros(len(cols)), "std": np.ones(len(cols))}
    x, idx = tp.make_windows(marked, cols, identity, ["train", "val", "test"])
    k = cols.index("rsi_14")
    markers = x[:, :, k].astype(np.int64)
    assert (markers[:, -1] == idx).all(), "the window must end at its own row"
    assert (np.diff(markers, axis=1) == 1).all(), "rows in a window must be consecutive"
    codes = marked["Ticker"].astype("category").cat.codes.to_numpy()
    assert (codes[markers] == codes[markers][:, [0]]).all(), "a window must not mix stocks"


def test_windows_only_exist_for_rows_with_enough_history(df, cols):
    scaler = tp.fit_scaler(df, cols)
    x, idx = tp.make_windows(df, cols, scaler, ["train"])
    n_train = int((df["split"] == "train").sum())
    assert len(idx) == n_train - (tp.SEQ_LEN - 1) * df["Ticker"].nunique()
    assert set(df.loc[idx, "split"]) == {"train"}


def test_windows_skip_purge_unresolved_and_inference_rows(df, cols):
    scaler = tp.fit_scaler(df, cols)
    _, idx = tp.make_windows(df, cols, scaler, ["train", "val", "test"])
    assert not set(df.loc[idx, "split"]) & {"purge", "unresolved", "inference"}


def test_windows_do_not_depend_on_the_future(df, cols):
    scaler = tp.fit_scaler(df, cols)
    val_dates = np.sort(df.loc[df["split"] == "val", "Date"].unique())
    cut = val_dates[len(val_dates) // 2]
    base_x, base_idx = tp.make_windows(df, cols, scaler, ["val", "test"])

    altered = df.copy()
    future = altered["Date"] > cut
    altered.loc[future, cols] = altered.loc[future, cols].to_numpy() * 3.0 + 1.0
    new_x, new_idx = tp.make_windows(altered, cols, scaler, ["val", "test"])

    assert (base_idx == new_idx).all()
    before = (df.loc[base_idx, "Date"] <= cut).to_numpy()
    np.testing.assert_array_equal(base_x[before], new_x[before])
    assert not np.array_equal(base_x[~before], new_x[~before])           # the test can see a change


# --------------------------------------------------
# 3. Targets
# --------------------------------------------------

def test_relative_target_is_the_change_from_the_stocks_own_level(df, cols):
    scaler = tp.fit_scaler(df, cols)
    _, idx = tp.make_windows(df, cols, scaler, ["val"])
    rel = tp.relative_targets(df, idx)
    assert rel.shape == (len(idx), 2)
    row = idx[123]
    assert rel[123, 0] == pytest.approx(df.loc[row, "target_logvol10"] - df.loc[row, "logvol_63"])
    assert rel[123, 1] == pytest.approx(df.loc[row, "target_logvol21"] - df.loc[row, "logvol_63"])


def test_forecast_is_level_plus_destandardized_change(df, cols):
    scaler = tp.fit_scaler(df, cols)
    _, idx = tp.make_windows(df, cols, scaler, ["train"])
    rel = tp.relative_targets(df, idx)
    y_mean, y_std = rel.mean(axis=0), rel.std(axis=0)
    standardized = (rel - y_mean) / y_std
    back = tp.to_log_vol(standardized, df.loc[idx, tp.LEVEL_COLUMN].to_numpy(), y_mean, y_std)
    np.testing.assert_allclose(back[:, 0], df.loc[idx, "target_logvol10"], atol=1e-9)
    np.testing.assert_allclose(back[:, 1], df.loc[idx, "target_logvol21"], atol=1e-9)


# --------------------------------------------------
# 4. The decision rule
# --------------------------------------------------

def table(ridge10, ridge21, har10=0.9, har21=0.9):
    """Validation metrics reduced to the columns the rule reads: the LSTM's interval upper end against each reference."""
    rows = []
    for task, ridge, har in (("vol10", ridge10, har10), ("vol21", ridge21, har21)):
        rows.append({"task": task, "reference": "ridge_last", "model": "lstm_ens", "ci_high": ridge})
        rows.append({"task": task, "reference": "har", "model": "lstm_ens", "ci_high": har})
        rows.append({"task": task, "reference": "har", "model": "ridge_last", "ci_high": 1.2})   # other rows are ignored
    return pd.DataFrame(rows)


def test_lstm_is_main_only_if_both_intervals_are_below_one():
    assert tp.lstm_decision(table(0.97, 0.99))["lstm_is_main"] is True
    assert tp.lstm_decision(table(0.97, 1.01))["lstm_is_main"] is False
    assert tp.lstm_decision(table(1.00, 0.90))["lstm_is_main"] is False       # exactly 1.0 does not count
    assert tp.lstm_decision(table(0.97, 1.01))["vol10"] is True


def test_lstm_must_also_beat_har_not_only_ridge():
    assert tp.lstm_decision(table(0.9, 0.9, har10=1.05))["lstm_is_main"] is False
    assert tp.lstm_decision(table(0.9, 0.9, har21=1.05))["vol21"] is False


# --------------------------------------------------
# 5. Training (needs keras)
# --------------------------------------------------

@needs_keras
def test_model_output_has_one_number_per_horizon():
    model = tp.build_model(tp.SEQ_LEN, 16, units=4)
    assert model.predict(np.zeros((3, tp.SEQ_LEN, 16), dtype=np.float32), verbose=0).shape == (3, 2)


@needs_keras
def test_end_to_end_run_saves_models_that_reproduce_the_predictions(df, tmp_path, monkeypatch):
    import keras
    features = tmp_path / "features_v2.csv"
    df.to_csv(features, index=False)
    model_dir, pred_dir = tmp_path / "models", tmp_path / "pred"
    monkeypatch.setattr("sys.argv", ["train_pool_v2.py", "--features", str(features), "--model-dir", str(model_dir),
                                     "--pred-dir", str(pred_dir), "--seeds", "2", "--epochs", "6", "--units", "8",
                                     "--n-boot", "50"])
    tp.main()

    meta = json.loads((model_dir / "lstm_pool_v2_meta.json").read_text())
    assert meta["n_seeds"] == 2 and len(meta["feature_columns"]) == 16 and meta["seq_len"] == 60
    assert len(meta["scaler_mean"]) == len(meta["scaler_std"]) == 16
    assert [p.name for p in sorted(model_dir.glob("*.keras"))] == ["lstm_pool_v2_s0.keras", "lstm_pool_v2_s1.keras"]

    metrics = pd.read_csv(pred_dir / "pool_v2_metrics.csv")
    assert {"lstm_ens", "har", "ridge_last", "const_pool"} <= set(metrics["model"])
    assert set(metrics["reference"]) == {"har", "ridge_last"}

    # The frozen files alone (models + meta) must be enough to rebuild the saved forecasts.
    saved = pd.read_csv(pred_dir / "pool_v2_predictions.csv", parse_dates=["Date"])
    scaler = {"mean": np.array(meta["scaler_mean"]), "std": np.array(meta["scaler_std"])}
    x, idx = tp.make_windows(df, meta["feature_columns"], scaler, ["val"])
    out = np.mean([keras.saving.load_model(model_dir / f"lstm_pool_v2_s{k}.keras", compile=False)
                   .predict(x, verbose=0) for k in range(2)], axis=0)
    rebuilt = tp.to_log_vol(out, df.loc[idx, "logvol_63"].to_numpy(), np.array(meta["y_mean"]), np.array(meta["y_std"]))
    mine = df.loc[idx, ["Ticker", "Date"]].assign(v10=rebuilt[:, 0], v21=rebuilt[:, 1])
    got = saved[saved["split"] == "val"].merge(mine, on=["Ticker", "Date"])
    assert len(got) == len(idx)
    np.testing.assert_allclose(got["lstm_vol21"], got["v21"], atol=1e-4)
    np.testing.assert_allclose(got["lstm_vol10"], got["v10"], atol=1e-4)

    # Guard against gross mistakes only (a sign error on the level would give errors of several log units). A tiny model
    # trained for a few epochs on 4 synthetic stocks is not expected to be good.
    val = metrics[(metrics["task"] == "vol21") & (metrics["split"] == "val") & (metrics["reference"] == "har")]
    rmse = val.set_index("model")["rmse"]
    assert rmse["lstm_ens"] < 1.5 * rmse["const_pool"]
