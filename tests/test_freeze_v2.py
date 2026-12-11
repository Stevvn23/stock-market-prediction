"""
Tests for freeze_v2.py: the frozen ridge model and the likely range.

Three promises are checked:
  1. the frozen model is exactly the ridge_last that was evaluated (and survives a round trip through JSON);
  2. nothing from the test split reaches the model or the calibration, and no label is used as a feature;
  3. the range does what it says: it is symmetric in log terms, and it covers about as often as promised.
"""

import json

import numpy as np
import pandas as pd
import pytest

import eval_v2 as ev
import freeze_v2 as fz
from test_eval_v2 import dataset


@pytest.fixture(scope="module")
def df():
    out = dataset(persistent=True)
    out = out.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return fz.add_realized_returns(out)


@pytest.fixture(scope="module")
def model(df):
    return fz.freeze(df)


# --------------------------------------------------
# 1. Frozen model = evaluated model
# --------------------------------------------------

def test_frozen_ridge_gives_exactly_the_evaluated_ridge_last(df):
    for task in fz.TASKS:
        y_col = ev.TASKS[task][0]
        evaluated = ev.vol_baselines(ev.add_har_components(df), y_col)["ridge_last"]
        params = ev.fit_ridge_last(df, y_col)
        frozen = pd.Series(ev.predict_ridge_last(params, df.loc[evaluated.index]), index=evaluated.index)
        np.testing.assert_allclose(frozen, evaluated, rtol=0, atol=1e-10)


def test_frozen_ridge_matches_an_independent_refit_with_scikit_learn(df):
    """The check above compares the code with itself. This one recomputes the model from scratch."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    y_col = "target_logvol21"
    params = ev.fit_ridge_last(df, y_col)
    features = [c for c in df.columns
                if c not in ("Date", "Ticker", "Close", "split") and not c.startswith("target_")]
    assert params["features"] == features

    train = df[df["split"] == "train"]
    scaler = StandardScaler().fit(train[features])
    ridge = Ridge(alpha=params["alpha"]).fit(scaler.transform(train[features]), train[y_col] - train["logvol_63"])

    test = df[df["split"] == "test"]
    expected = test["logvol_63"].to_numpy() + ridge.predict(scaler.transform(test[features]))
    np.testing.assert_allclose(ev.predict_ridge_last(params, test), expected, atol=1e-9)
    # A forecast of log-volatility lives around the stock's own level, not around zero.
    assert abs(np.mean(expected - test["logvol_63"])) < 0.5


def test_json_round_trip_changes_no_prediction(df, model, tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    back = json.loads(path.read_text(encoding="utf-8"))
    rows = df[df["split"] == "test"]
    for task in fz.TASKS:
        np.testing.assert_array_equal(ev.predict_ridge_last(model["tasks"][task], rows),
                                      ev.predict_ridge_last(back["tasks"][task], rows))
        assert back["tasks"][task]["range_q"] == model["tasks"][task]["range_q"]


def test_the_model_uses_the_16_features_and_no_label(df, model):
    for task in fz.TASKS:
        features = model["tasks"][task]["features"]
        assert len(features) == 16
        assert not any(c.startswith("target_") for c in features)
        assert "logvol_63" in features and "mkt_vol_20" in features


# --------------------------------------------------
# 2. Nothing from the test split gets in
# --------------------------------------------------

def test_changing_test_data_changes_neither_the_model_nor_the_range(df, model):
    altered = df.copy()
    test = altered["split"] == "test"
    for col in ["target_logvol10", "target_logvol21", "target_realret10", "target_realret21"]:
        altered.loc[test, col] += 1.0
    altered.loc[test, "Close"] *= 1.5
    new = fz.freeze(altered)
    assert new["tasks"] == model["tasks"]


def test_the_range_does_read_validation_data(df, model):
    """The check above could pass for the wrong reason, so confirm the calibration reacts to train and validation."""
    altered = df.copy()
    val = altered["split"] == "val"
    altered.loc[val, "target_realret21"] *= 3.0
    assert fz.freeze(altered)["tasks"]["vol21"]["range_q"] != model["tasks"]["vol21"]["range_q"]


def test_realized_returns_match_the_feature_tables_own_21_day_return(df):
    ok = df["target_ret21"].notna()
    np.testing.assert_allclose(df.loc[ok, "target_realret21"], df.loc[ok, "target_ret21"], atol=1e-12)
    last = df.groupby("Ticker").tail(10)
    assert last["target_realret10"].isna().all()
    assert df.groupby("Ticker").tail(11).groupby("Ticker").head(1)["target_realret10"].notna().all()


# --------------------------------------------------
# 3. The range
# --------------------------------------------------

def test_calibration_is_the_quantile_of_absolute_moves():
    z = np.abs(np.random.default_rng(0).normal(size=100_000))
    q = fz.calibrate(z)
    assert q["0.8"] == pytest.approx(1.2816, abs=0.02)        # the 80% two-sided normal multiplier
    assert q["0.95"] == pytest.approx(1.96, abs=0.03)
    assert q["0.95"] > q["0.8"]


def test_range_is_symmetric_in_log_terms_and_wider_for_longer_horizons_and_higher_volatility():
    low, high = fz.likely_range(100.0, np.log(0.02), 21, 1.28)
    assert low < 100.0 < high
    assert high / 100.0 == pytest.approx(100.0 / low)
    reach = 1.28 * 0.02 * np.sqrt(21)
    assert high == pytest.approx(100 * np.exp(reach))
    low10, high10 = fz.likely_range(100.0, np.log(0.02), 10, 1.28)
    assert high10 < high and low10 > low
    _, high_wild = fz.likely_range(100.0, np.log(0.04), 21, 1.28)
    assert high_wild > high


def test_move_scale_uses_the_square_root_of_time():
    assert fz.move_scale(np.log(0.02), 21) == pytest.approx(0.02 * np.sqrt(21))
    assert fz.move_scale(np.log(0.02), 10) == pytest.approx(0.02 * np.sqrt(10))


def test_coverage_on_the_calibration_data_is_close_to_nominal(df, model):
    """On validation (part of the calibration data) the 80% and 95% ranges must be near 80% and 95%."""
    for task in fz.TASKS:
        params = model["tasks"][task]
        table = pd.DataFrame(fz.coverage(df, params, task, params["range_q"], "val", n_boot=100))
        cov = table[table["measure"] == "coverage"].set_index("level")["value"]
        assert cov[0.8] == pytest.approx(0.80, abs=0.07)
        assert cov[0.95] == pytest.approx(0.95, abs=0.05)


def test_inside_below_and_above_add_up_to_one(df, model):
    params = model["tasks"]["vol21"]
    table = pd.DataFrame(fz.coverage(df, params, "vol21", params["range_q"], "test", n_boot=100))
    for level, t in table.groupby("level"):
        v = t.set_index("measure")["value"]
        assert v["coverage"] + v["below"] + v["above"] == pytest.approx(1.0)
        lo, hi = t[t["measure"] == "coverage"][["ci_low", "ci_high"]].iloc[0]
        assert lo <= v["coverage"] <= hi


def test_a_range_that_is_too_narrow_shows_up_as_low_coverage(df, model):
    """The coverage check must be able to fail: halve the multiplier and coverage must drop clearly."""
    params = model["tasks"]["vol21"]
    narrow = {level: q * 0.5 for level, q in params["range_q"].items()}
    cov = {}
    for name, q in (("proper", params["range_q"]), ("narrow", narrow)):
        t = pd.DataFrame(fz.coverage(df, params, "vol21", q, "test", n_boot=50))
        cov[name] = t[(t["measure"] == "coverage") & (t["level"] == 0.8)]["value"].iloc[0]
    assert cov["narrow"] < cov["proper"] - 0.2


def test_main_writes_the_model_and_the_coverage_table(df, tmp_path, monkeypatch):
    features = tmp_path / "features_v2.csv"
    df.drop(columns=["target_realret10", "target_realret21"]).to_csv(features, index=False)
    model_file, cov_file = tmp_path / "models" / "ridge_pool_v2.json", tmp_path / "pred" / "cone.csv"
    monkeypatch.setattr("sys.argv", ["freeze_v2.py", "--features", str(features), "--model-file", str(model_file),
                                     "--coverage-file", str(cov_file), "--n-boot", "30"])
    fz.main()
    saved = json.loads(model_file.read_text(encoding="utf-8"))
    assert saved["model_version"] == "ridge_pool_v2" and set(saved["tasks"]) == {"vol10", "vol21"}
    assert len(saved["features_sha256"]) == 64 and saved["range_calibrated_on"] == ["train", "val"]
    table = pd.read_csv(cov_file)
    assert set(table["split"]) == {"val", "test"} and set(table["measure"]) == {"coverage", "below", "above"}


def test_a_frozen_file_is_never_overwritten_by_accident(df, tmp_path, monkeypatch):
    features = tmp_path / "features_v2.csv"
    df.drop(columns=["target_realret10", "target_realret21"]).to_csv(features, index=False)
    model_file = tmp_path / "ridge_pool_v2.json"
    model_file.write_text("frozen yesterday", encoding="utf-8")
    argv = ["freeze_v2.py", "--features", str(features), "--model-file", str(model_file),
            "--coverage-file", str(tmp_path / "cone.csv"), "--n-boot", "20"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="already exists"):
        fz.main()
    assert model_file.read_text(encoding="utf-8") == "frozen yesterday"

    monkeypatch.setattr("sys.argv", argv + ["--force"])
    fz.main()
    assert json.loads(model_file.read_text(encoding="utf-8"))["model_version"] == "ridge_pool_v2"
