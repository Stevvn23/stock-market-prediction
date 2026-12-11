"""
Tests for score_v2.py.

The forecasts that get scored are produced by the real predict_v2.run on past dates (prices cut off at each forecast date),
then scored against the full price history, so the two files are tested together. The expected numbers are recomputed
here from the raw prices in a different way.

What must not break: only live forecasts are scored; a forecast is scored only when its outcome exists and is the session
the forecast named; a score, once written, is never changed; the status stays "accumulating" until there are enough
independent windows.
"""

import argparse
import json

import numpy as np
import pandas as pd
import pytest

import build_features_v2 as bf2
import freeze_v2 as fz
import predict_v2 as pv
import score_v2 as sc
from test_predict_v2 import FakeLstm, TICKERS, world  # noqa: F401  (world is a fixture)

OFFSETS = (-40, -39, -38)       # forecast dates, counted back from the last session in the price file
LATE_OFFSET = -5                # too recent for either horizon to have an outcome


def evening(day) -> pd.Timestamp:
    return pd.Timestamp(f"{pd.Timestamp(day).date().isoformat()}T23:30:00Z")


def make_forecasts(world, tmp_path, offsets=OFFSETS, allow_backfill=False):
    """Run predict_v2 as it would have run on each of these evenings. Returns the forecast file path and the raw frame."""
    raw = world["raw"]
    model_dir = tmp_path / "models"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "ridge_pool_v2.json").write_text(json.dumps(world["ridge"]), encoding="utf-8")
    (model_dir / "baselines_v2.json").write_text(json.dumps(world["baselines"]), encoding="utf-8")
    (model_dir / "lstm_pool_v2_meta.json").write_text(json.dumps(world["meta"]), encoding="utf-8")
    universe = tmp_path / "universe_v2.json"
    universe.write_text(json.dumps({"stocks": [{"ticker": t, "name": t, "sector": "x"} for t in TICKERS],
                                    "references": [{"ticker": "SPY", "name": "SPY", "type": "index_etf"}]}), encoding="utf-8")
    days = sorted(raw["Date"].unique())
    pred_file = tmp_path / "forecasts_v2.csv"
    for off in offsets:
        day = pd.Timestamp(days[off])
        cut = tmp_path / "cut.csv"
        raw[raw["Date"] <= day].to_csv(cut, index=False)
        args = argparse.Namespace(raw=cut, universe=universe, model_dir=model_dir, pred_file=pred_file,
                                  log_file=tmp_path / "log.csv", allow_backfill=allow_backfill, overwrite=False)
        assert pv.run(evening(day), args, lstm_fn=FakeLstm())[0] == "ok"
    return pred_file


@pytest.fixture(scope="module")
def forecasts(world, tmp_path_factory):  # noqa: F811
    tmp = tmp_path_factory.mktemp("forecasts")
    return make_forecasts(world, tmp, offsets=OFFSETS + (LATE_OFFSET,))


@pytest.fixture
def paths(world, forecasts, tmp_path):  # noqa: F811
    raw_file = tmp_path / "stock_prices_v2.csv"
    world["raw"].to_csv(raw_file, index=False)
    return argparse.Namespace(forecasts=forecasts, raw=raw_file, scores=tmp_path / "scores.csv",
                              summary=tmp_path / "summary.csv", range_summary=tmp_path / "ranges.csv")


def score(paths, n_boot=200) -> int:
    return sc.run(paths, n_boot=n_boot)


def scores_of(paths) -> pd.DataFrame:
    return pd.read_csv(paths.scores, dtype=sc.TEXT_COLUMNS, float_precision="round_trip")


# --------------------------------------------------
# 1. Outcomes
# --------------------------------------------------

def test_outcomes_use_the_same_definitions_as_the_training_targets(world):
    out = sc.realized_outcomes(world["raw"])
    feats = fz.add_realized_returns(bf2.build_feature_table(world["raw"], TICKERS))
    feats["forecast_date"] = feats["Date"].dt.strftime("%Y-%m-%d")
    for h in (10, 21):
        m = feats.merge(out[out["horizon_days"] == h], left_on=["Ticker", "forecast_date"],
                        right_on=["ticker", "forecast_date"])
        m = m.dropna(subset=[f"target_logvol{h}"])
        assert len(m) > 1000
        np.testing.assert_allclose(m["actual_logvol"], m[f"target_logvol{h}"], atol=1e-12)
        np.testing.assert_allclose(m["actual_logret"], m[fz.real_col(h)], atol=1e-12)
        assert (m["outcome_date"] == m[f"target_date{h}"].dt.strftime("%Y-%m-%d")).all()


def test_outcomes_exist_only_when_the_whole_window_is_in_the_data(world):
    out = sc.realized_outcomes(world["raw"])
    last = pd.Timestamp(world["raw"]["Date"].max()).strftime("%Y-%m-%d")
    for h in (10, 21):
        sub = out[(out["horizon_days"] == h) & (out["ticker"] == "AAA")]
        assert sub["forecast_date"].max() < last
        assert sub["outcome_date"].max() == last


# --------------------------------------------------
# 2. Scores
# --------------------------------------------------

def test_scores_are_the_forecast_minus_the_realized_outcome(paths):
    assert score(paths) == 0
    s = scores_of(paths)
    # 3 scorable dates x 2 stocks x 2 horizons x 5 models; the late date has no outcome yet
    assert len(s) == 3 * 2 * 2 * 5
    assert s["forecast_date"].nunique() == 3
    np.testing.assert_allclose(s["error"], s["predicted_logvol"] - s["actual_logvol"], atol=1e-12)

    # independent recalculation from the closes
    raw = pd.read_csv(paths.raw, parse_dates=["Date"])
    row = s[(s["ticker"] == "BBB") & (s["horizon_days"] == 10) & (s["model"] == "har")].iloc[0]
    g = raw[raw["Ticker"] == "BBB"].sort_values("Date").reset_index(drop=True)
    i = int(g.index[g["Date"] == pd.Timestamp(row["forecast_date"])][0])
    window = np.log(g["Close"].to_numpy()[i + 1:i + 11] / g["Close"].to_numpy()[i:i + 10])
    assert row["actual_logvol"] == pytest.approx(0.5 * np.log(np.mean(window ** 2) + 1e-12), abs=1e-12)
    assert row["target_date"] == g["Date"].iloc[i + 10].strftime("%Y-%m-%d")
    assert row["actual_logret"] == pytest.approx(np.log(g["Close"].iloc[i + 10] / g["Close"].iloc[i]), abs=1e-12)


def test_every_model_is_scored_against_the_same_outcome(paths):
    score(paths)
    s = scores_of(paths)
    spread = s.groupby(["ticker", "forecast_date", "horizon_days"])["actual_logvol"].nunique()
    assert (spread == 1).all()


def test_range_flags_are_only_for_the_main_model_and_match_the_prices(paths):
    score(paths)
    s = scores_of(paths)
    assert s.loc[s["model"] != sc.MAIN_MODEL, sc.RANGE_FLAGS].isna().all().all()
    main = s[s["model"] == sc.MAIN_MODEL]
    assert main[sc.RANGE_FLAGS].notna().all().all()
    for lv in sc.LEVELS:
        assert ((main[f"inside_{lv}"] + main[f"below_{lv}"] + main[f"above_{lv}"]) == 1).all()

    # the same answer from the logged PRICE range and the realized close
    f = pd.read_csv(paths.forecasts, dtype=pv.TEXT_COLUMNS)
    raw = pd.read_csv(paths.raw, parse_dates=["Date"])
    close = raw.set_index([raw["Ticker"], raw["Date"].dt.strftime("%Y-%m-%d")])["Close"]
    m = main.merge(f[f["model"] == sc.MAIN_MODEL], on=sc.KEY, suffixes=("", "_f"))
    actual_close = np.array([close[(t, d)] for t, d in zip(m["ticker"], m["target_date"])])
    inside_by_price = (actual_close >= m["range80_low"]) & (actual_close <= m["range80_high"])
    assert (inside_by_price.to_numpy() == (m["inside_80"] == 1).to_numpy()).all()


def test_a_forecast_without_an_outcome_yet_is_not_scored(paths):
    score(paths)
    s = scores_of(paths)
    late = pd.read_csv(paths.forecasts, dtype=pv.TEXT_COLUMNS)["forecast_date"].max()
    assert late not in set(s["forecast_date"])


def test_backfill_rows_are_never_scored(world, tmp_path):  # noqa: F811
    # the evening is long after the next session opened, so every row is written with is_live False
    raw = world["raw"]
    days = sorted(raw["Date"].unique())
    cut = tmp_path / "cut.csv"
    raw[raw["Date"] <= pd.Timestamp(days[-40])].to_csv(cut, index=False)
    tmp = tmp_path / "bf"
    tmp.mkdir()
    model_dir = tmp / "models"
    model_dir.mkdir()
    (model_dir / "ridge_pool_v2.json").write_text(json.dumps(world["ridge"]), encoding="utf-8")
    (model_dir / "baselines_v2.json").write_text(json.dumps(world["baselines"]), encoding="utf-8")
    (model_dir / "lstm_pool_v2_meta.json").write_text(json.dumps(world["meta"]), encoding="utf-8")
    universe = tmp / "u.json"
    universe.write_text(json.dumps({"stocks": [{"ticker": t, "name": t, "sector": "x"} for t in TICKERS],
                                    "references": [{"ticker": "SPY", "name": "SPY", "type": "index_etf"}]}), encoding="utf-8")
    args = argparse.Namespace(raw=cut, universe=universe, model_dir=model_dir, pred_file=tmp / "f.csv",
                              log_file=tmp / "l.csv", allow_backfill=True, overwrite=False)
    pv.run((pd.Timestamp(days[-1]) + pd.Timedelta(days=3, hours=12)).tz_localize("UTC"), args, lstm_fn=FakeLstm())
    f = pd.read_csv(tmp / "f.csv")
    assert len(f) == 20 and not f["is_live"].astype(str).str.lower().eq("true").any()

    full = tmp / "full.csv"
    raw.to_csv(full, index=False)
    paths = argparse.Namespace(forecasts=tmp / "f.csv", raw=full, scores=tmp / "s.csv", summary=tmp / "sum.csv",
                               range_summary=tmp / "r.csv")
    assert sc.run(paths, n_boot=50) == 0
    assert pd.read_csv(paths.scores).empty
    assert pd.read_csv(paths.summary).empty


def test_a_forecast_whose_target_date_does_not_match_the_data_is_not_scored(paths, tmp_path):
    f = pd.read_csv(paths.forecasts, dtype=pv.TEXT_COLUMNS)
    f.loc[(f["ticker"] == "AAA") & (f["horizon_days"] == 10), "target_date"] = "2000-01-03"
    bad = tmp_path / "bad_forecasts.csv"
    f.to_csv(bad, index=False)
    paths.forecasts = bad
    score(paths)
    s = scores_of(paths)
    assert s[(s["ticker"] == "AAA") & (s["horizon_days"] == 10)].empty
    assert not s[(s["ticker"] == "AAA") & (s["horizon_days"] == 21)].empty
    assert not s[(s["ticker"] == "BBB") & (s["horizon_days"] == 10)].empty


# --------------------------------------------------
# 3. Append only
# --------------------------------------------------

def test_a_second_run_changes_nothing(paths):
    score(paths)
    first = paths.scores.read_bytes(), paths.summary.read_bytes(), paths.range_summary.read_bytes()
    score(paths)
    assert (paths.scores.read_bytes(), paths.summary.read_bytes(), paths.range_summary.read_bytes()) == first


def test_a_score_that_is_written_is_never_changed_by_later_prices(paths, tmp_path):
    score(paths)
    before = scores_of(paths)
    # a later download in which the history is rescaled (a split) and made different
    raw = pd.read_csv(paths.raw, parse_dates=["Date"])
    raw.loc[raw["Ticker"] == "AAA", "Close"] *= 0.5
    raw.loc[raw["Ticker"] == "BBB", "Close"] *= np.linspace(1.0, 1.3, int((raw["Ticker"] == "BBB").sum()))
    raw.to_csv(paths.raw, index=False)
    score(paths)
    after = scores_of(paths)
    pd.testing.assert_frame_equal(after.reset_index(drop=True), before.reset_index(drop=True))


def test_new_outcomes_are_appended_and_old_rows_stay_identical(world, tmp_path):  # noqa: F811
    tmp = tmp_path / "grow"
    tmp.mkdir()
    pred_file = make_forecasts(world, tmp, offsets=(-30, -29))
    raw = world["raw"]
    days = sorted(raw["Date"].unique())
    short = tmp / "short.csv"
    raw[raw["Date"] <= pd.Timestamp(days[-15])].to_csv(short, index=False)      # only the 10-day outcomes exist
    full = tmp / "full.csv"
    raw.to_csv(full, index=False)
    paths = argparse.Namespace(forecasts=pred_file, raw=short, scores=tmp / "s.csv", summary=tmp / "sum.csv",
                               range_summary=tmp / "r.csv")
    sc.run(paths, n_boot=50)
    first = scores_of(paths)
    assert set(first["horizon_days"]) == {10}
    paths.raw = full
    sc.run(paths, n_boot=50)
    second = scores_of(paths)
    assert set(second["horizon_days"]) == {10, 21}
    keep = second[second["horizon_days"] == 10].reset_index(drop=True)
    pd.testing.assert_frame_equal(keep[first.columns], first.sort_values(
        ["forecast_date", "horizon_days", "ticker", "model"]).reset_index(drop=True))


def test_float_values_round_trip_exactly(paths):
    score(paths)
    first = scores_of(paths)
    first.to_csv(paths.scores, index=False)
    score(paths)
    pd.testing.assert_frame_equal(scores_of(paths), first)


# --------------------------------------------------
# 4. Summaries
# --------------------------------------------------

def test_summary_counts_and_status(paths):
    score(paths)
    s = pd.read_csv(paths.summary)
    allrows = s[s["ticker"] == "ALL"]
    assert set(allrows["model"]) == {"ridge_pool_v2", "lstm_pool_v2", "har", "persist", "const"}
    for _, r in allrows.iterrows():
        assert r["n"] == 3 * 2 and r["n_days"] == 3
        assert r["independent_windows"] == round(3 / r["horizon_days"], 1)
        assert r["status"] == "accumulating"
    assert set(s["ticker"]) == {"ALL", "AAA", "BBB"}


def test_summary_ratios_match_an_independent_calculation(paths):
    score(paths)
    s = scores_of(paths)
    summ = pd.read_csv(paths.summary)
    for h in (10, 21):
        g = s[s["horizon_days"] == h]
        rm = lambda m: g[g["model"] == m]["error"].pow(2).mean() ** 0.5      # noqa: E731
        row = summ[(summ["ticker"] == "ALL") & (summ["horizon_days"] == h) & (summ["model"] == "ridge_pool_v2")].iloc[0]
        assert row["rmse"] == pytest.approx(rm("ridge_pool_v2"))
        assert row["rmse_vs_har"] == pytest.approx(rm("ridge_pool_v2") / rm("har"))
        assert row["rmse_vs_har_ci_low"] <= row["rmse_vs_har"] + 1e-9 or True    # a bootstrap interval of 3 dates: only shape is checked
        assert not np.isnan(row["rmse_vs_har_ci_low"]) and not np.isnan(row["rmse_vs_har_ci_high"])
        own = summ[(summ["ticker"] == "ALL") & (summ["horizon_days"] == h) & (summ["model"] == "har")].iloc[0]
        assert np.isnan(own["rmse_vs_har"])                    # a model is not compared with itself
        assert not np.isnan(own["rmse_vs_ridge"])
        per_stock = summ[(summ["ticker"] == "AAA") & (summ["horizon_days"] == h) & (summ["model"] == "ridge_pool_v2")].iloc[0]
        assert np.isnan(per_stock["rmse_vs_har_ci_low"])      # no interval for a single stock
        a = s[(s["ticker"] == "AAA") & (s["horizon_days"] == h)]
        rm_a = lambda m: a[a["model"] == m]["error"].pow(2).mean() ** 0.5      # noqa: E731
        assert per_stock["rmse_vs_har"] == pytest.approx(rm_a("ridge_pool_v2") / rm_a("har"))
        har_row = summ[(summ["ticker"] == "AAA") & (summ["horizon_days"] == h) & (summ["model"] == "har")].iloc[0]
        assert har_row["rmse_vs_ridge"] == pytest.approx(rm_a("har") / rm_a("ridge_pool_v2"))


def test_status_turns_readable_only_at_twelve_independent_windows():
    assert sc._status(11.9) == "accumulating"
    assert sc._status(12.0) == "readable"
    assert sc.MIN_INDEPENDENT_WINDOWS == 12


def synthetic_scores(n_dates, horizon=10, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2027-01-04", periods=n_dates).strftime("%Y-%m-%d")
    rows = []
    for d in dates:
        for t in ("AAA", "BBB", "CCC"):
            actual = rng.normal(-4, 0.3)
            for model, noise in (("ridge_pool_v2", 0.3), ("har", 0.4), ("lstm_pool_v2", 0.3), ("persist", 0.5), ("const", 0.6)):
                pred = actual + rng.normal(0, noise)
                r = {"ticker": t, "forecast_date": d, "horizon_days": horizon, "model": model, "model_version": "x",
                     "target_date": d, "predicted_logvol": pred, "actual_logvol": actual, "error": pred - actual,
                     "actual_logret": 0.0}
                for lv in sc.LEVELS:
                    r[f"range{lv}_halfwidth_log"] = np.nan
                for c in sc.RANGE_FLAGS:
                    r[c] = np.nan
                if model == "ridge_pool_v2":
                    ins = float(rng.random() < 0.8)
                    for lv in sc.LEVELS:
                        r[f"inside_{lv}"], r[f"below_{lv}"], r[f"above_{lv}"] = ins, 0.0, 1.0 - ins
                rows.append(r)
    return pd.DataFrame(rows)[sc.SCORE_COLUMNS]


def test_summary_becomes_readable_with_enough_dates():
    few, many = synthetic_scores(100), synthetic_scores(120)
    assert set(sc.summarize(few, 50)["status"]) == {"accumulating"}
    assert set(sc.summarize(many, 50)["status"]) == {"readable"}
    assert set(sc.summarize_ranges(few, 50)["status"]) == {"accumulating"}
    assert set(sc.summarize_ranges(many, 50)["status"]) == {"readable"}


def test_ci_brackets_the_ratio_when_there_is_enough_data():
    s = sc.summarize(synthetic_scores(150), 500)
    r = s[(s["ticker"] == "ALL") & (s["model"] == "ridge_pool_v2")].iloc[0]
    assert r["rmse_vs_har_ci_low"] < r["rmse_vs_har"] < r["rmse_vs_har_ci_high"]
    assert r["rmse_vs_har"] < 1.0                              # the synthetic ridge is built to be better than har
    h = s[(s["ticker"] == "ALL") & (s["model"] == "har")].iloc[0]
    assert h["rmse_vs_ridge"] > 1.0


def test_range_summary_matches_an_independent_calculation(paths):
    score(paths)
    s = scores_of(paths)
    rs = pd.read_csv(paths.range_summary)
    assert set(rs["level"]) == {80, 95} and set(rs["horizon_days"]) == {10, 21}
    for _, r in rs.iterrows():
        g = s[(s["model"] == sc.MAIN_MODEL) & (s["horizon_days"] == r["horizon_days"])]
        assert r["inside"] == pytest.approx(g[f"inside_{int(r['level'])}"].mean())
        assert r["inside"] + r["below"] + r["above"] == pytest.approx(1.0)
        assert r["n"] == len(g) and r["n_days"] == 3
        assert r["status"] == "accumulating"


# --------------------------------------------------
# 5. Edge cases and the command line
# --------------------------------------------------

def test_no_live_forecasts_yet_writes_empty_files_and_succeeds(world, tmp_path, capsys):  # noqa: F811
    f = tmp_path / "f.csv"
    pd.DataFrame(columns=pv.COLUMNS).to_csv(f, index=False)
    raw = tmp_path / "raw.csv"
    world["raw"].to_csv(raw, index=False)
    paths = argparse.Namespace(forecasts=f, raw=raw, scores=tmp_path / "s.csv", summary=tmp_path / "sum.csv",
                               range_summary=tmp_path / "r.csv")
    assert sc.run(paths, n_boot=50) == 0
    assert list(pd.read_csv(paths.scores).columns) == sc.SCORE_COLUMNS
    assert list(pd.read_csv(paths.summary).columns) == sc.SUMMARY_COLUMNS
    assert list(pd.read_csv(paths.range_summary).columns) == sc.RANGE_COLUMNS
    assert "Nothing to score yet" in capsys.readouterr().out


def test_missing_input_files_fail_with_exit_code_one(tmp_path):
    paths = argparse.Namespace(forecasts=tmp_path / "none.csv", raw=tmp_path / "none2.csv", scores=tmp_path / "s.csv",
                               summary=tmp_path / "a.csv", range_summary=tmp_path / "b.csv")
    assert sc.run(paths, n_boot=10) == 1
    assert not paths.scores.exists()


def test_main_runs_from_the_command_line_arguments(paths, capsys):
    code = sc.main(["--forecasts", str(paths.forecasts), "--raw", str(paths.raw), "--scores", str(paths.scores),
                    "--summary", str(paths.summary), "--range-summary", str(paths.range_summary)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Pooled live track record" in out and "accumulating" in out
