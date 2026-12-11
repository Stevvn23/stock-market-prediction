"""
Tests for freeze_baselines_v2.py and predict_v2.py.

The daily run is exercised end to end on synthetic prices that follow the REAL NYSE calendar (holidays included), with the
frozen files built from the same data. The LSTM is replaced by a stand-in in most tests, so they run in the lightweight CI
job; one test with real keras (skipped where keras is missing) checks the LSTM path itself.

What must not break: a forecast is live only if it is built on a completed session and issued before the next one opens;
history is never rewritten; the frozen files must belong together; the numbers in the file are the numbers the frozen
models give.
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import pytest

import build_features_v2 as bf2
import eval_v2 as ev
import fetch_data_v2 as fd
import freeze_baselines_v2 as fb
import freeze_v2 as fz
import predict_v2 as pv
import train_pool_v2 as tp
from test_fetch_v2 import LATEST, make_frame, sessions

NOW = pd.Timestamp("2026-12-10T23:30:00Z")          # Thursday evening, after the close; the next session opens Friday
TICKERS = ["AAA", "BBB"]
N_SESSIONS = 1300


def has_keras() -> bool:
    return hasattr(sys.modules.get("keras"), "Sequential")


needs_keras = pytest.mark.skipif(not has_keras(), reason="keras is not installed")


def raw_prices(days=None, tickers=("AAA", "BBB", "SPY")) -> pd.DataFrame:
    days = days if days is not None else sessions(N_SESSIONS)
    parts = []
    for i, t in enumerate(tickers):
        f = make_frame(days, seed=10 + i, vol=0.010 + 0.012 * i)
        f["Ticker"] = t
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    out["Date"] = pd.to_datetime(out["Date"])
    return out


@pytest.fixture(scope="module")
def world():
    raw = raw_prices()
    df = fz.add_realized_returns(bf2.build_dataset(raw, TICKERS))
    train_dates = df.loc[df["split"] == "train", "Date"]
    dates = [str(train_dates.min().date()), str(train_dates.max().date())]
    ridge = fz.freeze(df)
    ridge.update({"features_sha256": "a" * 64, "train_dates": dates})
    baselines = fb.freeze_baselines(df)
    baselines.update({"features_sha256": "a" * 64, "train_dates": dates})
    cols = bf2.FEATURE_COLUMNS
    scaler = tp.fit_scaler(df, cols)
    meta = {"model_version": "lstm_pool_v2", "n_seeds": 2, "seq_len": tp.SEQ_LEN, "tasks": tp.TASKS,
            "feature_columns": cols, "scaler_mean": scaler["mean"].tolist(), "scaler_std": scaler["std"].tolist(),
            "y_mean": [0.0, 0.0], "y_std": [1.0, 1.0], "train_dates": dates}
    return {"raw": raw, "df": df, "ridge": ridge, "baselines": baselines, "meta": meta}


class FakeLstm:
    """Stands in for the keras ensemble: the stock's own level plus a fixed shift per horizon."""

    def __init__(self):
        self.calls = []

    def __call__(self, windows, levels, meta, model_dir):
        self.calls.append(windows.shape)
        return levels[:, None] + np.array([0.01, 0.02])


@pytest.fixture
def work(world, tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "ridge_pool_v2.json").write_text(json.dumps(world["ridge"]), encoding="utf-8")
    (model_dir / "baselines_v2.json").write_text(json.dumps(world["baselines"]), encoding="utf-8")
    (model_dir / "lstm_pool_v2_meta.json").write_text(json.dumps(world["meta"]), encoding="utf-8")
    raw_file = tmp_path / "stock_prices_v2.csv"
    world["raw"].to_csv(raw_file, index=False)
    universe = tmp_path / "universe_v2.json"
    universe.write_text(json.dumps({"stocks": [{"ticker": t, "name": t, "sector": "x"} for t in TICKERS],
                                    "references": [{"ticker": "SPY", "name": "SPY", "type": "index_etf"}]}), encoding="utf-8")
    args = argparse.Namespace(raw=raw_file, universe=universe, model_dir=model_dir, pred_file=tmp_path / "out" / "f.csv",
                              log_file=tmp_path / "out" / "log.csv", allow_backfill=False, overwrite=False)
    return args


def run(args, now=NOW, lstm=None):
    return pv.run(now, args, lstm_fn=lstm or FakeLstm())


def saved(args) -> pd.DataFrame:
    return pd.read_csv(args.pred_file, dtype=pv.TEXT_COLUMNS)


# --------------------------------------------------
# 1. The frozen baselines
# --------------------------------------------------

def test_frozen_baselines_reproduce_the_evaluated_baselines(world):
    df = ev.add_har_components(world["df"])
    for task in fb.TASKS:
        y_col = ev.TASKS[task][0]
        evaluated = ev.vol_baselines(df, y_col)
        rows = df.loc[evaluated.index]
        frozen = fb.predict_baselines(world["baselines"]["tasks"][task], rows)
        ready = rows[fb.HAR_COLUMNS].notna().all(axis=1)       # the first 19 sessions of a stock have no 20-day volatility yet
        assert ready.mean() > 0.97
        for model in ["const_pool", "const", "persist", "har"]:
            np.testing.assert_allclose(frozen.loc[ready, model], evaluated.loc[ready, model], atol=1e-9,
                                       err_msg=f"{task} {model}")


def test_baselines_do_not_see_validation_or_test_targets(world):
    altered = world["df"].copy()
    altered.loc[altered["split"] != "train", ["target_logvol10", "target_logvol21"]] += 2.0
    assert fb.freeze_baselines(altered)["tasks"] == world["baselines"]["tasks"]


def test_a_stock_without_a_frozen_baseline_is_an_error(world):
    rows = ev.add_har_components(world["df"]).tail(3).copy()
    rows["Ticker"] = "ZZZ"
    with pytest.raises(KeyError, match="ZZZ"):
        fb.predict_baselines(world["baselines"]["tasks"]["vol10"], rows)


def test_baselines_file_is_written_once(world, tmp_path, monkeypatch):
    features = tmp_path / "features_v2.csv"
    world["df"].drop(columns=["target_realret10", "target_realret21"]).to_csv(features, index=False)
    out = tmp_path / "baselines_v2.json"
    monkeypatch.setattr("sys.argv", ["freeze_baselines_v2.py", "--features", str(features), "--model-file", str(out)])
    fb.main()
    first = out.read_text(encoding="utf-8")
    assert json.loads(first)["model_version"] == "baselines_v2" and len(json.loads(first)["features_sha256"]) == 64
    with pytest.raises(SystemExit, match="already exists"):
        fb.main()
    assert out.read_text(encoding="utf-8") == first


# --------------------------------------------------
# 2. A normal daily run
# --------------------------------------------------

def test_a_normal_run_writes_every_model_for_every_stock_and_horizon(work):
    lstm = FakeLstm()
    status, msg, added, fdates, new_rows = run(work, lstm=lstm)
    assert status == "ok" and added == 20 == len(new_rows)               # 2 stocks x 2 horizons x 5 models
    df = saved(work)
    assert set(df["model"]) == {"ridge_pool_v2", "lstm_pool_v2", "har", "persist", "const"}
    assert set(df["horizon_days"]) == {10, 21} and set(df["forecast_date"]) == {LATEST.isoformat()}
    assert df["is_live"].all() and not df.duplicated(pv.KEY).any()
    assert lstm.calls == [(2, 60, 16)]


def test_target_date_is_the_last_of_the_next_h_sessions(work):
    run(work)
    df = saved(work)
    upcoming = fd.nyse_sessions(pd.Timestamp(LATEST) + pd.Timedelta(days=1), pd.Timestamp(LATEST) + pd.Timedelta(days=60))
    for h in (10, 21):
        assert set(df.loc[df["horizon_days"] == h, "target_date"]) == {upcoming[h - 1].isoformat()}


def test_the_ridge_forecast_is_what_the_frozen_model_gives(work, world):
    run(work)
    df = saved(work)
    latest = bf2.build_feature_table(world["raw"], TICKERS).groupby("Ticker").tail(1).reset_index(drop=True)
    for h, task in pv.TASK_BY_HORIZON.items():
        expected = ev.predict_ridge_last(world["ridge"]["tasks"][task], latest)
        got = df[(df["model"] == "ridge_pool_v2") & (df["horizon_days"] == h)].set_index("ticker").loc[TICKERS, "predicted_logvol"]
        np.testing.assert_allclose(got.to_numpy(), expected, atol=1e-9)


def test_har_and_persist_match_an_independent_calculation_from_raw_prices(work, world):
    run(work)
    df = saved(work)
    for ticker in TICKERS:
        close = world["raw"][world["raw"]["Ticker"] == ticker].sort_values("Date")["Close"].to_numpy()
        r = np.diff(np.log(close))
        h = [0.5 * np.log(r[-1] ** 2 + 1e-6), 0.5 * np.log(np.mean(r[-5:] ** 2) + 1e-8),
             0.5 * np.log(np.mean(r[-20:] ** 2) + 1e-8)]
        vol20 = pd.Series(r).rolling(20).std().iloc[-1]
        for h_days, task in pv.TASK_BY_HORIZON.items():
            p = world["baselines"]["tasks"][task]["tickers"][ticker]
            rows = df[(df["ticker"] == ticker) & (df["horizon_days"] == h_days)].set_index("model")
            assert rows.loc["har", "predicted_logvol"] == pytest.approx(p["har_intercept"] + np.dot(p["har_coef"], h), abs=1e-9)
            assert rows.loc["persist", "predicted_logvol"] == pytest.approx(np.log(vol20) + p["persist_offset"], abs=1e-9)
            assert rows.loc["const", "predicted_logvol"] == pytest.approx(p["const"], abs=1e-12)


def test_the_range_belongs_to_the_main_model_only_and_follows_the_formula(work, world):
    run(work)
    df = saved(work)
    others = df[df["model"] != "ridge_pool_v2"]
    assert others[["range80_low", "range95_high", "range80_halfwidth_log"]].isna().all().all()
    main = df[df["model"] == "ridge_pool_v2"]
    assert main[pv.COLUMNS[12:18]].notna().all().all()
    assert (main["range95_low"] < main["range80_low"]).all() and (main["range95_high"] > main["range80_high"]).all()
    assert (main["range80_low"] < main["close_at_forecast"]).all() and (main["close_at_forecast"] < main["range80_high"]).all()
    for _, row in main.iterrows():
        q = world["ridge"]["tasks"][pv.TASK_BY_HORIZON[row["horizon_days"]]]["range_q"]["0.8"]
        half = q * np.exp(row["predicted_logvol"]) * np.sqrt(row["horizon_days"])
        assert row["range80_halfwidth_log"] == pytest.approx(half)
        assert row["range80_high"] == pytest.approx(row["close_at_forecast"] * np.exp(half))
    wide = main[main["horizon_days"] == 21]["range80_halfwidth_log"].to_numpy()
    narrow = main[main["horizon_days"] == 10]["range80_halfwidth_log"].to_numpy()
    assert (wide > narrow).all()


def test_lstm_outputs_go_to_the_right_horizons(work, world):
    """The stand-in adds +0.01 for the first output (10 days) and +0.02 for the second (21 days) to each stock's level."""
    run(work)
    df = saved(work)
    levels = bf2.build_feature_table(world["raw"], TICKERS).groupby("Ticker").tail(1).set_index("Ticker")["logvol_63"]
    for h, shift in ((10, 0.01), (21, 0.02)):
        got = df[(df["model"] == "lstm_pool_v2") & (df["horizon_days"] == h)].set_index("ticker")["predicted_logvol"]
        np.testing.assert_allclose((got - levels.loc[got.index]).to_numpy(), shift, atol=1e-9)


def test_the_latest_features_do_not_depend_on_how_much_history_was_downloaded(world):
    """The daily job downloads a few years, the frozen models were built on ten. The newest rows must be the same."""
    raw = world["raw"]
    full = bf2.build_feature_table(raw, TICKERS).groupby("Ticker").tail(60)
    short_raw = raw.sort_values(["Ticker", "Date"]).groupby("Ticker").tail(500)
    short = bf2.build_feature_table(short_raw, TICKERS).groupby("Ticker").tail(60)
    cols = bf2.FEATURE_COLUMNS
    pd.testing.assert_frame_equal(full[["Ticker", "Date"] + cols].reset_index(drop=True),
                                  short[["Ticker", "Date"] + cols].reset_index(drop=True), rtol=1e-9, atol=1e-12)


def test_annualized_volatility_is_exp_logvol_times_sqrt_252(work):
    run(work)
    df = saved(work)
    np.testing.assert_allclose(df["predicted_vol_ann_pct"], np.exp(df["predicted_logvol"]) * np.sqrt(252) * 100, rtol=1e-9)


# --------------------------------------------------
# 3. History is never rewritten
# --------------------------------------------------

def test_a_second_run_adds_nothing_and_leaves_the_file_byte_for_byte_unchanged(work):
    run(work)
    before = work.pred_file.read_bytes()
    status, _, added, _, _ = run(work)
    assert status == "no_new_rows" and added == 0
    assert work.pred_file.read_bytes() == before


def test_a_changed_forecast_never_replaces_an_old_one(work):
    run(work)
    before = work.pred_file.read_bytes()

    class Different(FakeLstm):
        def __call__(self, windows, levels, meta, model_dir):
            return levels[:, None] + np.array([5.0, 5.0])

    status, _, added, _, _ = run(work, lstm=Different())
    assert status == "no_new_rows" and added == 0
    assert work.pred_file.read_bytes() == before


def test_overwrite_exists_for_development_only(work):
    run(work)
    work.overwrite = True

    class Different(FakeLstm):
        def __call__(self, windows, levels, meta, model_dir):
            return levels[:, None] + np.array([5.0, 5.0])

    status, _, added, _, _ = run(work, lstm=Different())
    got = saved(work)
    assert added == 20 and len(got) == 20
    assert got[got["model"] == "lstm_pool_v2"]["predicted_logvol"].gt(-3).all()


def test_old_rows_survive_when_a_new_day_is_added(work, world, tmp_path):
    run(work)
    first = saved(work)
    days = sessions(N_SESSIONS + 1, end=pd.Timestamp("2026-12-11").date())
    longer = raw_prices(days)
    longer_file = tmp_path / "longer.csv"
    longer.to_csv(longer_file, index=False)
    work.raw = longer_file
    status, _, added, _, _ = run(work, now=pd.Timestamp("2026-12-11T23:30:00Z"))
    both = saved(work)
    assert status == "ok" and added == 20 and len(both) == 40
    first_again = both[both["forecast_date"] == LATEST.isoformat()].reset_index(drop=True)
    pd.testing.assert_frame_equal(first.sort_values(pv.KEY).reset_index(drop=True),
                                  first_again.sort_values(pv.KEY).reset_index(drop=True))


# --------------------------------------------------
# 4. What is not live
# --------------------------------------------------

def test_after_the_next_session_has_opened_nothing_is_written(work):
    status, msg, added, _, _ = run(work, now=pd.Timestamp("2026-12-11T15:00:00Z"))
    assert status == "not_live" and added == 0 and "already opened" in msg
    assert not work.pred_file.exists()


def test_stale_data_is_not_live(work):
    status, msg, added, _, _ = run(work, now=pd.Timestamp("2026-12-12T01:00:00Z"))      # Friday's session is complete
    assert status == "not_live" and "stale" in msg and added == 0
    assert not work.pred_file.exists()


def test_a_partial_bar_is_not_live(work, world, tmp_path):
    days = sessions(N_SESSIONS + 1, end=pd.Timestamp("2026-12-11").date())
    raw_file = tmp_path / "partial.csv"
    raw_prices(days).to_csv(raw_file, index=False)
    work.raw = raw_file
    status, msg, added, _, _ = run(work, now=pd.Timestamp("2026-12-11T15:00:00Z"))      # Friday's session is still open
    assert status == "not_live" and "partial bar" in msg and added == 0


def test_backfill_rows_are_marked_not_live(work):
    work.allow_backfill = True
    status, msg, added, _, _ = run(work, now=pd.Timestamp("2026-12-12T01:00:00Z"))
    assert status == "backfill" and added == 20
    assert not saved(work)["is_live"].any()


# --------------------------------------------------
# 5. Things that must stop the run
# --------------------------------------------------

def test_a_hole_in_the_last_60_sessions_stops_the_run(work, world):
    raw = world["raw"]
    hole = raw["Date"] == raw[raw["Ticker"] == "AAA"]["Date"].iloc[-30]
    broken = raw[~(hole & (raw["Ticker"] == "AAA"))]
    broken.to_csv(work.raw, index=False)
    with pytest.raises(RuntimeError, match="consecutive NYSE sessions"):
        run(work)
    assert not work.pred_file.exists()


def test_frozen_files_from_different_runs_are_refused(work, world):
    baselines = json.loads(json.dumps(world["baselines"]))
    baselines["features_sha256"] = "b" * 64
    (work.model_dir / "baselines_v2.json").write_text(json.dumps(baselines), encoding="utf-8")
    with pytest.raises(RuntimeError, match="out of sync.*different feature files"):
        run(work)


def test_a_stock_without_frozen_baselines_is_refused(work, world):
    work.universe.write_text(json.dumps({"stocks": [{"ticker": t, "name": t, "sector": "x"} for t in TICKERS + ["CCC"]],
                                         "references": [{"ticker": "SPY"}]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="CCC"):
        run(work)


def test_changed_lstm_features_are_refused(work, world):
    meta = dict(world["meta"], feature_columns=list(reversed(world["meta"]["feature_columns"])))
    (work.model_dir / "lstm_pool_v2_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="out of sync"):
        run(work)


def test_missing_frozen_file_and_missing_prices_are_clear_errors(work):
    (work.model_dir / "ridge_pool_v2.json").unlink()
    with pytest.raises(FileNotFoundError, match="ridge_pool_v2.json"):
        run(work)


def test_main_logs_every_run_and_exits_with_the_right_code(work, monkeypatch):
    base = ["predict_v2.py", "--raw", str(work.raw), "--universe", str(work.universe), "--model-dir", str(work.model_dir),
            "--pred-file", str(work.pred_file), "--log-file", str(work.log_file)]
    # Real main() with the stand-in LSTM: ok, then not live (exit 3), then an error (exit 1).
    original_run = pv.run

    def with_fake(now, args, lstm_fn=None):
        return original_run(now, args, lstm_fn=FakeLstm())

    monkeypatch.setattr(pv, "run", with_fake)
    monkeypatch.setattr("sys.argv", base + ["--now", "2026-12-10T23:30:00Z"])
    pv.main()
    monkeypatch.setattr("sys.argv", base + ["--now", "2026-12-11T15:00:00Z"])
    with pytest.raises(SystemExit) as stale:
        pv.main()
    assert stale.value.code == 3
    work.raw.unlink()
    monkeypatch.setattr("sys.argv", base + ["--now", "2026-12-10T23:30:00Z"])
    with pytest.raises(SystemExit) as failed:
        pv.main()
    assert failed.value.code == 1
    log = pd.read_csv(work.log_file)
    assert list(log["status"]) == ["ok", "not_live", "error"] and list(log.columns) == pv.LOG_COLUMNS


def test_the_printed_summary_does_not_crash(work, capsys):
    _, _, _, _, new_rows = run(work)
    pv.print_summary(new_rows)
    out = capsys.readouterr().out
    assert "ridge_pool_v2" in out and "no claim about direction" in out


# --------------------------------------------------
# 6. The real LSTM path (needs keras)
# --------------------------------------------------

@needs_keras
def test_the_lstm_rows_equal_an_independent_run_of_the_saved_models(work, world, tmp_path, monkeypatch):
    import keras
    features = tmp_path / "features_v2.csv"
    world["df"].to_csv(features, index=False)
    monkeypatch.setattr("sys.argv", ["train_pool_v2.py", "--features", str(features), "--model-dir", str(work.model_dir),
                                     "--pred-dir", str(tmp_path / "pred"), "--seeds", "2", "--epochs", "2",
                                     "--units", "8", "--n-boot", "20"])
    tp.main()
    meta = json.loads((work.model_dir / "lstm_pool_v2_meta.json").read_text(encoding="utf-8"))
    ridge = dict(world["ridge"], train_dates=meta["train_dates"])
    baselines = dict(world["baselines"], train_dates=meta["train_dates"])
    (work.model_dir / "ridge_pool_v2.json").write_text(json.dumps(ridge), encoding="utf-8")
    (work.model_dir / "baselines_v2.json").write_text(json.dumps(baselines), encoding="utf-8")

    pv.run(NOW, work)                                                  # default LSTM function: the real keras models
    df = saved(work)

    scaler = {"mean": np.array(meta["scaler_mean"]), "std": np.array(meta["scaler_std"])}
    x, idx = tp.make_windows(world["df"], meta["feature_columns"], scaler, ["inference"])
    out = np.mean([keras.saving.load_model(work.model_dir / f"lstm_pool_v2_s{k}.keras", compile=False).predict(x, verbose=0)
                   for k in range(meta["n_seeds"])], axis=0)
    expected = tp.to_log_vol(out, world["df"].loc[idx, "logvol_63"].to_numpy(), np.array(meta["y_mean"]), np.array(meta["y_std"]))
    tickers = world["df"].loc[idx, "Ticker"].tolist()
    for col, h in enumerate((10, 21)):
        got = df[(df["model"] == "lstm_pool_v2") & (df["horizon_days"] == h)].set_index("ticker").loc[tickers, "predicted_logvol"]
        np.testing.assert_allclose(got.to_numpy(), expected[:, col], atol=1e-4)
