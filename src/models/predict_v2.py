"""
predict_v2.py

Daily forecast for the v2 universe (50 stocks). For each stock it records, side by side, what each model expects for the
realized volatility over the next 10 and the next 21 trading days, plus the likely price range of the main model.

Input : data/raw/stock_prices_v2.csv        (fresh download, checked by fetch_data_v2.py; several years are enough)
        models/ridge_pool_v2.json           frozen main model and its range calibration
        models/baselines_v2.json            frozen baselines (har, persist, const)
        models/lstm_pool_v2_meta.json, models/lstm_pool_v2_s<k>.keras    frozen challenger (seed ensemble)
Output: data/predictions/forecasts_v2.csv        one row per stock, forecast date, horizon and model (append only)
        data/predictions/pipeline_logs_v2.csv    one row per run

Same rules as predict.py (v1):
  * Frozen inputs. Nothing is fitted here. The frozen files must belong together or the run stops.
  * Live forecasts only. A row is is_live=True only if it is built on a COMPLETED session and issued BEFORE the next session
    opens. Otherwise nothing is written for that stock, the run is logged as not_live and the exit code is 3.
    --allow-backfill writes such rows anyway with is_live=False (development); they are never scored.
  * Append only. A forecast that already exists (same ticker, forecast date, horizon and model) is kept, never replaced.
  * Dates come from the NYSE calendar. target_date is the LAST of the next h sessions.
  * The 60-session LSTM window must be exactly the last 60 NYSE sessions, otherwise the run stops.

Models per stock, day and horizon
  ridge_pool_v2 (MAIN, with the likely range), lstm_pool_v2 (challenger), har, persist, const (baselines).
predicted_logvol is the log of the DAILY realized volatility over the window; predicted_vol_ann_pct = exp(...) * sqrt(252) * 100.
The range is  close * exp(-/+ halfwidth),  halfwidth = q * exp(predicted_logvol) * sqrt(h)  with q frozen in the model file.
It makes no claim about direction.

Exit codes: 0 ok (including "nothing new to add"), 3 not live (stale data or the next session already open), 1 error.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "features"))

import build_features_v2 as bf2          # noqa: E402
import eval_v2 as ev                     # noqa: E402
import freeze_baselines_v2 as fb         # noqa: E402
import freeze_v2 as fz                   # noqa: E402
import train_pool_v2 as tp               # noqa: E402

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "stock_prices_v2.csv"
UNIVERSE_FILE = PROJECT_ROOT / "config" / "universe_v2.json"
MODEL_DIR = PROJECT_ROOT / "models"
PRED_DIR = PROJECT_ROOT / "data" / "predictions"
PRED_FILE = PRED_DIR / "forecasts_v2.csv"
LOG_FILE = PRED_DIR / "pipeline_logs_v2.csv"

TASK_BY_HORIZON = {10: "vol10", 21: "vol21"}
ANNUALIZE = float(np.sqrt(252))
FEATURE_VERSION = "features_v2"
LSTM_COLUMN = {10: 0, 21: 1}          # column of the LSTM output for each horizon (tp.TASKS order: vol10, vol21)

COLUMNS = ["ticker", "forecast_date", "horizon_days", "target_date", "model", "model_version", "feature_version",
           "train_end_date", "is_live", "close_at_forecast", "predicted_logvol", "predicted_vol_ann_pct",
           "range80_halfwidth_log", "range95_halfwidth_log", "range80_low", "range80_high", "range95_low",
           "range95_high", "run_utc"]
KEY = ["ticker", "forecast_date", "horizon_days", "model"]
LOG_COLUMNS = ["run_utc", "status", "forecast_dates", "rows_written", "message"]
TEXT_COLUMNS = {"forecast_date": str, "target_date": str, "train_end_date": str}

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------
# 2. NYSE calendar helpers (same logic as predict.py)
# --------------------------------------------------

def sessions_after(cal, date: pd.Timestamp, n: int) -> pd.DataFrame:
    """The next n NYSE sessions strictly after `date`, with market_open and market_close (UTC)."""
    sched = cal.schedule(start_date=date + pd.Timedelta(days=1), end_date=date + pd.Timedelta(days=60))
    if len(sched) < n:
        raise RuntimeError(f"NYSE calendar returned only {len(sched)} sessions after {date.date()}, need {n}.")
    return sched.iloc[:n]


def latest_completed_session(cal, now: pd.Timestamp) -> pd.Timestamp:
    sched = cal.schedule(start_date=(now - pd.Timedelta(days=10)).tz_localize(None).normalize(),
                         end_date=now.tz_localize(None).normalize())
    done = sched[sched["market_close"] <= now]
    if done.empty:
        raise RuntimeError("Could not find a completed NYSE session in the last 10 days.")
    return done.index[-1]


def check_consecutive_sessions(cal, dates: pd.Series, ticker: str) -> None:
    dates = pd.DatetimeIndex(dates)
    expected = cal.schedule(start_date=dates[0], end_date=dates[-1]).index
    if len(expected) != len(dates) or not (pd.DatetimeIndex(expected) == dates).all():
        missing = sorted(set(expected) - set(dates))
        extra = sorted(set(dates) - set(expected))
        raise RuntimeError(f"{ticker}: the last {len(dates)} rows are not consecutive NYSE sessions "
                           f"(missing {[d.date().isoformat() for d in missing][:5]}, "
                           f"unexpected {[d.date().isoformat() for d in extra][:5]}).")


# --------------------------------------------------
# 3. Frozen files
# --------------------------------------------------

def load_frozen(model_dir: Path) -> dict:
    files = {"ridge": model_dir / "ridge_pool_v2.json", "baselines": model_dir / "baselines_v2.json",
             "lstm": model_dir / "lstm_pool_v2_meta.json"}
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. The v2 models must be trained and frozen first.")
    return {name: json.loads(path.read_text(encoding="utf-8")) for name, path in files.items()}


def check_frozen_files_belong_together(frozen: dict, tickers: list) -> None:
    """The ridge model, the baselines and the LSTM must come from the same features file and the same training period."""
    ridge, base, lstm = frozen["ridge"], frozen["baselines"], frozen["lstm"]
    problems = []
    if ridge.get("features_sha256") != base.get("features_sha256"):
        problems.append("ridge model and baselines were built from different feature files")
    if ridge["train_dates"] != base["train_dates"]:
        problems.append("ridge model and baselines have different training periods")
    if lstm["train_dates"] != ridge["train_dates"]:
        problems.append("the LSTM and the ridge model have different training periods")
    for task in fz.TASKS:
        if ridge["tasks"][task]["features"] != bf2.FEATURE_COLUMNS or ridge["tasks"][task]["features"] != lstm["feature_columns"]:
            problems.append(f"{task}: the model features differ from the feature table or from each other")
        missing = sorted(set(tickers) - set(base["tasks"][task]["tickers"]))
        if missing:
            problems.append(f"{task}: no frozen baseline for {missing[:5]}")
    if lstm["seq_len"] != tp.SEQ_LEN or lstm["tasks"] != tp.TASKS:
        problems.append("the LSTM meta file does not match train_pool_v2.py")
    if problems:
        raise RuntimeError("Frozen v2 files are out of sync: " + "; ".join(problems))


def predict_lstm(windows: np.ndarray, levels: np.ndarray, meta: dict, model_dir: Path) -> np.ndarray:
    """Seed-average the LSTM in standardized space, then add the stock's level back. Returns (n, 2) log-volatilities."""
    import keras
    outputs = []
    for k in range(meta["n_seeds"]):
        path = model_dir / f"{meta['model_version']}_s{k}.keras"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found.")
        model = keras.saving.load_model(path, compile=False)
        outputs.append(model.predict(windows, batch_size=256, verbose=0))
        keras.backend.clear_session()
    return tp.to_log_vol(np.mean(outputs, axis=0), levels, np.array(meta["y_mean"]), np.array(meta["y_std"]))


# --------------------------------------------------
# 4. Output helpers
# --------------------------------------------------

def make_row(**kw) -> dict:
    row = {c: np.nan for c in COLUMNS}
    row.update(kw)
    return row


def merge_and_save(new_rows: pd.DataFrame, pred_file: Path, overwrite: bool) -> int:
    """Append new rows; existing keys are kept unless overwrite. Atomic write. Returns rows added."""
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    if pred_file.exists():
        # round_trip keeps old floats byte for byte when the file is re-saved, so history is never silently rewritten.
        old = pd.read_csv(pred_file, dtype=TEXT_COLUMNS, float_precision="round_trip")
    else:
        old = pd.DataFrame(columns=COLUMNS)

    if overwrite and len(old):
        m = old.merge(new_rows[KEY], on=KEY, how="left", indicator=True)
        old = m[m["_merge"] == "left_only"].drop(columns="_merge")
        to_add = new_rows
    else:
        m = new_rows.merge(old[KEY], on=KEY, how="left", indicator=True)
        to_add = m[m["_merge"] == "left_only"].drop(columns="_merge")

    out = pd.concat([old, to_add], ignore_index=True) if len(old) else to_add.copy()
    out = out.sort_values(["forecast_date", "ticker", "horizon_days", "model"]).reset_index(drop=True)[COLUMNS]
    tmp = pred_file.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, pred_file)
    return len(to_add)


def write_log(log_file: Path, run_utc: str, status: str, forecast_dates: str, rows_written: int, message: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"run_utc": run_utc, "status": status, "forecast_dates": forecast_dates,
                         "rows_written": rows_written, "message": message}])[LOG_COLUMNS]
    row.to_csv(log_file, mode="a", header=not log_file.exists(), index=False)


# --------------------------------------------------
# 5. The run
# --------------------------------------------------

def run(now: pd.Timestamp, args, lstm_fn=predict_lstm):
    cal = mcal.get_calendar("NYSE")
    tickers = bf2.load_universe(args.universe)
    frozen = load_frozen(args.model_dir)
    check_frozen_files_belong_together(frozen, tickers)
    ridge, base, lstm_meta = frozen["ridge"], frozen["baselines"], frozen["lstm"]
    window = lstm_meta["seq_len"]

    if not args.raw.exists():
        raise FileNotFoundError(f"{args.raw} not found. Run fetch_data_v2.py first.")
    raw = pd.read_csv(args.raw, parse_dates=["Date"])
    feat = ev.add_har_components(bf2.build_feature_table(raw, tickers))
    latest_done = latest_completed_session(cal, now)

    # Newest row, the LSTM window, and the dates of each stock.
    live, notes, fdates, newest, windows = [], [], [], [], []
    scaler = {"mean": np.array(lstm_meta["scaler_mean"]), "std": np.array(lstm_meta["scaler_std"])}
    for ticker in tickers:
        g = feat[feat["Ticker"] == ticker]
        if len(g) < window:
            raise RuntimeError(f"{ticker}: only {len(g)} feature rows, need {window}.")
        last = g.iloc[-1]
        fdate = pd.Timestamp(last["Date"])
        fdates.append(f"{ticker}:{fdate.date().isoformat()}")

        win = g.iloc[-window:]
        check_consecutive_sessions(cal, win["Date"], ticker)
        features = win[lstm_meta["feature_columns"]].to_numpy(dtype=np.float64)
        if not np.isfinite(features).all() or not np.isfinite(last[["h1", "h5", "h20", "vol_20"]].to_numpy(dtype=float)).all():
            raise RuntimeError(f"{ticker}: NaN or inf in the latest features.")

        nxt = sessions_after(cal, fdate, max(TASK_BY_HORIZON))
        is_live = bool(fdate <= latest_done and nxt.iloc[0]["market_open"] > now)
        if not is_live:
            if fdate > latest_done:
                why = f"the last bar ({fdate.date()}) belongs to a session that has not closed yet (a partial bar)"
            elif fdate < latest_done:
                why = f"stale data (last bar {fdate.date()}, latest completed session {latest_done.date()})"
            else:
                why = f"the next session {nxt.index[0].date()} has already opened"
            notes.append(f"{ticker}: {why}")
            if not args.allow_backfill:
                continue

        live.append({"ticker": ticker, "fdate": fdate, "is_live": is_live, "sessions": nxt})
        newest.append(g.index[-1])
        windows.append(((features - scaler["mean"]) / scaler["std"]).astype(np.float32))

    forecast_dates = ";".join(fdates)
    if not live:
        return "not_live", "No forecast written. " + " | ".join(notes), 0, forecast_dates, pd.DataFrame()

    rows_df = feat.loc[newest].reset_index(drop=True)
    lstm_out = lstm_fn(np.stack(windows), rows_df[bf2.LEVEL_COLUMN].to_numpy(dtype=np.float64), lstm_meta, args.model_dir)

    run_utc = now.strftime("%Y-%m-%d %H:%M:%S")
    out = []
    for h, task in TASK_BY_HORIZON.items():
        params = ridge["tasks"][task]
        ridge_pred = ev.predict_ridge_last(params, rows_df)
        baselines = fb.predict_baselines(base["tasks"][task], rows_df)
        per_model = {"ridge_pool_v2": (ridge_pred, ridge["model_version"]),
                     "lstm_pool_v2": (lstm_out[:, LSTM_COLUMN[h]], lstm_meta["model_version"]),
                     "har": (baselines["har"].to_numpy(), base["model_version"]),
                     "persist": (baselines["persist"].to_numpy(), base["model_version"]),
                     "const": (baselines["const"].to_numpy(), base["model_version"])}
        for i, item in enumerate(live):
            close = float(rows_df.loc[i, "Close"])
            target_date = item["sessions"].index[h - 1]
            common = dict(ticker=item["ticker"], forecast_date=item["fdate"].date().isoformat(), horizon_days=h,
                          target_date=target_date.date().isoformat(), feature_version=FEATURE_VERSION,
                          train_end_date=ridge["train_dates"][1], is_live=item["is_live"], close_at_forecast=close,
                          run_utc=run_utc)
            for model, (values, version) in per_model.items():
                v = float(values[i])
                row = make_row(**common, model=model, model_version=version, predicted_logvol=v,
                               predicted_vol_ann_pct=float(np.exp(v) * ANNUALIZE * 100))
                if model == "ridge_pool_v2":
                    for level, q in params["range_q"].items():
                        name = f"range{int(round(float(level) * 100))}"
                        half = float(q) * float(fz.move_scale(v, h))
                        row[f"{name}_halfwidth_log"] = half
                        row[f"{name}_low"], row[f"{name}_high"] = close * float(np.exp(-half)), close * float(np.exp(half))
                out.append(row)

    new_rows = pd.DataFrame(out)[COLUMNS]
    added = merge_and_save(new_rows, args.pred_file, args.overwrite)
    if added == 0:
        status, msg = "no_new_rows", "All forecasts for these dates already exist; nothing added."
    elif bool(new_rows["is_live"].all()) and not notes:
        status, msg = "ok", f"{added} forecast rows added."
    elif bool(new_rows["is_live"].all()):
        status, msg = "partial", f"{added} forecast rows added. Skipped: " + " | ".join(notes)
    else:
        status, msg = "backfill", f"{added} rows added with is_live=False. " + " | ".join(notes)
    return status, msg, added, forecast_dates, new_rows


def print_summary(new_rows: pd.DataFrame) -> None:
    if new_rows.empty:
        return
    main = new_rows[new_rows["model"] == "ridge_pool_v2"]
    for h in sorted(main["horizon_days"].unique()):
        t = main[main["horizon_days"] == h].set_index("ticker")
        print(f"\nNext {h} trading days (main model ridge_pool_v2): annualized volatility % and likely price range")
        show = t[["target_date", "close_at_forecast", "predicted_vol_ann_pct", "range80_low", "range80_high",
                  "range95_low", "range95_high"]]
        print(show.round(2).to_string())
    print("\nThe range makes no claim about direction. It says how far the price may typically move.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--now", default=None, help="UTC time to act as 'now', e.g. 2026-12-10T23:30:00Z (for tests)")
    parser.add_argument("--allow-backfill", action="store_true", help="development only: write rows even if not live")
    parser.add_argument("--overwrite", action="store_true", help="development only: replace existing rows with the same key")
    parser.add_argument("--raw", type=Path, default=RAW_FILE)
    parser.add_argument("--universe", type=Path, default=UNIVERSE_FILE)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--pred-file", type=Path, default=PRED_FILE)
    parser.add_argument("--log-file", type=Path, default=LOG_FILE)
    args = parser.parse_args()

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    run_utc = now.strftime("%Y-%m-%d %H:%M:%S")

    try:
        status, msg, added, fdates, new_rows = run(now, args)
    except Exception as exc:
        write_log(args.log_file, run_utc, "error", "", 0, f"{type(exc).__name__}: {exc}")
        log.error("%s: %s", type(exc).__name__, exc)
        sys.exit(1)

    write_log(args.log_file, run_utc, status, fdates, added, msg)
    log.info("status=%s | %s", status, msg)
    print_summary(new_rows)
    if status == "not_live":
        sys.exit(3)


if __name__ == "__main__":
    main()
