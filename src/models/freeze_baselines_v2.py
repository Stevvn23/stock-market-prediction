"""
freeze_baselines_v2.py

Phase 2: freeze the numbers of the baselines that run next to ridge_pool_v2 in the live record, so they can be used
every day without refitting anything.

Input : data/processed/features_v2.csv
Output: models/baselines_v2.json

For each task (vol10, vol21) and each stock, fitted on the TRAIN split only, exactly as in eval_v2.vol_baselines:
  const      : the stock's average training log-volatility
  persist    : log(vol_20) + the stock's average training gap, "volatility stays as it was"
  har        : intercept + coefficients on the last 1 / 5 / 20 day log-volatilities
plus const_pool, one training average for all stocks.

Like the other frozen files, it is written once. It refuses to overwrite an existing file unless --force is given.
"""

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import eval_v2 as ev

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "features_v2.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "baselines_v2.json"
MODEL_VERSION = "baselines_v2"
TASKS = ["vol10", "vol21"]
HAR_COLUMNS = ["h1", "h5", "h20"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def freeze_baselines(df: pd.DataFrame) -> dict:
    """The baseline numbers for every task and stock. `df` is the features_v2 table (with splits)."""
    df = ev.add_har_components(df)
    train_all = df[df["split"] == "train"]
    out = {"model_version": MODEL_VERSION, "tasks": {}}
    for task in TASKS:
        y_col = ev.TASKS[task][0]
        tickers = {}
        for ticker, g in train_all.groupby("Ticker"):
            log_vol20 = np.log(g["vol_20"])
            ok = g.dropna(subset=HAR_COLUMNS)
            har = LinearRegression().fit(ok[HAR_COLUMNS], ok[y_col])
            tickers[ticker] = {
                "const": float(g[y_col].mean()),
                "persist_offset": float((g[y_col] - log_vol20).mean()),
                "har_intercept": float(har.intercept_),
                "har_coef": [float(c) for c in har.coef_],
            }
        out["tasks"][task] = {"y_column": y_col, "const_pool": float(train_all[y_col].mean()), "tickers": tickers}
    return out


def predict_baselines(params: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """
    Forecast of the log volatility by every baseline for each row. `rows` needs Ticker, vol_20 and h1 / h5 / h20.
    A stock that was not in the training data cannot get a forecast and raises an error.
    """
    unknown = sorted(set(rows["Ticker"]) - set(params["tickers"]))
    if unknown:
        raise KeyError(f"No frozen baseline for: {unknown}")
    p = rows["Ticker"].map(params["tickers"])
    coef = np.array([entry["har_coef"] for entry in p])
    h = rows[HAR_COLUMNS].to_numpy(dtype=np.float64)
    return pd.DataFrame({
        "const_pool": params["const_pool"],
        "const": [entry["const"] for entry in p],
        "persist": np.log(rows["vol_20"].to_numpy(dtype=np.float64)) + np.array([e["persist_offset"] for e in p]),
        "har": np.array([e["har_intercept"] for e in p]) + (coef * h).sum(axis=1),
    }, index=rows.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the v2 baseline numbers.")
    parser.add_argument("--features", type=Path, default=FEATURES_FILE)
    parser.add_argument("--model-file", type=Path, default=MODEL_FILE)
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen file (a NEW model version)")
    args = parser.parse_args()

    if args.model_file.exists() and not args.force:
        raise SystemExit(f"{args.model_file} already exists. Frozen files are written once; use --force only for a "
                         "new model version.")
    if not args.features.exists():
        raise FileNotFoundError(f"{args.features} not found. Run build_features_v2.py first.")

    df = pd.read_csv(args.features, parse_dates=["Date", "target_date10", "target_date21"])
    model = freeze_baselines(df)
    digest = hashlib.sha256(args.features.read_bytes()).hexdigest()
    train_dates = df.loc[df["split"] == "train", "Date"]
    model.update({"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "features_sha256": digest,
                  "train_dates": [str(train_dates.min().date()), str(train_dates.max().date())]})

    args.model_file.parent.mkdir(parents=True, exist_ok=True)
    args.model_file.write_text(json.dumps(model, indent=2), encoding="utf-8")
    log.info("Saved %s (%d stocks per task).", args.model_file, len(model["tasks"][TASKS[0]]["tickers"]))


if __name__ == "__main__":
    main()
