"""
check_predict_v2.py

A one-time check of the daily path on real data. predict_v2.py rebuilds the features from raw prices and applies the frozen
models. This script recomputes the same forecasts a second, independent way, from the features_v2.csv that the models were
frozen on (its "inference" rows), and compares them with a forecast file written by predict_v2.py.

Use it with a replay run, which writes to a throw-away file and never touches the real record:

  python src/models/predict_v2.py --now 2026-12-09T23:30:00Z --pred-file results/dry_forecasts_v2.csv --log-file results/dry_log_v2.csv
  python scripts/check_predict_v2.py results/dry_forecasts_v2.csv

(--now must be the evening of the last session in data/raw/stock_prices_v2.csv, and features_v2.csv must be built from the
same raw file.) Prints the largest difference per model. Differences should be around 1e-6 or smaller.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "features"))

import eval_v2 as ev                      # noqa: E402
import freeze_baselines_v2 as fb          # noqa: E402
import predict_v2 as pv                   # noqa: E402
import train_pool_v2 as tp                # noqa: E402

TOLERANCE = 1e-4


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    forecasts = pd.read_csv(sys.argv[1], dtype=pv.TEXT_COLUMNS)
    features = pd.read_csv(ROOT / "data" / "processed" / "features_v2.csv", parse_dates=["Date", "target_date10", "target_date21"])
    features = features.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    frozen = pv.load_frozen(ROOT / "models")

    inference = ev.add_har_components(features)
    rows = inference[inference["split"] == "inference"].reset_index(drop=True)
    day = rows["Date"].max().date().isoformat()
    got = forecasts[forecasts["forecast_date"] == day]
    if got.empty:
        print(f"The forecast file has no rows for {day}. Run predict_v2.py with --now set to that evening.")
        return 2

    meta = frozen["lstm"]
    scaler = {"mean": np.array(meta["scaler_mean"]), "std": np.array(meta["scaler_std"])}
    x, idx = tp.make_windows(features, meta["feature_columns"], scaler, ["inference"])
    lstm = pv.predict_lstm(x, features.loc[idx, "logvol_63"].to_numpy(dtype=float), meta, ROOT / "models")
    lstm_rows = features.loc[idx, "Ticker"].tolist()

    worst = {}
    for h, task in pv.TASK_BY_HORIZON.items():
        expected = {"ridge_pool_v2": pd.Series(ev.predict_ridge_last(frozen["ridge"]["tasks"][task], rows), index=rows["Ticker"])}
        base = fb.predict_baselines(frozen["baselines"]["tasks"][task], rows)
        for model in ("har", "persist", "const"):
            expected[model] = pd.Series(base[model].to_numpy(), index=rows["Ticker"])
        expected["lstm_pool_v2"] = pd.Series(lstm[:, pv.LSTM_COLUMN[h]], index=lstm_rows)
        for model, series in expected.items():
            actual = got[(got["horizon_days"] == h) & (got["model"] == model)].set_index("ticker")["predicted_logvol"]
            missing = set(series.index) - set(actual.index)
            if missing:
                print(f"{model} {h}d: {len(missing)} stock(s) missing in the forecast file")
                return 1
            diff = float((actual.loc[series.index] - series).abs().max())
            worst[(model, h)] = diff

    print(f"Forecast date {day}: largest absolute difference in predicted log-volatility, per model and horizon")
    for (model, h), diff in worst.items():
        print(f"  {model:14s} {h:2d} days  {diff:.2e}")
    ok = max(worst.values()) < TOLERANCE
    print("OK: the daily path reproduces the frozen models." if ok else "NOT OK: the daily path differs from the frozen models.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
