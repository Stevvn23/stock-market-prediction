"""
eval_v2.py

Phase 2: the baselines that lstm_pool_v2 has to beat, and an evaluation that does not fool itself.

Input : data/processed/features_v2.csv       (from build_features_v2.py)
Output: data/predictions/baseline_v2_metrics.csv

Targets (all from build_features_v2.py):
  target_logvol10, target_logvol21 : log of the realized volatility over the NEXT 10 / 21 sessions
  target_ret21                     : the 21-day log return. A CONTROL, not a selling point: the 1-day return showed no
                                     edge, and nothing here suggests the 21-day return will be different.

Baselines for volatility (per ticker, fitted on the TRAIN split only, tickers never mixed, except ridge_last):
  const_pool : one number for all stocks, the average training log-volatility.
  const      : each stock's own training average.
  persist    : log(trailing 20-day volatility) + the stock's average training gap. "Volatility stays as it was."
  har        : OLS on three trailing log-volatilities: last 1, 5 and 20 days. The standard serious benchmark.
  ridge_last : ONE pooled Ridge model on the same inputs the LSTM gets, but only the LAST day, predicting the change
               from the stock's own 63-day level. If the LSTM cannot beat this, the sequence adds nothing and the
               gain (if any) comes from the extra inputs (market features, volatility level).
Baselines for the 21-day return: zero ("no change") and the stock's training average.
Nothing is tuned on TEST. Ridge's alpha is chosen on VALIDATION.

How the numbers are judged (this is the point of the module):
  * Same-day stocks are correlated, so the evaluation unit is the DATE: for each date, the loss is averaged over the
    stocks, and 50 stocks are never counted as 50 independent samples.
  * The targets look 10 / 21 sessions ahead, so neighbouring dates share most of their outcome. Confidence intervals come
    from a moving BLOCK bootstrap over dates with blocks as long as the horizon.
  * rmse_vs_ref is the RMSE ratio to the reference model (har for volatility, zero for the return). Below 1.0 = better.
    If the interval contains 1.0, the data cannot tell the model from the reference.
  * independent_windows = dates / horizon. It is the honest sample size and it is small.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from build_sequences import select_feature_columns

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "features_v2.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "predictions" / "baseline_v2_metrics.csv"

TASKS = {                       # task name -> (target column, horizon in sessions, reference model)
    "vol10": ("target_logvol10", 10, "har"),
    "vol21": ("target_logvol21", 21, "har"),
    "ret21": ("target_ret21", 21, "zero"),
}
EVAL_SPLITS = ["val", "test"]
LEVEL_COLUMN = "logvol_63"
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
SQ_FLOOR = 1e-6                 # same floor as baseline_vol.py: one near-zero day cannot give -inf
N_BOOT = 2000

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------
# 2. Baseline inputs (trailing only)
# --------------------------------------------------

def add_har_components(df: pd.DataFrame) -> pd.DataFrame:
    """h1 / h5 / h20: log volatility over the last 1 / 5 / 20 sessions. Every value at date t uses returns up to t only."""
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    sq = df["ret_1"] ** 2
    by = sq.groupby(df["Ticker"])
    df["h1"] = 0.5 * np.log(sq + SQ_FLOOR)
    df["h5"] = 0.5 * np.log(by.transform(lambda s: s.rolling(5).mean()) + 1e-8)
    df["h20"] = 0.5 * np.log(by.transform(lambda s: s.rolling(20).mean()) + 1e-8)
    return df


# --------------------------------------------------
# 3. Baseline predictions
# --------------------------------------------------

def ridge_features(columns) -> list:
    """The inputs of ridge_last: every feature the LSTM gets (not the HAR helper columns)."""
    return [c for c in select_feature_columns(columns) if c not in ("h1", "h5", "h20")]


def fit_ridge_last(df: pd.DataFrame, y_col: str) -> dict:
    """
    The pooled ridge model as plain numbers, so it can be frozen to a JSON file.
    Scaling and coefficients are fitted on TRAIN; alpha is chosen on VALIDATION. Test is never read.
    """
    rows = df[df["split"].isin(["train", "val"])]
    features = ridge_features(df.columns)
    train, val = rows[rows["split"] == "train"], rows[rows["split"] == "val"]
    scaler = StandardScaler().fit(train[features])
    x_train, x_val = scaler.transform(train[features]), scaler.transform(val[features])
    rel_train = (train[y_col] - train[LEVEL_COLUMN]).to_numpy()
    rel_val = (val[y_col] - val[LEVEL_COLUMN]).to_numpy()

    best_alpha, best = None, np.inf
    for alpha in RIDGE_ALPHAS:
        err = np.mean((Ridge(alpha=alpha).fit(x_train, rel_train).predict(x_val) - rel_val) ** 2)
        if err < best:
            best_alpha, best = alpha, err
    ridge = Ridge(alpha=best_alpha).fit(x_train, rel_train)
    return {"y_column": y_col, "level_column": LEVEL_COLUMN, "features": features, "alpha": best_alpha,
            "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
            "coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_)}


def predict_ridge_last(params: dict, rows: pd.DataFrame) -> np.ndarray:
    """Forecast of the log volatility: the stock's own level plus the predicted change."""
    x = (rows[params["features"]].to_numpy(dtype=np.float64) - np.array(params["scaler_mean"])) \
        / np.array(params["scaler_scale"])
    return rows[params["level_column"]].to_numpy(dtype=np.float64) + x @ np.array(params["coef"]) + params["intercept"]


def vol_baselines(df: pd.DataFrame, y_col: str) -> pd.DataFrame:
    """Predictions of every volatility baseline for all rows of train / val / test, fitted on train only."""
    rows = df[df["split"].isin(["train", "val", "test"])]
    preds = pd.DataFrame(index=rows.index, columns=["const_pool", "const", "persist", "har", "ridge_last"], dtype=float)

    train = rows[rows["split"] == "train"]
    preds["const_pool"] = float(train[y_col].mean())

    log_vol20 = np.log(rows["vol_20"])
    for ticker, g in rows.groupby("Ticker"):
        tr = g[g["split"] == "train"]
        preds.loc[g.index, "const"] = tr[y_col].mean()
        preds.loc[g.index, "persist"] = log_vol20[g.index] + float((tr[y_col] - log_vol20[tr.index]).mean())
        tr_ok = tr.dropna(subset=["h1", "h5", "h20"])                  # the first 19 sessions have no h20
        har = LinearRegression().fit(tr_ok[["h1", "h5", "h20"]], tr_ok[y_col])
        ok = g[["h1", "h5", "h20"]].notna().all(axis=1)
        preds.loc[g.index[ok], "har"] = har.predict(g.loc[ok, ["h1", "h5", "h20"]])
        preds.loc[g.index[~ok], "har"] = tr[y_col].mean()              # only warm-up rows, all inside train

    # One pooled model: last-day features -> change from the stock's own volatility level.
    preds["ridge_last"] = predict_ridge_last(fit_ridge_last(df, y_col), rows)
    return preds


def return_baselines(df: pd.DataFrame, y_col: str) -> pd.DataFrame:
    rows = df[df["split"].isin(["train", "val", "test"])]
    train = rows[rows["split"] == "train"]
    mean = train.groupby("Ticker")[y_col].mean()
    return pd.DataFrame({"zero": 0.0, "train_mean": rows["Ticker"].map(mean)}, index=rows.index)


# --------------------------------------------------
# 4. Date-clustered evaluation
# --------------------------------------------------

def block_bootstrap_ratio(num: np.ndarray, den: np.ndarray, block: int, n_boot: int = N_BOOT, seed: int = 0):
    """
    mean(num) / mean(den) and a 95% interval from a moving block bootstrap.
    `num` and `den` are per-date losses in date order. Blocks keep neighbouring dates together, because
    neighbouring dates share most of their outcome.
    """
    n = len(num)
    b = max(1, min(block, n))
    n_blocks = -(-n // b)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - b + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)).reshape(n_boot, -1)[:, :n]
    ratios = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def block_bootstrap_mean(values: np.ndarray, block: int, n_boot: int = N_BOOT, seed: int = 0):
    """mean(values) and a 95% moving-block-bootstrap interval. `values` are per-date numbers in date order."""
    n = len(values)
    b = max(1, min(block, n))
    n_blocks = -(-n // b)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - b + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)).reshape(n_boot, -1)[:, :n]
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def evaluate(df: pd.DataFrame, preds: pd.DataFrame, y_col: str, split: str, horizon: int, ref: str,
             n_boot: int = N_BOOT) -> pd.DataFrame:
    sub = df.loc[df["split"] == split]
    y = sub[y_col]
    dates = sub["Date"]
    ref_by_date = ((preds.loc[sub.index, ref] - y) ** 2).groupby(dates).mean()
    n_dates = int(ref_by_date.shape[0])

    out = []
    for model in preds.columns:
        err = preds.loc[sub.index, model] - y
        by_date = (err ** 2).groupby(dates).mean()
        ratio, lo, hi = block_bootstrap_ratio(by_date.to_numpy(), ref_by_date.to_numpy(), horizon, n_boot)
        out.append({
            "split": split, "model": model, "n_rows": int(len(sub)), "n_dates": n_dates,
            "independent_windows": round(n_dates / horizon, 1),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "rmse_vs_ref": float(np.sqrt(ratio)), "ci_low": float(np.sqrt(lo)), "ci_high": float(np.sqrt(hi)),
            "bias": float(err.mean()),
        })
    return pd.DataFrame(out)


def run_baselines(df: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    df = add_har_components(df)
    tables = []
    for task, (y_col, horizon, ref) in TASKS.items():
        preds = return_baselines(df, y_col) if task.startswith("ret") else vol_baselines(df, y_col)
        for split in EVAL_SPLITS:
            t = evaluate(df, preds, y_col, split, horizon, ref, n_boot)
            t.insert(0, "task", task)
            t.insert(1, "reference", ref)
            tables.append(t)
    return pd.concat(tables, ignore_index=True)


# --------------------------------------------------
# 5. Main
# --------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Baselines and date-clustered evaluation for the v2 targets.")
    parser.add_argument("--features", type=Path, default=FEATURES_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()

    if not args.features.exists():
        raise FileNotFoundError(f"{args.features} not found. Run build_features_v2.py first.")
    df = pd.read_csv(args.features, parse_dates=["Date", "target_date10", "target_date21"])
    result = run_baselines(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    show = ["model", "rmse", "rmse_vs_ref", "ci_low", "ci_high", "bias"]
    for (task, split), t in result.groupby(["task", "split"], sort=False):
        first = t.iloc[0]
        print(f"\n{task} | {split} | reference: {first['reference']} | {first['n_dates']} dates, "
              f"about {first['independent_windows']} independent windows")
        print(t[show].round(4).to_string(index=False))
    print(f"\nSaved {args.output}")
    print("rmse_vs_ref below 1.0 is better than the reference. If the interval (ci_low .. ci_high) contains 1.0, "
          "the data cannot tell the two apart. Even when it does not, a gap under about 2% is too small to matter.")


if __name__ == "__main__":
    main()
