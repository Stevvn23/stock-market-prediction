"""
score_v2.py

Score the LIVE v2 forecasts against what actually happened.

Input : data/predictions/forecasts_v2.csv   (only rows with is_live == True are ever scored)
        data/raw/stock_prices_v2.csv        (the fresh download; supplies the realized outcomes)
        data/predictions/live_scores_v2.csv (previous scores; restored from the data branch, append only)
Output: data/predictions/live_scores_v2.csv         one row per scored forecast (append only)
        data/predictions/live_summary_v2.csv        accuracy per stock / horizon / model, plus a pooled "ALL" row
        data/predictions/live_range_summary_v2.csv  how often the likely range of the main model held the move

Outcomes (same definitions as the training targets in build_features_v2.py)
  actual_logvol = 0.5 * log(mean of the squared daily log returns over the next h sessions + 1e-12)
  actual_logret = log(Close at the target session / Close at the forecast session), both from the SAME download, so a
                  stock split or dividend adjustment cannot mix price levels. The range test uses this return and the
                  logged half-width of the range, not the stored price levels, for the same reason.
A forecast is scored once its target session exists in the download AND is the session the forecast named as target_date.
Rows are never re-scored: once an outcome is written to the scores file, it stays as it was.
Rows with is_live == False (development backfills) are excluded, always. There is no option to include them.

Reading the numbers
  rmse_vs_har and rmse_vs_ridge are ratios of root mean squared errors: below 1.0 means better than that reference.
  For the pooled "ALL" rows the interval comes from a moving block bootstrap over forecast DATES (block = horizon), because
  all stocks on one date move together and neighbouring dates share most of their outcome window.
  independent_windows = number of forecast dates / horizon. The status stays "accumulating" until it reaches
  MIN_INDEPENDENT_WINDOWS. "readable" only means the sample is large enough to look at, not that a difference is real.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

import eval_v2 as ev  # noqa: E402

PRED_DIR = PROJECT_ROOT / "data" / "predictions"
FORECAST_FILE = PRED_DIR / "forecasts_v2.csv"
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "stock_prices_v2.csv"
SCORES_FILE = PRED_DIR / "live_scores_v2.csv"
SUMMARY_FILE = PRED_DIR / "live_summary_v2.csv"
RANGE_SUMMARY_FILE = PRED_DIR / "live_range_summary_v2.csv"

MAIN_MODEL = "ridge_pool_v2"
REFERENCES = {"har": "rmse_vs_har", "ridge_pool_v2": "rmse_vs_ridge"}
LEVELS = (80, 95)
MIN_INDEPENDENT_WINDOWS = 12
MIN_N_FOR_CORR = 20
N_BOOT = 2000

KEY = ["ticker", "forecast_date", "horizon_days", "model"]
RANGE_FLAGS = [f"{name}_{lv}" for lv in LEVELS for name in ("inside", "below", "above")]
SCORE_COLUMNS = (KEY + ["model_version", "target_date", "predicted_logvol", "actual_logvol", "error", "actual_logret",
                        "range80_halfwidth_log", "range95_halfwidth_log"] + RANGE_FLAGS)
SUMMARY_COLUMNS = ["ticker", "horizon_days", "model", "n", "n_days", "independent_windows", "first_forecast_date",
                   "last_forecast_date", "rmse", "mae", "bias", "corr", "rmse_vs_har", "rmse_vs_har_ci_low",
                   "rmse_vs_har_ci_high", "rmse_vs_ridge", "rmse_vs_ridge_ci_low", "rmse_vs_ridge_ci_high", "status"]
RANGE_COLUMNS = ["horizon_days", "level", "n", "n_days", "independent_windows", "inside", "inside_ci_low",
                 "inside_ci_high", "below", "above", "status"]
TEXT_COLUMNS = {"forecast_date": str, "target_date": str, "train_end_date": str}

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("score_v2")


# --------------------------------------------------
# 1. Load
# --------------------------------------------------

def load_live_forecasts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=TEXT_COLUMNS)
    live = df["is_live"].astype(str).str.lower().eq("true")
    log.info("%d forecast rows, %d live (the rest are never scored).", len(df), int(live.sum()))
    return df[live].reset_index(drop=True)


def load_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SCORE_COLUMNS)
    return pd.read_csv(path, dtype=TEXT_COLUMNS, float_precision="round_trip").reindex(columns=SCORE_COLUMNS)


# --------------------------------------------------
# 2. Realized outcomes
# --------------------------------------------------

def realized_outcomes(raw: pd.DataFrame, horizons=(10, 21)) -> pd.DataFrame:
    """One row per ticker, session and horizon whose full window is already in the download."""
    raw = raw.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    raw["Date"] = pd.to_datetime(raw["Date"])
    parts = []
    for ticker, g in raw.groupby("Ticker", sort=True):
        g = g.reset_index(drop=True)
        log_close = np.log(g["Close"].astype(float))
        ret = log_close.diff()
        sq = ret ** 2
        for h in horizons:
            fwd_sq = sum(sq.shift(-k) for k in range(1, h + 1)) / h     # next h sessions, same as the training target
            part = pd.DataFrame({
                "ticker": ticker,
                "forecast_date": g["Date"].dt.strftime("%Y-%m-%d"),
                "horizon_days": h,
                "outcome_date": g["Date"].shift(-h).dt.strftime("%Y-%m-%d"),
                "actual_logvol": 0.5 * np.log(fwd_sq + 1e-12),
                "actual_logret": log_close.shift(-h) - log_close,
            })
            parts.append(part.dropna(subset=["outcome_date", "actual_logvol", "actual_logret"]))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------
# 3. Scores (append only)
# --------------------------------------------------

def build_new_scores(forecasts: pd.DataFrame, outcomes: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Score every live forecast whose outcome is known and that has not been scored before."""
    if forecasts.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    done = set(map(tuple, existing[KEY].astype(str).itertuples(index=False, name=None)))
    f = forecasts.copy()
    f["horizon_days"] = f["horizon_days"].astype(int)
    f = f[[tuple(map(str, k)) not in done for k in f[KEY].itertuples(index=False, name=None)]]
    m = f.merge(outcomes, on=["ticker", "forecast_date", "horizon_days"], how="inner")

    wrong = m["outcome_date"] != m["target_date"]
    if wrong.any():
        log.warning("%d forecast(s) not scored: the session h days later is not the logged target date "
                    "(a hole or a calendar difference in the download).", int(wrong.sum()))
    m = m[~wrong].copy()

    m["error"] = m["predicted_logvol"] - m["actual_logvol"]
    for lv in LEVELS:
        half = m[f"range{lv}_halfwidth_log"]
        has = half.notna()
        m[f"inside_{lv}"] = np.where(has, (m["actual_logret"].abs() <= half).astype(float), np.nan)
        m[f"below_{lv}"] = np.where(has, (m["actual_logret"] < -half).astype(float), np.nan)
        m[f"above_{lv}"] = np.where(has, (m["actual_logret"] > half).astype(float), np.nan)
    return m[SCORE_COLUMNS].reset_index(drop=True)


def merge_scores(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        return existing
    out = pd.concat([existing, new], ignore_index=True)
    return out.sort_values(["forecast_date", "horizon_days", "ticker", "model"]).reset_index(drop=True)


# --------------------------------------------------
# 4. Summaries
# --------------------------------------------------

def _status(windows: float) -> str:
    return "readable" if windows >= MIN_INDEPENDENT_WINDOWS else "accumulating"


def _paired_ratio(g: pd.DataFrame, model: str, ref: str, horizon: int, clustered: bool, n_boot: int):
    """rmse(model) / rmse(ref) on the same stock-days, with a date-clustered interval if `clustered`."""
    wide = g.pivot_table(index=["ticker", "forecast_date"], columns="model", values="sq", aggfunc="first")
    if model not in wide or ref not in wide or model == ref:
        return np.nan, np.nan, np.nan
    wide = wide[[model, ref]].dropna()
    if wide.empty:
        return np.nan, np.nan, np.nan
    if not clustered:
        return float(np.sqrt(wide[model].mean() / wide[ref].mean())), np.nan, np.nan
    by_date = wide.groupby(level="forecast_date").mean().sort_index()
    ratio, lo, hi = ev.block_bootstrap_ratio(by_date[model].to_numpy(), by_date[ref].to_numpy(), horizon, n_boot)
    return float(np.sqrt(ratio)), float(np.sqrt(lo)), float(np.sqrt(hi))


def summarize(scores: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    s = scores.copy()
    s["horizon_days"] = s["horizon_days"].astype(int)
    s["sq"] = s["error"] ** 2
    rows = []
    for h, gh in s.groupby("horizon_days"):
        scopes = [("ALL", gh)] + [(t, g) for t, g in gh.groupby("ticker", sort=True)]
        for ticker, g in scopes:
            clustered = ticker == "ALL"
            ratios = {}
            for ref, col in REFERENCES.items():
                for model in g["model"].unique():
                    ratios[(model, ref)] = _paired_ratio(g, model, ref, h, clustered, n_boot)
            for model, gm in g.groupby("model", sort=True):
                n_days = int(gm["forecast_date"].nunique())
                windows = round(n_days / h, 1)
                row = {"ticker": ticker, "horizon_days": h, "model": model, "n": int(len(gm)), "n_days": n_days,
                       "independent_windows": windows, "first_forecast_date": gm["forecast_date"].min(),
                       "last_forecast_date": gm["forecast_date"].max(),
                       "rmse": float(np.sqrt(gm["sq"].mean())), "mae": float(gm["error"].abs().mean()),
                       "bias": float(gm["error"].mean()),
                       "corr": float(np.corrcoef(gm["predicted_logvol"], gm["actual_logvol"])[0, 1])
                       if len(gm) >= MIN_N_FOR_CORR and gm["predicted_logvol"].std() > 0 else np.nan,
                       "status": _status(windows)}
                for ref, col in REFERENCES.items():
                    value, lo, hi = ratios[(model, ref)]
                    row[col], row[col + "_ci_low"], row[col + "_ci_high"] = value, lo, hi
                rows.append(row)
    return pd.DataFrame(rows).reindex(columns=SUMMARY_COLUMNS)


def summarize_ranges(scores: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Share of forecasts whose realized move stayed inside the main model's likely range (all stocks pooled)."""
    s = scores[scores["model"] == MAIN_MODEL]
    if s.empty:
        return pd.DataFrame(columns=RANGE_COLUMNS)
    rows = []
    for h, g in s.groupby(s["horizon_days"].astype(int)):
        for lv in LEVELS:
            g_lv = g.dropna(subset=[f"inside_{lv}"])
            if g_lv.empty:
                continue
            per_date = g_lv.groupby("forecast_date")[f"inside_{lv}"].mean().sort_index()
            mean, lo, hi = ev.block_bootstrap_mean(per_date.to_numpy(), h, n_boot)
            windows = round(len(per_date) / h, 1)
            rows.append({"horizon_days": h, "level": lv, "n": int(len(g_lv)), "n_days": int(len(per_date)),
                         "independent_windows": windows, "inside": float(g_lv[f"inside_{lv}"].mean()),
                         "inside_ci_low": lo, "inside_ci_high": hi, "below": float(g_lv[f"below_{lv}"].mean()),
                         "above": float(g_lv[f"above_{lv}"].mean()), "status": _status(windows)})
    return pd.DataFrame(rows).reindex(columns=RANGE_COLUMNS)


# --------------------------------------------------
# 5. Run
# --------------------------------------------------

def write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, float_format=None)
    os.replace(tmp, path)


def run(args, n_boot: int = N_BOOT) -> int:
    for f in (args.forecasts, args.raw):
        if not Path(f).exists():
            log.error("%s not found.", f)
            return 1

    forecasts = load_live_forecasts(Path(args.forecasts))
    raw = pd.read_csv(args.raw, parse_dates=["Date"])
    existing = load_scores(Path(args.scores))
    outcomes = realized_outcomes(raw)

    new = build_new_scores(forecasts, outcomes, existing)
    scores = merge_scores(existing, new)
    log.info("%d new score row(s); %d in total.", len(new), len(scores))

    write_atomic(scores, Path(args.scores))
    write_atomic(summarize(scores, n_boot), Path(args.summary))
    write_atomic(summarize_ranges(scores, n_boot), Path(args.range_summary))
    print_summary(Path(args.summary), Path(args.range_summary))
    return 0


def print_summary(summary_file: Path, range_file: Path) -> None:
    summary = pd.read_csv(summary_file)
    if summary.empty:
        print("\nNothing to score yet: no live forecast has reached its outcome date.")
        return
    show = summary[summary["ticker"] == "ALL"]
    print("\nPooled live track record (all stocks, live forecasts only). rmse_vs_*: below 1.0 is better than that reference.")
    print(show[["horizon_days", "model", "n", "n_days", "independent_windows", "rmse", "rmse_vs_har", "rmse_vs_ridge",
                "status"]].round(4).to_string(index=False))
    ranges = pd.read_csv(range_file)
    if not ranges.empty:
        print("\nLikely range of the main model: share of moves that stayed inside (nominal = level).")
        print(ranges[["horizon_days", "level", "n_days", "independent_windows", "inside", "below", "above",
                      "status"]].round(3).to_string(index=False))
    print("\nstatus 'accumulating' means too few independent windows to read anything into the numbers.")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--forecasts", type=Path, default=FORECAST_FILE)
    p.add_argument("--raw", type=Path, default=RAW_FILE)
    p.add_argument("--scores", type=Path, default=SCORES_FILE)
    p.add_argument("--summary", type=Path, default=SUMMARY_FILE)
    p.add_argument("--range-summary", type=Path, default=RANGE_SUMMARY_FILE)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
