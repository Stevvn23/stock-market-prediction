"""
freeze_v2.py

Phase 2: freeze the v2 main model (ridge_pool_v2) and calibrate the "likely range".

Input : data/processed/features_v2.csv
Output: models/ridge_pool_v2.json                  (plain numbers: scaling, ridge coefficients, range calibration)
        data/predictions/cone_coverage_v2.csv       (does the range hold what it promises?)

ridge_pool_v2 IS the ridge_last baseline from eval_v2.py, frozen as numbers. It needs no TensorFlow, and the model that
goes live is exactly the model that was evaluated (same fitting function, train split only, alpha chosen on validation).

The likely range (what the dashboard shows instead of a point price)
  The forecast volatility is sigma = exp(forecast log-volatility), a typical DAILY move. Over h sessions the size of the
  move is s = sigma * sqrt(h). We measure z = realized h-day log return / s on train + validation, and take the
  q-quantile of |z| for 80% and 95%. The range is  close * exp(-q * s)  to  close * exp(+q * s).
  It is symmetric in log terms on purpose: it makes NO claim about direction (the 21-day return showed no edge), and an
  average drift measured on today's large companies would be flattered by survivorship.
  Calibration never sees the test split. Coverage is then measured on validation (partly in-sample) and on TEST
  (out of sample), with a block-bootstrap interval over dates:
      coverage  : how often the realized return lands inside. Should be close to the nominal 80% / 95%.
      below     : how often it lands under the range. above: over it. For an 80% range each should be about 10%.
"""

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import eval_v2 as ev

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "features_v2.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "ridge_pool_v2.json"
COVERAGE_FILE = PROJECT_ROOT / "data" / "predictions" / "cone_coverage_v2.csv"

MODEL_VERSION = "ridge_pool_v2"
TASKS = ["vol10", "vol21"]
LEVELS = [0.80, 0.95]
CALIBRATION_SPLITS = ["train", "val"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------
# 2. Realized returns and the range
# --------------------------------------------------

def real_col(horizon: int) -> str:
    """Name of the realized-return column. It starts with target_, so no script ever treats it as a feature."""
    return f"target_realret{horizon}"


def add_realized_returns(df: pd.DataFrame) -> pd.DataFrame:
    """target_realret10 / target_realret21: the log return over the next 10 / 21 sessions, from Close. Labels only."""
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    log_close = np.log(df["Close"])
    for h in sorted({ev.TASKS[t][1] for t in TASKS}):
        df[real_col(h)] = log_close.groupby(df["Ticker"]).shift(-h) - log_close
    return df


def move_scale(logvol_forecast, horizon: int):
    """Size of a typical h-session move: the daily volatility forecast times sqrt(h)."""
    return np.exp(np.asarray(logvol_forecast, dtype=np.float64)) * np.sqrt(horizon)


def calibrate(z_abs: np.ndarray) -> dict:
    """q such that a share `level` of the standardized moves is smaller than q."""
    return {str(level): float(np.quantile(z_abs, level)) for level in LEVELS}


def likely_range(close: float, logvol_forecast: float, horizon: int, q: float) -> tuple:
    """(low, high) price range after `horizon` sessions."""
    reach = q * float(move_scale(logvol_forecast, horizon))
    return close * float(np.exp(-reach)), close * float(np.exp(reach))


def coverage(df: pd.DataFrame, params: dict, task: str, q_by_level: dict, split: str, n_boot: int = ev.N_BOOT):
    """Coverage table rows for one task and split: share inside, below and above the range, per level."""
    h = ev.TASKS[task][1]
    rows = df[df["split"] == split]
    s = move_scale(ev.predict_ridge_last(params, rows), h)
    r = rows[real_col(h)].to_numpy()
    dates = rows["Date"].to_numpy()
    out = []
    for level, q in q_by_level.items():
        below, above = r < -q * s, r > q * s
        for name, flag in (("coverage", ~(below | above)), ("below", below), ("above", above)):
            per_date = pd.Series(flag.astype(float)).groupby(dates).mean().to_numpy()
            mean, lo, hi = ev.block_bootstrap_mean(per_date, h, n_boot)
            out.append({"task": task, "split": split, "level": float(level), "measure": name, "value": mean,
                        "ci_low": lo, "ci_high": hi, "n_dates": len(per_date),
                        "independent_windows": round(len(per_date) / h, 1)})
    return out


# --------------------------------------------------
# 3. Freeze
# --------------------------------------------------

def freeze(df: pd.DataFrame) -> dict:
    """Fit ridge for each task and calibrate its range. Returns the dictionary that is written to JSON."""
    model = {"model_version": MODEL_VERSION, "tasks": {}}
    for task in TASKS:
        y_col, h, _ = ev.TASKS[task]
        params = ev.fit_ridge_last(df, y_col)
        rows = df[df["split"].isin(CALIBRATION_SPLITS)]
        z = rows[real_col(h)].to_numpy() / move_scale(ev.predict_ridge_last(params, rows), h)
        params.update({"horizon": h, "range_q": calibrate(np.abs(z[np.isfinite(z)]))})
        model["tasks"][task] = params
    return model


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------
# 4. Main
# --------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze ridge_pool_v2 and calibrate the likely range.")
    parser.add_argument("--features", type=Path, default=FEATURES_FILE)
    parser.add_argument("--model-file", type=Path, default=MODEL_FILE)
    parser.add_argument("--coverage-file", type=Path, default=COVERAGE_FILE)
    parser.add_argument("--n-boot", type=int, default=ev.N_BOOT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen file (a NEW model version)")
    args = parser.parse_args()

    if args.model_file.exists() and not args.force:
        raise SystemExit(f"{args.model_file} already exists. Frozen files are written once; use --force only for a "
                         "new model version.")
    if not args.features.exists():
        raise FileNotFoundError(f"{args.features} not found. Run build_features_v2.py first.")
    df = pd.read_csv(args.features, parse_dates=["Date", "target_date10", "target_date21"])
    df = add_realized_returns(df)

    model = freeze(df)
    train_dates = df.loc[df["split"] == "train", "Date"]
    model.update({
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features_sha256": sha256_of(args.features),
        "train_dates": [str(train_dates.min().date()), str(train_dates.max().date())],
        "range_calibrated_on": CALIBRATION_SPLITS,
        "note": "range = close * exp(-/+ q * exp(logvol forecast) * sqrt(horizon)); no direction is claimed",
    })
    args.model_file.parent.mkdir(parents=True, exist_ok=True)
    args.model_file.write_text(json.dumps(model, indent=2), encoding="utf-8")

    rows = []
    for task in TASKS:
        params = model["tasks"][task]
        for split in ("val", "test"):
            rows += coverage(df, params, task, params["range_q"], split, args.n_boot)
    table = pd.DataFrame(rows)
    args.coverage_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.coverage_file, index=False)

    for task in TASKS:
        print(f"\n{task}: ridge alpha {model['tasks'][task]['alpha']}, range multipliers q = {model['tasks'][task]['range_q']}")
    for (task, split), t in table.groupby(["task", "split"], sort=False):
        first = t.iloc[0]
        print(f"\n{task} | {split} | {first['n_dates']} dates, about {first['independent_windows']} independent windows")
        print(t.pivot(index="level", columns="measure", values="value")[["coverage", "below", "above"]].round(3).to_string())
        print("coverage interval:")
        print(t[t["measure"] == "coverage"][["level", "ci_low", "ci_high"]].round(3).to_string(index=False))
    print(f"\nSaved {args.model_file} and {args.coverage_file}")
    print("For an 80% range, coverage should be near 0.80 and below / above near 0.10 each. "
          "For a 95% range: 0.95 and 0.025 each.")


if __name__ == "__main__":
    main()
