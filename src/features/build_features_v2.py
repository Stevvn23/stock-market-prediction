"""
build_features_v2.py

Phase 2: the feature table for the pooled multi-stock model (lstm_pool_v2).

It sits next to build_features.py (v1) and leaves it alone, because the daily v1 run depends on it.
The 12 per-ticker features come from v1's build_ticker_features(), so both versions describe a stock
the same way. What is new here:

  * Targets are longer: forward realized volatility over 10 and 21 trading days (about 14 days and
    one month), plus the 21-day log return. The return is a CONTROL: the 1-day return showed no edge,
    so the 21-day return is not expected to either, and is reported only to keep us honest.
  * Features are shared across stocks, so each stock also gets its own volatility level (logvol_63).
    The training script scales the volatility target by this level, so NVDA does not drown out KO.
  * SPY is a market backdrop: three trailing market features, the same for every stock on a date.
    SPY and QQQ are never forecast targets and never appear as rows in the output.
  * The split is chronological, shared by all tickers, and has a PURGE gap of 21 trading days between
    train / val / test. A 21-day target looks 21 sessions ahead, so without the gap the last training
    labels would be built from the validation period. validate_output() fails if that ever happens.

Every column that is a label or comes from the future starts with "target_". Downstream scripts treat
any such column as NOT a feature.

Run:  python src/features/build_features_v2.py
      (needs data/raw/stock_prices_v2.csv, same columns as the v1 raw file)
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import build_features as v1

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIVERSE = PROJECT_ROOT / "config" / "universe_v2.json"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "stock_prices_v2.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "features_v2.csv"

HORIZONS = (10, 21)            # forward windows, in trading days
RETURN_HORIZON = 21            # the control target
PURGE = max(HORIZONS)          # gap between splits, in trading days
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15                # the rest is test
MARKET_TICKER = "SPY"
LEVEL_WINDOW = 63              # trading days for the per-stock volatility level

LEVEL_COLUMN = "logvol_63"
MARKET_COLUMNS = ["mkt_ret_5", "mkt_ret_21", "mkt_vol_20"]
FEATURE_COLUMNS = v1.FEATURE_COLUMNS + [LEVEL_COLUMN] + MARKET_COLUMNS
TARGET_COLUMNS = [f"target_logvol{h}" for h in HORIZONS] + [f"target_ret{RETURN_HORIZON}"]
TARGET_DATE_COLUMNS = [f"target_date{h}" for h in HORIZONS]

LABELLED_SPLITS = ["train", "val", "test"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------
# 2. Universe file
# --------------------------------------------------

def load_universe(path: Path) -> list[str]:
    """Tickers that are forecast. References (SPY, QQQ) are listed separately and are not in this list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tickers = [item["ticker"] for item in data["stocks"]]
    if len(set(tickers)) != len(tickers):
        raise ValueError("Duplicate tickers in the universe file")
    return tickers


# --------------------------------------------------
# 3. Features and targets for ONE ticker
# --------------------------------------------------

def build_ticker_features(g: pd.DataFrame) -> pd.DataFrame:
    """12 v1 features, the volatility level, and the v2 targets. Targets are the only columns that look ahead."""
    g = v1.build_ticker_features(g)
    g = g.drop(columns=[c for c in g.columns if c.startswith("target_")])  # v1 targets are not used here

    g[LEVEL_COLUMN] = np.log(g["ret_1"].rolling(LEVEL_WINDOW).std() + 1e-12)

    log_close = np.log(g["Close"])
    sq = g["ret_1"] ** 2
    for h in HORIZONS:
        # ret_1 at t+k is the return from t+k-1 to t+k, so k = 1..h covers the next h sessions.
        fwd_sq = sum(sq.shift(-k) for k in range(1, h + 1)) / h
        g[f"target_logvol{h}"] = 0.5 * np.log(fwd_sq + 1e-12)
        g[f"target_date{h}"] = g["Date"].shift(-h)  # the last day the target looks at

    g[f"target_ret{RETURN_HORIZON}"] = log_close.shift(-RETURN_HORIZON) - log_close
    return g


def build_market_features(market: pd.DataFrame) -> pd.DataFrame:
    """Trailing SPY features, one row per date. Uses only data up to and including that date."""
    m = market.sort_values("Date").reset_index(drop=True)
    log_close = np.log(m["Close"])
    ret_1 = log_close.diff(1)
    out = pd.DataFrame({"Date": m["Date"]})
    out["mkt_ret_5"] = log_close.diff(5)
    out["mkt_ret_21"] = log_close.diff(21)
    out["mkt_vol_20"] = ret_1.rolling(20).std()
    return out


# --------------------------------------------------
# 4. Chronological split with a purge gap
# --------------------------------------------------

def assign_split(df: pd.DataFrame, purge: int = PURGE) -> pd.DataFrame:
    """
    Label each row: train / purge / val / test / unresolved / inference.

    Dates that have a complete set of targets are sorted, then cut: first 70% train, then `purge` dates
    that nobody trains or evaluates on, then validation up to 85%, another purge gap, and test.
    The same cut dates apply to every ticker.

    Rows without a full set of targets are the most recent ones: the very last row of each ticker is
    "inference" (it produces the new forecast), the others are "unresolved" (their outcome is still unknown).
    """
    complete = df[TARGET_COLUMNS].notna().all(axis=1)
    dates = np.sort(df.loc[complete, "Date"].unique())
    n = len(dates)
    a = int(n * TRAIN_FRAC)
    b = int(n * (TRAIN_FRAC + VAL_FRAC))
    if a - 1 < 0 or a + purge >= b or b + purge >= n:
        raise ValueError(f"Not enough history ({n} labelled dates) for a purge of {purge} days")

    train_end, val_start = dates[a - 1], dates[a + purge]
    val_end, test_start = dates[b - 1], dates[b + purge]

    last_row = df.groupby("Ticker")["Date"].transform("max") == df["Date"]
    d = df["Date"]
    df["split"] = np.select(
        [
            ~complete & last_row,
            ~complete,
            d <= train_end,
            d < val_start,
            d <= val_end,
            d < test_start,
        ],
        ["inference", "unresolved", "train", "purge", "val", "purge"],
        default="test",
    )
    log.info("Split: train <= %s | val %s .. %s | test >= %s | purge %d sessions",
             pd.Timestamp(train_end).date(), pd.Timestamp(val_start).date(), pd.Timestamp(val_end).date(),
             pd.Timestamp(test_start).date(), purge)
    return df


# --------------------------------------------------
# 5. Validation of the output
# --------------------------------------------------

def validate_output(df: pd.DataFrame) -> None:
    assert not df.duplicated(["Ticker", "Date"]).any(), "Duplicate Ticker/Date rows"
    assert not any(c.startswith("target_") for c in FEATURE_COLUMNS), "A target_ column is listed as a feature"
    assert np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all(), "NaN or inf in features"

    labelled = df[df["split"].isin(LABELLED_SPLITS + ["purge"])]
    assert labelled[TARGET_COLUMNS].notna().all().all(), "NaN in a labelled row's targets"
    assert np.isfinite(labelled[TARGET_COLUMNS].to_numpy(dtype=float)).all(), "inf in targets"

    # Same cut dates for every ticker: a date never carries two different split labels.
    per_date = df[df["split"].isin(LABELLED_SPLITS)].groupby("Date")["split"].nunique()
    assert (per_date == 1).all(), "A date has more than one split label"

    # The leakage check that matters: no training label may be built from validation days, and no validation
    # label from test days. The last day a label looks at must come before the next split starts.
    for first, second in (("train", "val"), ("val", "test")):
        a, b = df[df["split"] == first], df[df["split"] == second]
        assert a["Date"].max() < b["Date"].min(), f"{first} overlaps {second}"
        for col in TARGET_DATE_COLUMNS:
            assert a[col].max() < b["Date"].min(), f"{first} labels ({col}) reach into {second}"

    # Row-based shifting assumes no missing sessions, so a gap in the data would show up here.
    gap_days = (df["target_date21"] - df["Date"]).dt.days.dropna()
    assert gap_days.between(21, 40).all(), "A 21-session target spans an odd number of calendar days (missing rows?)"

    inference = df[df["split"] == "inference"].groupby("Ticker").size()
    assert (inference == 1).all() and len(inference) == df["Ticker"].nunique(), \
        "Each ticker should have exactly one inference row"
    unresolved = df[df["split"] == "unresolved"].groupby("Ticker").size()
    assert (unresolved == RETURN_HORIZON - 1).all(), f"Unexpected unresolved rows: {unresolved.to_dict()}"

    log.info("Output validation passed.")


# --------------------------------------------------
# 6. Build the whole table (pure function, no file access)
# --------------------------------------------------

def build_feature_table(raw: pd.DataFrame, tickers: list[str], market_ticker: str = MARKET_TICKER) -> pd.DataFrame:
    """
    Features and (where the future is known) targets for every ticker, without any split. This is what the daily job uses:
    it needs the newest row of each ticker and the 60 rows before it, and nothing else.
    """
    missing = sorted(set(tickers + [market_ticker]) - set(raw["Ticker"].unique()))
    if missing:
        raise ValueError(f"No price data for: {missing}")

    market = build_market_features(raw[raw["Ticker"] == market_ticker])
    parts = [build_ticker_features(g) for _, g in raw[raw["Ticker"].isin(tickers)].groupby("Ticker", sort=True)]
    df = pd.concat(parts, ignore_index=True).merge(market, on="Date", how="left")

    # Drop warm-up rows (trailing windows not full yet). The latest rows, which have no target yet, stay for inference.
    warmup = df[FEATURE_COLUMNS].isna().any(axis=1)
    log.info("Dropping %d warm-up rows with incomplete features.", warmup.sum())
    return df[~warmup].sort_values(["Ticker", "Date"]).reset_index(drop=True)


def build_dataset(raw: pd.DataFrame, tickers: list[str], market_ticker: str = MARKET_TICKER,
                  purge: int = PURGE) -> pd.DataFrame:
    df = build_feature_table(raw, tickers, market_ticker)
    df = assign_split(df, purge=purge)
    validate_output(df)

    keep = ["Date", "Ticker", "Close"] + FEATURE_COLUMNS + TARGET_COLUMNS + TARGET_DATE_COLUMNS + ["split"]
    return df[keep].sort_values(["Ticker", "Date"]).reset_index(drop=True)


# --------------------------------------------------
# 7. Main
# --------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build features_v2.csv for the pooled model.")
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"{args.input} not found. Download the v2 prices first.")

    tickers = load_universe(args.universe)
    raw = pd.read_csv(args.input, parse_dates=["Date"])
    log.info("Loaded %d rows, %d forecast tickers.", len(raw), len(tickers))

    df = build_dataset(raw, tickers)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    log.info("Saved %d rows to %s", len(df), args.output)

    print("\nRows per split:")
    print(df["split"].value_counts().to_string())
    print("\nDate range per split:")
    print(df.groupby("split")["Date"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
