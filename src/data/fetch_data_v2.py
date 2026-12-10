"""
fetch_data_v2.py

Phase 2: download ten years of daily OHLCV for the v2 universe (config/universe_v2.json: 50 stocks plus the
SPY and QQQ references) and save data/raw/stock_prices_v2.csv. fetch_data.py (v1, three stocks, five years)
is untouched, because the daily job depends on it.

Price definition is the same as v1: Close is split-adjusted but NOT dividend-adjusted (auto_adjust=False).

Why a separate, stricter script: build_features_v2.py looks 21 sessions ahead by counting ROWS, so one missing
session or one extra row would silently shift every target after it. This script therefore refuses to save a file
unless every ticker passes these checks:
  * no duplicate dates, no missing or non-positive prices, no negative volume
  * every NYSE session between the first and the last date is present (no holes)
  * the ticker is up to date: its last row is the latest completed NYSE session
  * enough history (default 2300 rows, about 9.1 years)
Two things are fixed instead of refused, and counted in the report:
  * rows dated on a day the NYSE was closed (not a real session) are dropped
  * a few rows where High is below Close, or Low above Open, are clipped to the day's real range (limit: 0.2% of rows)
A bar from a session that has not closed yet (a partial bar) is dropped.

The output file is written only after every ticker passed, and replaced atomically. A report with one line per
ticker is always written (results/fetch_v2_report.csv).

Exit codes: 0 ok, 3 not ready (only staleness is wrong, retry later), 1 any other problem.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_FILE = PROJECT_ROOT / "config" / "universe_v2.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "raw" / "stock_prices_v2.csv"
REPORT_FILE = PROJECT_ROOT / "results" / "fetch_v2_report.csv"

DEFAULT_PERIOD = "10y"
DEFAULT_BATCH_SIZE = 10
DEFAULT_PAUSE_SECONDS = 2.0
DEFAULT_MIN_ROWS = 2300
MAX_OHLC_REPAIR_FRACTION = 0.002
FETCH_ATTEMPTS = 3
RETRY_WAIT_SECONDS = [10, 30]

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
OUTPUT_COLUMNS = ["Date", "Ticker"] + PRICE_COLUMNS
REPORT_COLUMNS = ["ticker", "rows", "first_date", "last_date", "dropped_closed_day_rows", "ohlc_repaired",
                  "holes", "status", "problems"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------
# 2. Universe and calendar
# --------------------------------------------------

def load_tickers(path: Path) -> list[str]:
    """Forecast stocks first, then the reference series. All of them are downloaded."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tickers = [s["ticker"] for s in data["stocks"]] + [r["ticker"] for r in data.get("references", [])]
    if len(tickers) != len(set(tickers)):
        raise ValueError("Duplicate tickers in the universe file.")
    return tickers


def latest_completed_session(now: pd.Timestamp):
    """Date of the most recent NYSE session whose close is already in the past."""
    now_ny = now.tz_convert("America/New_York")
    schedule = mcal.get_calendar("NYSE").schedule(start_date=(now_ny - pd.Timedelta(days=14)).date(),
                                                  end_date=now_ny.date())
    done = schedule[schedule["market_close"] <= now]
    if done.empty:
        raise RuntimeError("No completed NYSE session in the last 14 days.")
    return done.index[-1].date()


def nyse_sessions(start, end) -> list:
    return [d.date() for d in mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end).index]


# --------------------------------------------------
# 3. Download in batches
# --------------------------------------------------

def tidy(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the price columns, turn the index into plain New York session dates and drop rows without a Close."""
    frame = frame.copy()
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = [d.date() for d in index.normalize()]
    frame.index.name = "Date"
    columns = [c for c in PRICE_COLUMNS if c in frame.columns]
    frame = frame[columns].dropna(subset=["Close"]) if "Close" in columns else frame[columns].iloc[0:0]
    return frame.reset_index()


def split_download(raw: pd.DataFrame, tickers: list) -> dict:
    """One tidy DataFrame per ticker that actually came back with data."""
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        returned = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t in returned:
                sub = raw[t].dropna(how="all")
                if not sub.empty:
                    out[t] = tidy(sub)
    else:  # a single ticker comes back without the ticker level
        out[tickers[0]] = tidy(raw.dropna(how="all"))
    return out


def download_batch(tickers: list, period: str) -> dict:
    """Download one batch with retries. Returns {ticker: DataFrame}; tickers that failed are simply missing."""
    last_error = None
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            raw = yf.download(tickers, period=period, interval="1d", auto_adjust=False, actions=False,
                              group_by="ticker", progress=False, threads=True)
            got = split_download(raw, tickers)
            if got:
                return got
            last_error = "empty result"
        except Exception as exc:  # network errors, rate limits
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < FETCH_ATTEMPTS:
            wait = RETRY_WAIT_SECONDS[attempt - 1]
            log.warning("Batch %s: attempt %d/%d failed (%s). Retrying in %ds.", tickers, attempt, FETCH_ATTEMPTS,
                        last_error, wait)
            time.sleep(wait)
    log.error("Batch %s failed after %d attempts (%s).", tickers, FETCH_ATTEMPTS, last_error)
    return {}


# --------------------------------------------------
# 4. Checks for one ticker
# --------------------------------------------------

def check_ticker(ticker: str, df, latest_expected, min_rows: int):
    """
    Returns (clean frame or None, report row). `problems` lists what is wrong; only "stale" alone means "retry later".
    The frame is returned (cleaned) even when problems exist, so that the caller can still report on it.
    """
    report = {"ticker": ticker, "rows": 0, "first_date": "", "last_date": "", "dropped_closed_day_rows": 0,
              "ohlc_repaired": 0, "holes": 0, "status": "ok", "problems": ""}
    problems = []

    if df is None or df.empty:
        report.update(status="fail", problems="no data returned")
        return None, report

    df = df.copy().sort_values("Date").reset_index(drop=True)

    # A partial bar (a session that has not closed) must never be saved.
    df = df[df["Date"] <= latest_expected].reset_index(drop=True)
    if df.empty:
        report.update(status="fail", problems="no completed sessions")
        return None, report

    if df["Date"].duplicated().any():
        problems.append("duplicate dates")
    if df[PRICE_COLUMNS].isna().any().any():
        problems.append("missing values")
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        problems.append("non-positive prices")
    if (df["Volume"] < 0).any():
        problems.append("negative volume")

    sessions = nyse_sessions(df["Date"].iloc[0], latest_expected)
    session_set = set(sessions)

    closed_day = ~df["Date"].isin(session_set)
    report["dropped_closed_day_rows"] = int(closed_day.sum())
    df = df[~closed_day].reset_index(drop=True)

    if not df.empty and not problems:
        high_fix = df["High"] < df[["Open", "Low", "Close"]].max(axis=1)
        low_fix = df["Low"] > df[["Open", "High", "Close"]].min(axis=1)
        repaired = int((high_fix | low_fix).sum())
        report["ohlc_repaired"] = repaired
        if repaired > MAX_OHLC_REPAIR_FRACTION * len(df):
            problems.append(f"{repaired} rows with inconsistent High/Low")
        elif repaired:
            df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
            df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)

    have = set(df["Date"])
    first = df["Date"].iloc[0]
    last = df["Date"].iloc[-1]
    expected = [d for d in sessions if first <= d <= last]      # staleness (a late last day) is judged separately
    holes = [d for d in expected if d not in have]
    report["holes"] = len(holes)
    if holes:
        problems.append(f"{len(holes)} missing sessions, e.g. {[str(d) for d in holes[:3]]}")

    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows (need {min_rows})")

    if df["Date"].iloc[-1] < latest_expected:
        problems.append("stale")

    report.update(rows=len(df), first_date=str(df["Date"].iloc[0]), last_date=str(df["Date"].iloc[-1]),
                  status="ok" if not problems else ("stale" if problems == ["stale"] else "fail"),
                  problems="; ".join(problems))
    return df, report


# --------------------------------------------------
# 5. Whole run
# --------------------------------------------------

def run(args, downloader=download_batch, now=None) -> int:
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    tickers = load_tickers(args.universe)
    if args.limit:
        tickers = tickers[: args.limit]
    latest_expected = latest_completed_session(now)
    log.info("Downloading %d tickers (%s), latest completed session %s.", len(tickers), args.period, latest_expected)

    frames = {}
    for i in range(0, len(tickers), args.batch_size):
        batch = tickers[i:i + args.batch_size]
        frames.update(downloader(batch, args.period))
        if i + args.batch_size < len(tickers) and args.pause:
            time.sleep(args.pause)

    clean, rows = {}, []
    for ticker in tickers:
        df, report = check_ticker(ticker, frames.get(ticker), latest_expected, args.min_rows)
        rows.append(report)
        if df is not None:
            clean[ticker] = df
        if report["status"] != "ok":
            log.error("%s: %s (%s)", ticker, report["status"], report["problems"])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(args.report, index=False)

    statuses = {r["status"] for r in rows}
    if statuses - {"ok"}:
        bad = [r["ticker"] for r in rows if r["status"] != "ok"]
        log.error("Nothing saved. %d ticker(s) not ready: %s", len(bad), bad)
        return 3 if statuses == {"ok", "stale"} or statuses == {"stale"} else 1

    combined = pd.concat([d.assign(Ticker=t) for t, d in clean.items()], ignore_index=True)
    combined = combined[OUTPUT_COLUMNS].sort_values(["Ticker", "Date"]).reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".csv.tmp")
    combined.to_csv(tmp, index=False)
    os.replace(tmp, args.output)
    log.info("Saved %d rows for %d tickers to %s", len(combined), len(clean), args.output)

    repaired = sum(r["ohlc_repaired"] for r in rows)
    dropped = sum(r["dropped_closed_day_rows"] for r in rows)
    print(f"\nTickers: {len(clean)} | rows: {len(combined)} | first date: {combined['Date'].min()} | "
          f"last date: {combined['Date'].max()}")
    print(f"Rows dropped (closed day): {dropped} | rows with High/Low clipped: {repaired}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the v2 universe (stocks and references).")
    parser.add_argument("--universe", type=Path, default=UNIVERSE_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--report", type=Path, default=REPORT_FILE)
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    parser.add_argument("--min-rows", type=int, default=DEFAULT_MIN_ROWS)
    parser.add_argument("--limit", type=int, default=0, help="only the first N tickers (0 = all), for trials")
    parser.add_argument("--now", default=None, help="act as if this UTC time were now, e.g. 2026-12-10T23:30:00Z")
    args = parser.parse_args()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else None
    sys.exit(run(args, now=now))


if __name__ == "__main__":
    main()
