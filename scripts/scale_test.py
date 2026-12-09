"""
scale_test.py

Phase 2, step 1: can Yahoo Finance deliver the candidate universe, at the size and history length we want?

Run it on YOUR computer, from the project root:
  .\\.venv\\Scripts\\python.exe scripts\\scale_test.py --limit 12      # quick trial: first 12 tickers
  .\\.venv\\Scripts\\python.exe scripts\\scale_test.py                 # the whole candidate list

It downloads in batches, checks every ticker, times everything and writes one report row per ticker to
results/universe_scale_test.csv. It does NOT touch config/universe.json, data/raw/stock_prices.csv, any model or the
live pipeline. Nothing here changes the running system.

What each ticker is checked for
  fail   : no data, too few rows for the requested history, duplicate dates, non-positive prices.
  review : sessions missing inside its own history (holes), a stale last bar, rows on days the NYSE was closed,
           many zero-volume days, a run of identical closes (stale data), or single-day moves above the jump threshold.
           A big move is not necessarily an error (earnings gaps are real); it is listed so a human looks at the date.
           Splits and spin-offs show up here too.
  ok     : none of the above.

The summary then projects download time and file sizes for larger universes, because those limits (Yahoo rate limits,
the 30 minute GitHub Actions job limit, the 50 MB GitHub file warning) bite before model quality does.
"""

from pathlib import Path
import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_FILE = PROJECT_ROOT / "config" / "universe_v2_candidates.json"
OUTPUT_FILE = PROJECT_ROOT / "results" / "universe_scale_test.csv"

DEFAULT_PERIOD = "10y"
DEFAULT_BATCH_SIZE = 10
DEFAULT_PAUSE_SECONDS = 2.0
DEFAULT_MIN_ROWS = 2300            # 10 years is about 2515 sessions; below about 9.1 years counts as too short
JUMP_THRESHOLD = 0.25              # absolute daily log return worth a human look
FLAT_RUN_LIMIT = 5                 # this many identical closes in a row looks like stale data
ZERO_VOLUME_LIMIT = 5
RECENT_DAYS = 100                  # the same window fetch_data.py checks for holes
FETCH_ATTEMPTS = 3
RETRY_WAIT_SECONDS = [10, 30]
BYTES_PER_RAW_ROW = 99             # measured on a file of the same shape
BYTES_PER_FEATURE_ROW = 361        # features.csv: 20 columns, measured on a file of the same shape
GITHUB_WARN_MB, GITHUB_BLOCK_MB = 50, 100
ACTIONS_LIMIT_MINUTES = 30
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

REPORT_COLUMNS = ["ticker", "kind", "sector", "status", "reasons", "rows", "first_date", "last_date", "years",
                  "missing_sessions", "missing_recent", "stale_sessions", "unexpected_days", "duplicate_dates",
                  "nonpositive_rows", "zero_volume_days", "big_move_days", "biggest_move_date", "biggest_move_pct",
                  "longest_flat_run"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("scale_test")


# --------------------------------------------------
# 1. Candidates and calendar
# --------------------------------------------------

def load_candidates(path: Path) -> list:
    """Every stock and reference series as a dict with ticker, kind and sector."""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = [{"ticker": s["ticker"], "kind": "stock", "sector": s.get("sector", "")} for s in data["stocks"]]
    items += [{"ticker": r["ticker"], "kind": "reference", "sector": r.get("type", "")} for r in data.get("references", [])]
    tickers = [i["ticker"] for i in items]
    if len(tickers) != len(set(tickers)):
        raise ValueError("Duplicate tickers in the candidate file.")
    return items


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
# 2. Download in batches
# --------------------------------------------------

def tidy(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the price columns, turn the index into plain dates (New York session dates) and drop empty rows."""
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
# 3. Checks for one ticker
# --------------------------------------------------

def longest_run_of_identical(close: pd.Series) -> int:
    if close.empty:
        return 0
    run_id = (close != close.shift()).cumsum()
    return int(run_id.groupby(run_id).size().max())


def check_ticker(item: dict, df, latest_expected, sessions: list, min_rows: int, jump: float = JUMP_THRESHOLD) -> dict:
    """One report row. `sessions` is the list of NYSE session dates covering the whole history."""
    row = {c: np.nan for c in REPORT_COLUMNS}
    row.update(ticker=item["ticker"], kind=item["kind"], sector=item["sector"])

    if df is None or len(df) == 0:
        row.update(status="fail", reasons="no data returned", rows=0)
        return row

    df = df.sort_values("Date").reset_index(drop=True)
    dates = list(df["Date"])
    first, last = dates[0], dates[-1]
    have = set(dates)
    session_set = set(sessions)

    in_range = [d for d in sessions if first <= d <= last]
    missing = [d for d in in_range if d not in have]
    recent_start = pd.Timestamp(latest_expected) - pd.Timedelta(days=RECENT_DAYS)
    missing_recent = [d for d in missing if pd.Timestamp(d) >= recent_start]
    stale = [d for d in sessions if last < d <= latest_expected]
    unexpected = [d for d in dates if d not in session_set]

    close = df["Close"].astype(float)
    prices = df[["Open", "High", "Low", "Close"]].astype(float)
    nonpositive = int((prices <= 0).any(axis=1).sum())
    zero_volume = int((df["Volume"].astype(float) <= 0).sum()) if "Volume" in df else 0
    logret = np.log(close.where(close > 0)).diff()
    big = logret.abs() > jump
    biggest_idx = logret.abs().idxmax() if logret.notna().any() else None
    flat = longest_run_of_identical(close)

    fail, review = [], []
    if len(df) < min_rows:
        fail.append(f"only {len(df)} rows (need {min_rows})")
    if df["Date"].duplicated().any():
        fail.append("duplicate dates")
    if nonpositive:
        fail.append(f"{nonpositive} rows with non-positive prices")
    if missing:
        review.append(f"{len(missing)} missing session(s), e.g. {[d.isoformat() for d in missing[:3]]}"
                      + (f", {len(missing_recent)} in the last {RECENT_DAYS} days" if missing_recent else ""))
    if stale:
        review.append(f"last bar {last} is {len(stale)} session(s) behind {latest_expected}")
    if unexpected:
        review.append(f"{len(unexpected)} row(s) on days the NYSE was closed")
    if zero_volume > ZERO_VOLUME_LIMIT:
        review.append(f"{zero_volume} zero-volume days")
    if flat >= FLAT_RUN_LIMIT:
        review.append(f"{flat} identical closes in a row")
    if int(big.sum()):
        review.append(f"{int(big.sum())} day(s) with a move above {jump:.0%} (check for splits or spin-offs)")

    row.update(
        rows=len(df), first_date=first.isoformat(), last_date=last.isoformat(),
        years=round((pd.Timestamp(last) - pd.Timestamp(first)).days / 365.25, 2),
        missing_sessions=len(missing), missing_recent=len(missing_recent), stale_sessions=len(stale),
        unexpected_days=len(unexpected), duplicate_dates=int(df["Date"].duplicated().sum()),
        nonpositive_rows=nonpositive, zero_volume_days=zero_volume, big_move_days=int(big.sum()),
        biggest_move_date=(dates[biggest_idx].isoformat() if biggest_idx is not None else ""),
        biggest_move_pct=(round(float(np.expm1(logret.loc[biggest_idx])) * 100, 1) if biggest_idx is not None else np.nan),
        longest_flat_run=flat,
        status="fail" if fail else ("review" if review else "ok"),
        reasons="; ".join(fail + review),
    )
    return row


# --------------------------------------------------
# 4. The run
# --------------------------------------------------

def projections(n_tickers: int, seconds_per_ticker: float, rows_per_ticker: float) -> list:
    """Download time, raw size and features.csv size if the universe were larger."""
    lines = []
    for n in sorted({n_tickers, 100, 250, 500}):
        minutes = n * seconds_per_ticker / 60
        raw_mb = n * rows_per_ticker * BYTES_PER_RAW_ROW / 1e6
        feat_mb = n * rows_per_ticker * BYTES_PER_FEATURE_ROW / 1e6
        flags = []
        if minutes > ACTIONS_LIMIT_MINUTES * 0.5:
            flags.append("download alone uses over half of the 30 minute Actions limit")
        if feat_mb > GITHUB_BLOCK_MB:
            flags.append("features.csv over 100 MB: GitHub blocks it")
        elif feat_mb > GITHUB_WARN_MB:
            flags.append("features.csv over 50 MB: GitHub warns")
        lines.append(f"  {n:>4} tickers: download about {minutes:5.1f} min | raw {raw_mb:6.1f} MB | features.csv {feat_mb:6.1f} MB"
                     + (f"   <- {'; '.join(flags)}" if flags else ""))
    return lines


def run(args, downloader=download_batch, now=None) -> pd.DataFrame:
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    items = load_candidates(Path(args.candidates))
    if args.limit:
        items = items[: args.limit]
    tickers = [i["ticker"] for i in items]
    latest_expected = latest_completed_session(now)

    log.info("Testing %d ticker(s), period %s, batches of %d. Latest completed session: %s.",
             len(tickers), args.period, args.batch_size, latest_expected)

    frames, started = {}, time.time()
    for i in range(0, len(tickers), args.batch_size):
        batch = tickers[i: i + args.batch_size]
        t0 = time.time()
        got = downloader(batch, args.period)
        frames.update(got)
        log.info("Batch %d/%d: %d of %d tickers returned in %.1f s.", i // args.batch_size + 1,
                 -(-len(tickers) // args.batch_size), len(got), len(batch), time.time() - t0)
        if i + args.batch_size < len(tickers):
            time.sleep(args.pause)
    elapsed = time.time() - started

    # Only completed sessions count: drop a partial bar from a session still open.
    for t, df in frames.items():
        frames[t] = df[df["Date"] <= latest_expected]

    starts = [df["Date"].min() for df in frames.values() if len(df)]
    sessions = nyse_sessions(min(starts), latest_expected) if starts else []
    report = pd.DataFrame([check_ticker(i, frames.get(i["ticker"]), latest_expected, sessions, args.min_rows)
                           for i in items])[REPORT_COLUMNS]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)

    # ---- summary ----
    counts = report["status"].value_counts().to_dict()
    print("\n" + "=" * 78)
    print(f"Scale test: {len(tickers)} ticker(s), period {args.period}, finished in {elapsed:.0f} s "
          f"({elapsed / max(len(tickers), 1):.1f} s per ticker, including the pauses between batches)")
    print(f"Status: ok {counts.get('ok', 0)} | review {counts.get('review', 0)} | fail {counts.get('fail', 0)}")
    problems = report[report["status"] != "ok"]
    if len(problems):
        print("\nTickers that need a look:")
        for _, r in problems.iterrows():
            print(f"  [{r['status']:>6}] {r['ticker']:<6} {r['reasons']}")
    ok_rows = report["rows"].dropna()
    if len(ok_rows):
        print("\nIf the universe grew (same speed and history assumed; the real speed on GitHub's servers may differ):")
        for line in projections(len(tickers), elapsed / max(len(tickers), 1), float(ok_rows.median())):
            print(line)
        budget_mb = GITHUB_WARN_MB * 0.8
        per_session_mb = len(tickers) * BYTES_PER_FEATURE_ROW / 1e6
        max_sessions = int(budget_mb / per_session_mb)
        if max_sessions >= float(ok_rows.median()):
            print(f"\nfeatures.csv for {len(tickers)} tickers fits under {budget_mb:.0f} MB with the full history.")
        else:
            print(f"\nTo keep features.csv under {budget_mb:.0f} MB with {len(tickers)} tickers, publish at most "
                  f"about {max_sessions} sessions of it to the data branch (the full history is about "
                  f"{int(ok_rows.median())}).")
    print(f"\nFull report: {out}")
    print("Nothing in the live system was changed.")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Test Yahoo Finance against the Phase 2 candidate universe.")
    p.add_argument("--candidates", default=str(CANDIDATES_FILE))
    p.add_argument("--period", default=DEFAULT_PERIOD)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS, help="seconds to wait between batches")
    p.add_argument("--limit", type=int, default=0, help="only the first N candidates (a quick trial)")
    p.add_argument("--min-rows", type=int, default=DEFAULT_MIN_ROWS)
    p.add_argument("--out", default=str(OUTPUT_FILE))
    args = p.parse_args()
    try:
        run(args)
    except Exception as exc:
        log.error("%s: %s", type(exc).__name__, exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
