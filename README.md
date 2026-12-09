# Stock Market Prediction with Python and Power BI

![Tests](https://github.com/Stevvn23/stock-market-prediction/actions/workflows/tests.yml/badge.svg)

An end-to-end, automated pipeline that forecasts US stocks (AAPL, MSFT, NVDA), compares a deep learning model (LSTM)
honestly against simple baselines, and scores every forecast live in a Power BI dashboard.

> **Educational project. Not financial advice.** Nothing here is a trading signal. Price data comes from Yahoo Finance
> through the `yfinance` library and is used for learning only. Raw vendor prices are not republished in this repository.

## What it does

- Downloads daily prices, builds 12 scale-free features, and trains small LSTM models per stock for two targets:
  the next-day return and the realized volatility of the next 5 trading days.
- Compares every model against baselines: "tomorrow equals today", the training average, a ridge regression, and for
  volatility the standard HAR regression.
- Runs unattended after every US trading day with GitHub Actions: fetch, features, forecast, score, publish.
- Publishes forecasts and results as CSV files on a separate `data` branch, which the Power BI dashboard reads.

## Honest results

Numbers are RMSE relative to a baseline on the **test split** (about 185 trading days, looked at once per model
version). Below 1.0 would mean better than the baseline.

| Target (baseline) | AAPL | MSFT | NVDA | Reading |
|---|---|---|---|---|
| Next-day return (tomorrow equals today) | 0.994 | 1.008 | 1.001 | No usable edge. Within noise of the baseline. |
| 5-day volatility (HAR regression) | 1.006 | 0.998 | 0.879 | Not reliable. NVDA looks better, but see below. |

What this does and does not show:

- **Returns:** direction accuracy is within noise of 50 percent. Predicting the next day's price move is not something
  this model does, and the daily forecasts are deliberately close to the average return.
- **Volatility:** on the validation split the LSTM beat HAR by 4 to 9 percent on all three stocks. On the test split that
  advantage disappeared for AAPL and MSFT, which is the usual optimism of early stopping on validation data. The NVDA
  gain is mostly the model tracking the volatility *level* better, its forecasts barely vary day to day, and the
  effective sample is only about 36 independent observations (5-day windows overlap). It is not enough to claim skill.
- **The test period was calm**, and trailing volatility lost much of its usual predictive power in it. A different period
  could give different results.

**The real test is the live track record.** Only forecasts made *before* the target day opened are scored, and only once
the outcome exists. Live forecasts started on 2026-10-22. The record is labelled `accumulating` until it has 60 distinct
forecast days for the next-day target and 120 for volatility, and nothing about live accuracy is claimed before then.
Even when it says `readable`, that only means the sample is big enough to look at, not that a difference is significant.

## How the pipeline avoids fooling itself

- Chronological train, validation and test split with the same cut-off dates for all tickers.
- Scalers and target statistics are fitted on training data only. Overlapping 5-day targets are purged at split boundaries.
- Any column that starts with `target_` is never a feature, and a test changes future prices and checks that no
  feature on earlier days moves.
- A forecast is `is_live = True` only if it was built on a **completed** session and issued **before** the target session
  opens. Stale data, partial bars and late runs are refused, not written. Backfilled rows are marked `is_live = False`
  and the scoring code has no option to include them.
- Forecasts are append-only. A forecast that already exists is never rewritten, and publishing refuses to drop any
  previously published forecast.
- Models are frozen files. The daily run never retrains, and it stops if the frozen scaler, models and baselines do not
  belong to the same training run.

## Architecture

```mermaid
flowchart LR
  Y["Yahoo Finance (yfinance)"] --> F
  subgraph GH["GitHub Actions: after each US trading day, with retries"]
    direction LR
    F["fetch_data.py --strict"] --> B["build_features.py"] --> P["predict.py"] --> S["score_live.py"] --> U["publish_data.sh"]
  end
  M["models/ (frozen, on main)"] --> P
  U --> D["data branch: CSV files"]
  D --> PBI["Power BI dashboard"]
```

`fetch_data.py --strict` saves nothing and exits with code 3 if the newest session is missing or a session inside the last
100 days is missing. `predict.py` exits with code 3 if the forecast would not be live. Both are turned into a green run with a
warning, so a later scheduled retry can succeed.

## Dashboard

Five pages in `powerbi/stock_dashboard.pbix`, written for readers who are not technical:

| Page | What it shows |
|---|---|
| Market Overview | Prices, volatility and a one-row-per-company table |
| Forecasts | Next-day and 5-day forecasts, with a likely range instead of a single price |
| Live Track Record | Live forecasts scored against what happened, with the `accumulating` status |
| Backtest | Training-time validation and test results, in plain English |
| Latest Run | Pipeline health and what each scheduled run did |

<!-- Add screenshots to docs/images/ and uncomment:
![Market Overview](docs/images/market-overview.png)
![Forecasts](docs/images/forecasts.png)
![Live Track Record](docs/images/live-track-record.png)
![Backtest](docs/images/backtest.png)
![Latest Run](docs/images/latest-run.png)
-->

To rebuild or refresh it, see [`powerbi/SETUP.md`](powerbi/SETUP.md). The dashboard reads public CSV files from this
repository, so no login is needed.

## Repository layout

| Path | Purpose |
|---|---|
| `src/data/fetch_data.py` | Download prices, drop partial bars, check freshness and gaps |
| `src/features/build_features.py` | Features, targets, chronological split |
| `src/models/` | Sequences, baselines, LSTM training, daily forecast (`predict.py`), live scoring (`score_live.py`) |
| `models/` | Frozen model files used by the daily forecast |
| `config/universe.json` | The list of tickers (single source of truth) |
| `results/` | Training-time backtest results exported for the dashboard |
| `powerbi/` | The dashboard, its queries and measures, and setup notes |
| `.github/workflows/` | `daily_forecast.yml` (automation) and `tests.yml` (tests on every push) |
| `scripts/` | Helpers that restore and publish the `data` branch |
| `tests/` | Automated tests |

Generated data lives on the `data` branch, not on `main`: `features.csv`, `stock_predictions.csv`, `pipeline_logs.csv`,
`live_scores.csv`, `live_summary.csv`.

## Run it locally

Python 3.11 (64-bit). From the project root (Windows PowerShell shown):

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe src\data\fetch_data.py --strict
.\.venv\Scripts\python.exe src\features\build_features.py
.\.venv\Scripts\python.exe src\models\predict.py
```

Price definition: `Close` is split-adjusted but not dividend-adjusted (`auto_adjust=False`), everywhere in the project.

## Tests

```
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest
```

39 tests, a few seconds, no model files or TensorFlow needed. They cover:

- no feature uses future prices, and a `target_` column can never become a feature
- the target definitions and the chronological split
- partial bars, stale data, holidays, early closes and gaps in the downloaded prices
- when a forecast counts as live, that refused runs write nothing, and that backfill rows are never scored
- that the forecast history is append-only and is rewritten byte for byte identical when re-saved
- that scoring uses only live rows, the right horizon and the right reference model

Not covered by automated tests: the two shell scripts that restore and publish the `data` branch (they were tested by hand
against a local git remote), the GitHub Actions workflow itself, and loading the trained models.

## Operations

- **Scheduling is best effort.** GitHub may delay scheduled runs, sometimes by hours. The workflow therefore has a main run
  and three retries, and every run is idempotent. A run that starts after the target session has opened is refused and logged
  as `not_live`. That is the safety rule working, not a failure. The dashboard shows the number of forecast days, which can be
  compared with the number of US trading days to spot a missed one.
- **Inactive repositories.** GitHub disables scheduled workflows in public repositories after 60 days without repository
  activity. If forecasts stop, check the Actions tab first. The dashboard's Pipeline Health turns to unhealthy when there
  has been no good run for 80 hours.
- **Do not retrain the live model.** Retraining moves the split dates and would desynchronize the scalers from the models.
  A new model is released as a new version next to the old one, so the live record of the first version stays intact.
  To retrain deliberately, run in order: `build_features`, `build_sequences`, `baseline`, `baseline_vol`, `train`, `train_vol`.
- **Changing the ticker list** in `config/universe.json` requires retraining first.

## Limitations

- Three stocks, five years of daily data, one test window of about 185 days.
- Yahoo Finance is an unofficial source: data can arrive late or have holes. The pipeline checks for this and waits
  rather than guessing.
- Forecast quality is measured by prediction error only. There is no trading strategy, no costs and no claim of
  profitability.

## Roadmap

Phase 2 adds more companies and a one-month horizon, as a pooled model released as a new version next to the current one.
Because next-day price direction showed no edge, the longer horizon will be shown as a likely range based on
volatility forecasts, not as a single predicted price. A 21-day return model will be added only as a control experiment.

## License and data

Code is released under the [MIT License](LICENSE). The license does not cover market data: Yahoo Finance data is subject to
Yahoo's terms and is used here for personal, educational purposes.
