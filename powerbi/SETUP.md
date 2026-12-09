# Power BI setup

Power BI Desktop (free, Windows). Everything reads from public GitHub files, so no login is needed.
The quickest way to look around is to open `stock_dashboard.pbix`; this page is for rebuilding it from scratch.

Two sources are used:
- the `data` branch (changes every day): features, forecasts, live scores, pipeline logs
- the `main` branch, `results/` folder (changes only when the models are retrained): backtest results

## 1. Load the data
1. Home > Transform data > New Source > Blank Query. Open Advanced Editor.
2. Paste ONE block from `queries.pq` (the code under each "Query name" header, not the comment lines), click Done,
   rename the query to the name in the header. Repeat for all 11:
   Prices, Predictions, LiveScores, LiveSummary, PipelineLogs, Dim_Ticker, Dim_Date, Backtest, BacktestSeries,
   Dim_Task, Dim_Split.
3. If Power BI asks about data privacy or credentials: choose Anonymous, and set the privacy level to Public.
4. Close and Apply.

## 2. Relationships (Model view)
| From (one) | To (many) |
|---|---|
| Dim_Ticker[Ticker] | Prices[Ticker], Predictions[ticker], LiveScores[ticker], Backtest[ticker], BacktestSeries[ticker] |
| Dim_Date[Date] | Prices[Date], Predictions[forecast_date], LiveScores[forecast_date] |
| Dim_Task[task] | Backtest[task], BacktestSeries[task] |
| Dim_Split[split] | Backtest[split], BacktestSeries[split] |

Do NOT relate LiveSummary (it contains a pooled "ALL" ticker) or PipelineLogs. Use their own columns as slicers.
Set every relationship to single direction, one to many. If anything differs from the table, the Model view of
`stock_dashboard.pbix` is the reference.

## 3. Measures
Paste each measure from `measures.dax` (Home > New measure). A measure is the text from its name to the next blank line.

## 4. Pages
1. **Market Overview**: Ticker dropdown (single select), Date slicer set to "After" so the newest day is never cut off.
   Cards: Latest Close, 1-day change, RSI (14-day), Volatility (20-day, yearly rate). Line charts of closing price and
   volatility. A table with one row per company (Ticker, Latest Close, 1-day change, Volatility, Trend sparkline).
2. **Forecasts**: for the chosen company, the next-day and 5-day forecasts with a likely range instead of a single price.
   Next-day return forecasts showed no edge in testing, so say so on the page.
3. **Live Track Record**: only forecasts made before the target day opened, scored once the outcome exists. Status stays
   "accumulating" until 60 forecast days (next-day) or 120 forecast days (volatility).
4. **Backtest**: validation and test results from training time, in plain English, next to the live numbers.
5. **Latest Run** (pipeline health): Pipeline Health, Last Healthy Run (UTC), New Forecast Days, Failed Runs, a table of the
   latest runs and a chart of what each scheduled run did.

## 5. Refresh
Home > Refresh pulls the newest CSVs. GitHub caches raw files for about 5 minutes. Power BI Desktop does not
auto-save: save with Ctrl+S. A scheduled cloud refresh needs a Power BI account and a workspace that allows it, and is
optional: screenshots plus the .pbix in the repo are enough for a portfolio.

## Things to know
- LiveScores and LiveSummary are empty until forecasts reach their outcome date. Empty visuals are expected at first.
- Never put backfilled rows (is_live = FALSE) in the track record. The measures only use live rows.
- The vol_5d scores are on the log-volatility scale. Do not average them with return errors.
- A slicer remembers its last selection inside the saved file. If the Date slicer was saved with an old end date, cards
  that depend on it show old numbers. The "After" style avoids this.
