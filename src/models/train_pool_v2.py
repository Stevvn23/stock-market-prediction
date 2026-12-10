"""
train_pool_v2.py

Phase 2: ONE pooled LSTM for all stocks (lstm_pool_v2), trained on features_v2.csv, judged against the baselines in
eval_v2.py.

What it predicts: the forward realized volatility over 10 and 21 sessions, as a CHANGE from the stock's own trailing
63-day level:  target_logvol_h - logvol_63.  Scaling every stock by its own level is what lets one model serve NVDA and
KO alike. The forecast is level + predicted change. It does NOT predict returns (the control in eval_v2.py shows
21-day returns have no edge to find).

Inputs  : 60 sessions of the 16 scale-free features of ONE stock (12 v1 features, the volatility level, 3 SPY features).
          Windows never mix stocks and only look backward. Feature scaling is fitted on the train split only.
Splits  : the labels from build_features_v2.py (train / purge / val / test). Early stopping looks at val only.
          TEST is evaluated once, at the very end, after the decision rule is printed.
Outputs : models/lstm_pool_v2_s<k>.keras  (one per seed), models/lstm_pool_v2_meta.json
          data/predictions/pool_v2_metrics.csv, data/predictions/pool_v2_predictions.csv

Decision rule, fixed before any training: lstm_pool_v2 becomes the v2 main model only if, on VALIDATION, its RMSE ratio to
ridge_last (same inputs, last day only) AND to har has a 95% interval whose upper end is below 1.0, for BOTH horizons.
Otherwise ridge_last is the v2 live model and the LSTM is reported as a comparison.
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import eval_v2 as ev
from build_sequences import select_feature_columns

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "features_v2.csv"
MODEL_DIR = PROJECT_ROOT / "models"
PRED_DIR = PROJECT_ROOT / "data" / "predictions"

MODEL_VERSION = "lstm_pool_v2"
SEQ_LEN = 60
TASKS = ["vol10", "vol21"]
Y_COLUMNS = [ev.TASKS[t][0] for t in TASKS]
HORIZONS = [ev.TASKS[t][1] for t in TASKS]
LEVEL_COLUMN = ev.LEVEL_COLUMN
DEFAULT_SEEDS = 5
DEFAULT_EPOCHS = 40
PATIENCE = 6
BATCH_SIZE = 256
UNITS = 48
DROPOUT = 0.2

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------
# 2. Scaling and windows
# --------------------------------------------------

def fit_scaler(df: pd.DataFrame, feature_cols: list) -> dict:
    """Mean and standard deviation of each feature on the TRAIN rows only."""
    train = df.loc[df["split"] == "train", feature_cols]
    return {"mean": train.mean().to_numpy(dtype=np.float64),
            "std": np.maximum(train.std().to_numpy(dtype=np.float64), 1e-8)}


def make_windows(df: pd.DataFrame, feature_cols: list, scaler: dict, splits, seq_len: int = SEQ_LEN):
    """
    One window per row whose split is in `splits` and that has at least `seq_len` rows of history in its own ticker.
    The window is the last `seq_len` rows of that ticker up to and including the row itself.
    Returns X (n, seq_len, n_features) float32 and the index labels of the rows they belong to.
    """
    parts_x, parts_idx = [], []
    for _, g in df.sort_values(["Ticker", "Date"]).groupby("Ticker", sort=True):
        scaled = ((g[feature_cols].to_numpy(dtype=np.float64) - scaler["mean"]) / scaler["std"]).astype(np.float32)
        if len(g) < seq_len:
            continue
        windows = sliding_window_view(scaled, seq_len, axis=0).transpose(0, 2, 1)   # window i ends at row i + seq_len - 1
        end_rows = np.arange(seq_len - 1, len(g))
        wanted = g["split"].isin(splits).to_numpy()[end_rows]
        parts_x.append(windows[end_rows[wanted] - (seq_len - 1)])
        parts_idx.append(g.index.to_numpy()[end_rows[wanted]])
    if not parts_x:
        return np.empty((0, seq_len, len(feature_cols)), dtype=np.float32), np.array([], dtype=int)
    return np.concatenate(parts_x), np.concatenate(parts_idx)


def relative_targets(df: pd.DataFrame, index) -> np.ndarray:
    """Target minus the stock's own trailing level, for each horizon. Shape (n, 2)."""
    rows = df.loc[index]
    return np.column_stack([rows[c].to_numpy(dtype=np.float64) - rows[LEVEL_COLUMN].to_numpy(dtype=np.float64)
                            for c in Y_COLUMNS])


def to_log_vol(standardized: np.ndarray, level: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray) -> np.ndarray:
    """Model output (standardized change) back to a forecast of the log volatility."""
    return level[:, None] + standardized * y_std + y_mean


# --------------------------------------------------
# 3. Model
# --------------------------------------------------

def build_model(seq_len: int, n_features: int, units: int = UNITS, dropout: float = DROPOUT, lr: float = 1e-3):
    import keras
    model = keras.Sequential([
        keras.Input(shape=(seq_len, n_features)),
        keras.layers.LSTM(units),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(len(Y_COLUMNS)),
    ])
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model


def train_seed(seed: int, x_train, y_train, x_val, y_val, epochs: int, units: int):
    import keras
    keras.utils.set_random_seed(seed)
    model = build_model(x_train.shape[1], x_train.shape[2], units=units)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=epochs, batch_size=BATCH_SIZE,
                        shuffle=True, callbacks=[stop], verbose=0)
    best = int(np.argmin(history.history["val_loss"])) + 1
    log.info("seed %d: best epoch %d of %d, val loss %.4f", seed, best, len(history.history["val_loss"]),
             min(history.history["val_loss"]))
    return model


# --------------------------------------------------
# 4. Evaluation and the decision rule
# --------------------------------------------------

def lstm_decision(val_metrics: pd.DataFrame) -> dict:
    """
    The rule from the module docstring. `val_metrics` is the validation part of the metrics table (both references).
    The LSTM must beat ridge_last AND har, for both horizons, with the upper end of the interval below 1.0.
    (Beating ridge_last alone is not enough if ridge_last itself happens to be a weak model on some data.)
    """
    verdict = {}
    for task in TASKS:
        ok = True
        for ref in ("ridge_last", "har"):
            row = val_metrics[(val_metrics["task"] == task) & (val_metrics["reference"] == ref)
                              & (val_metrics["model"] == "lstm_ens")].iloc[0]
            ok = ok and bool(row["ci_high"] < 1.0)
        verdict[task] = ok
    verdict["lstm_is_main"] = all(verdict[t] for t in TASKS)
    return verdict


def evaluate_all(df: pd.DataFrame, lstm_preds: dict, n_boot: int = ev.N_BOOT) -> pd.DataFrame:
    """
    Baselines plus the LSTM ensemble, each judged against HAR and against ridge_last, for val and test.
    `df` must be sorted by Ticker and Date with the default index, because lstm_preds is keyed by row label.
    """
    assert df.index.equals(pd.RangeIndex(len(df))), "df needs the default index"
    assert df.equals(df.sort_values(["Ticker", "Date"]).reset_index(drop=True)), "df must be sorted by Ticker, Date"
    df = ev.add_har_components(df)
    tables = []
    for task, y_col in zip(TASKS, Y_COLUMNS):
        horizon = ev.TASKS[task][1]
        preds = ev.vol_baselines(df, y_col)
        preds["lstm_ens"] = pd.Series(lstm_preds[task])
        for ref in ("har", "ridge_last"):
            for split in ev.EVAL_SPLITS:
                t = ev.evaluate(df, preds, y_col, split, horizon, ref, n_boot)
                t.insert(0, "task", task)
                t.insert(1, "reference", ref)
                tables.append(t)
    return pd.concat(tables, ignore_index=True)


# --------------------------------------------------
# 5. Main
# --------------------------------------------------

def main() -> None:
    import keras

    parser = argparse.ArgumentParser(description="Train the pooled volatility LSTM (lstm_pool_v2).")
    parser.add_argument("--features", type=Path, default=FEATURES_FILE)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--n-boot", type=int, default=ev.N_BOOT, help="bootstrap resamples (fewer = faster trials)")
    args = parser.parse_args()

    if not args.features.exists():
        raise FileNotFoundError(f"{args.features} not found. Run build_features_v2.py first.")
    df = pd.read_csv(args.features, parse_dates=["Date", "target_date10", "target_date21"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    feature_cols = select_feature_columns(df.columns)
    log.info("%d features: %s", len(feature_cols), feature_cols)

    scaler = fit_scaler(df, feature_cols)
    x = {}
    idx = {}
    for split in ("train", "val", "test"):
        x[split], idx[split] = make_windows(df, feature_cols, scaler, [split])
        log.info("%s: %d windows", split, len(idx[split]))

    rel = {s: relative_targets(df, idx[s]) for s in idx}
    y_mean, y_std = rel["train"].mean(axis=0), rel["train"].std(axis=0)
    y = {s: ((rel[s] - y_mean) / y_std).astype(np.float32) for s in rel}

    args.model_dir.mkdir(parents=True, exist_ok=True)
    models = []
    for seed in range(args.seeds):
        model = train_seed(seed, x["train"], y["train"], x["val"], y["val"], args.epochs, args.units)
        model.save(args.model_dir / f"{MODEL_VERSION}_s{seed}.keras")
        models.append(model)

    # Predictions for val and test: average the seeds in standardized space, then add the stock's level back.
    lstm_preds = {t: {} for t in TASKS}
    pred_rows = []
    for split in ev.EVAL_SPLITS:
        seeds_out = np.stack([m.predict(x[split], batch_size=1024, verbose=0) for m in models])    # (seeds, n, 2)
        level = df.loc[idx[split], LEVEL_COLUMN].to_numpy(dtype=np.float64)
        ens = to_log_vol(seeds_out.mean(axis=0), level, y_mean, y_std)
        for k, task in enumerate(TASKS):
            lstm_preds[task].update(dict(zip(idx[split], ens[:, k])))
        part = df.loc[idx[split], ["Date", "Ticker", "split"] + Y_COLUMNS].copy()
        for k, task in enumerate(TASKS):
            part[f"lstm_{task}"] = ens[:, k]
        pred_rows.append(part)

    meta = {
        "model_version": MODEL_VERSION, "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_seeds": args.seeds, "seq_len": SEQ_LEN, "units": args.units, "tasks": TASKS, "y_columns": Y_COLUMNS,
        "level_column": LEVEL_COLUMN, "feature_columns": feature_cols,
        "scaler_mean": scaler["mean"].tolist(), "scaler_std": scaler["std"].tolist(),
        "y_mean": y_mean.tolist(), "y_std": y_std.tolist(), "keras_version": keras.__version__,
        "n_train_windows": int(len(idx["train"])),
        "train_dates": [str(df.loc[df["split"] == "train", "Date"].min().date()),
                        str(df.loc[df["split"] == "train", "Date"].max().date())],
    }
    (args.model_dir / f"{MODEL_VERSION}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    metrics = evaluate_all(df, lstm_preds, args.n_boot)
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.pred_dir / "pool_v2_metrics.csv", index=False)
    pd.concat(pred_rows).to_csv(args.pred_dir / "pool_v2_predictions.csv", index=False)

    show = ["model", "rmse", "rmse_vs_ref", "ci_low", "ci_high", "bias"]
    verdict = lstm_decision(metrics[metrics["split"] == "val"])

    print("\n=== VALIDATION (decision rule) ===")
    for task in TASKS:
        for ref in ("har", "ridge_last"):
            t = metrics[(metrics["task"] == task) & (metrics["split"] == "val") & (metrics["reference"] == ref)]
            first = t.iloc[0]
            print(f"\n{task} | val | reference: {ref} | {first['n_dates']} dates, about {first['independent_windows']} "
                  f"independent windows")
            print(t[show].round(4).to_string(index=False))
    print(f"\nRule: LSTM beats ridge_last and har with an interval below 1.0 -> vol10: {verdict['vol10']}, "
          f"vol21: {verdict['vol21']}")
    print(f"Main v2 model: {'lstm_pool_v2' if verdict['lstm_is_main'] else 'ridge_last (the LSTM is a comparison)'}")

    print("\n=== TEST (looked at once) ===")
    for task in TASKS:
        for ref in ("har", "ridge_last"):
            t = metrics[(metrics["task"] == task) & (metrics["split"] == "test") & (metrics["reference"] == ref)]
            print(f"\n{task} | test | reference: {ref}")
            print(t[show].round(4).to_string(index=False))
    print(f"\nSaved models to {args.model_dir} and tables to {args.pred_dir}")


if __name__ == "__main__":
    main()
