"""
Swarm-Calibrated Ordinal Forests (SC-OF)
Final reproducible code for Applied Soft Computing manuscript.

This script downloads public Binance 5-minute kline data, constructs technical and
ordinal features, evaluates the proposed SC-OF model with purged walk-forward
validation, applies PSO-based execution calibration, and exports all CSV tables
and figures required for the manuscript.

Run:
    python main.py
"""

import os
import io
import zipfile
import itertools
import warnings
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

CONFIG = {
    "symbols": ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
    "interval": "5m",

    # 2024 is used for manageable execution and matches the manuscript experiment.
    # To extend the final study, change start_year/start_month to 2023/1.
    "start_year": 2024,
    "start_month": 1,
    "end_year": 2024,
    "end_month": 12,

    "bars_per_day": 288,
    "periods_per_year": 365 * 24 * 12,

    "train_days": 60,
    "validation_days": 14,
    "test_days": 14,
    "purge_bars": 12,

    "transaction_cost_grid": [0.0002, 0.0005, 0.0010, 0.0020],

    "tree_max_depth": 7,
    "tree_min_leaf": 40,
    "forest_trees": 180,
    "forest_max_depth": 9,
    "forest_min_leaf": 35,

    "pso_particles": 18,
    "pso_iterations": 24,
    "pso_lambda_drawdown": 1.50,

    "random_seed": 42,
    "output_dir": "ASOC_Final_SC_OF_Results"
}

np.random.seed(CONFIG["random_seed"])


# ============================================================
# 2. BINANCE DATA
# ============================================================

def month_range(start_year, start_month, end_year, end_month):
    months = []
    y, m = start_year, start_month
    while (y < end_year) or (y == end_year and m <= end_month):
        months.append((y, m))
        m += 1
        if m == 13:
            y += 1
            m = 1
    return months


def download_binance_month(symbol, interval, year, month):
    ym = f"{year}-{month:02d}"
    url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"
    response = requests.get(url, timeout=60)
    if response.status_code != 200:
        print(f"Skipped unavailable file: {symbol} {ym}")
        return None

    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        csv_name = z.namelist()[0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, header=None)

    df.columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "num_trades",
        "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
    ]
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", errors="coerce")
    keep_cols = [
        "datetime", "open", "high", "low", "close", "volume",
        "quote_volume", "num_trades", "taker_buy_base_volume", "taker_buy_quote_volume"
    ]
    df = df[keep_cols].copy()
    for col in keep_cols:
        if col != "datetime":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    df["symbol"] = symbol
    return df


def download_binance_dataset(symbol, interval, start_year, start_month, end_year, end_month):
    parts = []
    for y, m in tqdm(month_range(start_year, start_month, end_year, end_month), desc=f"Downloading {symbol}"):
        part = download_binance_month(symbol, interval, y, m)
        if part is not None and len(part) > 0:
            parts.append(part)
    if not parts:
        raise RuntimeError(f"No data downloaded for {symbol}")
    df = pd.concat(parts, axis=0, ignore_index=True)
    return df.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def atr(df, window=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def ordinal_pattern_ids(values, m=3):
    values = np.asarray(values, dtype=float)
    perms = list(itertools.permutations(range(m)))
    perm_to_id = {p: i for i, p in enumerate(perms)}
    out = np.full(len(values), np.nan)
    for i in range(m - 1, len(values)):
        window = values[i - m + 1:i + 1]
        if np.any(~np.isfinite(window)):
            continue
        ranks = tuple(np.argsort(np.argsort(window)))
        out[i] = perm_to_id.get(ranks, np.nan)
    return out


def add_features(df):
    df = df.copy()

    df["ret_1"] = df["close"].pct_change()
    df["logret_1"] = np.log(df["close"]).diff()
    df["next_ret"] = df["close"].pct_change().shift(-1)
    df["target"] = (df["next_ret"] > 0).astype(int)

    df["hl_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-12)
    df["oc_ret"] = (df["close"] - df["open"]) / (df["open"] + 1e-12)

    df["volume_log"] = np.log1p(df["volume"])
    df["volume_change"] = df["volume_log"].diff()
    df["volume_z"] = (df["volume_log"] - df["volume_log"].rolling(48).mean()) / (df["volume_log"].rolling(48).std() + 1e-12)

    df["quote_volume_log"] = np.log1p(df["quote_volume"])
    df["trades_log"] = np.log1p(df["num_trades"])
    df["buy_pressure"] = df["taker_buy_base_volume"] / (df["volume"] + 1e-12)

    df["sma_12"] = df["close"].rolling(12).mean()
    df["sma_48"] = df["close"].rolling(48).mean()
    df["sma_ratio_12"] = df["close"] / (df["sma_12"] + 1e-12) - 1
    df["sma_ratio_48"] = df["close"] / (df["sma_48"] + 1e-12) - 1

    df["ema_12"] = ema(df["close"], 12)
    df["ema_26"] = ema(df["close"], 26)
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = ema(df["macd"], 9)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["rsi_14"] = rsi(df["close"], 14)
    df["atr_14"] = atr(df, 14)
    df["atr_norm"] = df["atr_14"] / (df["close"] + 1e-12)

    df["realized_vol_12"] = df["logret_1"].rolling(12).std()
    df["realized_vol_48"] = df["logret_1"].rolling(48).std()

    df["swing_high"] = (df["high"] == df["high"].rolling(11, center=True).max()).astype(float)
    df["swing_low"] = (df["low"] == df["low"].rolling(11, center=True).min()).astype(float)

    ordinal_sources = ["close", "ret_1", "volume_log", "rsi_14", "macd_hist", "atr_norm", "buy_pressure"]
    for col in ordinal_sources:
        df[f"ord_{col}"] = ordinal_pattern_ids(df[col].values, m=3)

    technical_features = [
        "ret_1", "logret_1", "hl_range", "oc_ret",
        "volume_change", "volume_z", "quote_volume_log", "trades_log", "buy_pressure",
        "sma_ratio_12", "sma_ratio_48", "macd", "macd_signal", "macd_hist",
        "rsi_14", "atr_norm", "realized_vol_12", "realized_vol_48",
        "swing_high", "swing_low"
    ]
    ordinal_features = [
        "ord_close", "ord_ret_1", "ord_volume_log", "ord_rsi_14",
        "ord_macd_hist", "ord_atr_norm", "ord_buy_pressure"
    ]
    all_features = technical_features + ordinal_features
    df = df.dropna(subset=all_features + ["target", "next_ret"]).reset_index(drop=True)
    return df, technical_features, ordinal_features, all_features


# ============================================================
# 4. MODELS
# ============================================================

def make_rf(seed, config):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=config["forest_trees"], max_depth=config["forest_max_depth"],
            min_samples_leaf=config["forest_min_leaf"], class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed
        ))
    ])


def make_et(seed, config):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(
            n_estimators=config["forest_trees"], max_depth=config["forest_max_depth"],
            min_samples_leaf=config["forest_min_leaf"], class_weight="balanced",
            n_jobs=-1, random_state=seed
        ))
    ])


def make_odt(seed, config):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", DecisionTreeClassifier(
            max_depth=config["tree_max_depth"], min_samples_leaf=config["tree_min_leaf"],
            class_weight="balanced", random_state=seed
        ))
    ])


def make_lr(seed):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=seed))
    ])


def make_hgb(seed):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(max_iter=160, learning_rate=0.05, max_leaf_nodes=31, random_state=seed))
    ])


def predict_proba_safe(model, X):
    probs = model.predict_proba(X)
    if probs.shape[1] == 1:
        return np.full(len(X), 0.5)
    return probs[:, 1]


def safe_auc(y, p):
    try:
        return roc_auc_score(y, p)
    except Exception:
        return 0.5


def fit_sc_of(X_fit, y_fit, X_val, y_val, seed, config):
    """Validation-weighted ordinal forest combining Random Forest and Extra Trees."""
    rf = make_rf(seed, config)
    et = make_et(seed + 777, config)
    rf.fit(X_fit, y_fit)
    et.fit(X_fit, y_fit)
    p_rf = predict_proba_safe(rf, X_val)
    p_et = predict_proba_safe(et, X_val)

    best_w = 0.5
    best_auc = -np.inf
    for w in np.linspace(0, 1, 21):
        p_mix = w * p_rf + (1 - w) * p_et
        auc = safe_auc(y_val, p_mix)
        if auc > best_auc:
            best_auc = auc
            best_w = float(w)
    return {"rf": rf, "et": et, "weight_rf": best_w, "validation_auc": best_auc}


def refit_sc_of_for_test(X_train, y_train, seed, config, weight_rf):
    rf = make_rf(seed, config)
    et = make_et(seed + 777, config)
    rf.fit(X_train, y_train)
    et.fit(X_train, y_train)
    return {"rf": rf, "et": et, "weight_rf": weight_rf}


def predict_sc_of(model_pack, X):
    p_rf = predict_proba_safe(model_pack["rf"], X)
    p_et = predict_proba_safe(model_pack["et"], X)
    w = model_pack["weight_rf"]
    return w * p_rf + (1 - w) * p_et


# ============================================================
# 5. BACKTESTING AND METRICS
# ============================================================

def max_drawdown(equity):
    equity = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(equity)
    dd = equity / (peak + 1e-12) - 1.0
    return abs(dd.min()), dd


def performance_metrics(strategy_returns, periods_per_year):
    r = np.asarray(strategy_returns, dtype=float)
    r = r[np.isfinite(r)]
    equity = np.cumprod(1 + r)
    total_return = equity[-1] - 1
    annual_return = (1 + total_return) ** (periods_per_year / max(len(r), 1)) - 1
    annual_volatility = np.std(r) * np.sqrt(periods_per_year)
    sharpe = (np.mean(r) / (np.std(r) + 1e-12)) * np.sqrt(periods_per_year)
    downside = r[r < 0]
    sortino = np.nan
    if len(downside) > 2:
        sortino = (np.mean(r) / (np.std(downside) + 1e-12)) * np.sqrt(periods_per_year)
    mdd, _ = max_drawdown(equity)
    calmar = annual_return / (mdd + 1e-12)
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
    }


def backtest_probabilities(probs, next_returns, threshold=0.55, trailing_stop=0.01,
                           exposure=1.0, transaction_cost=0.0005, mode="long_short"):
    probs = np.asarray(probs, dtype=float)
    next_returns = np.asarray(next_returns, dtype=float)
    positions = np.zeros(len(probs))
    if mode == "long_only":
        positions[probs >= threshold] = exposure
    elif mode == "long_short":
        positions[probs >= threshold] = exposure
        positions[probs <= (1.0 - threshold)] = -exposure
    else:
        raise ValueError("mode must be long_only or long_short")

    raw_returns = positions * next_returns
    stopped_returns = raw_returns.copy()
    long_stop = (positions > 0) & (next_returns < -trailing_stop)
    short_stop = (positions < 0) & (next_returns > trailing_stop)
    stopped_returns[long_stop] = -trailing_stop * abs(exposure)
    stopped_returns[short_stop] = -trailing_stop * abs(exposure)
    position_change = np.abs(np.diff(np.r_[0, positions]))
    costs = transaction_cost * position_change
    final_returns = stopped_returns - costs
    return {
        "returns": final_returns,
        "positions": positions,
        "trades": int(np.sum(position_change > 0)),
        "turnover": float(np.sum(position_change)),
        "exposure_rate": float(np.mean(positions != 0)),
    }


def classification_metrics(y_true, probs):
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "roc_auc": safe_auc(y_true, probs),
    }


# ============================================================
# 6. PSO CALIBRATION
# ============================================================

def pso_calibrate(probs_val, returns_val, transaction_cost, periods_per_year, mode,
                  particles, iterations, lambda_drawdown, seed):
    rng = np.random.default_rng(seed)
    lower = np.array([0.50, 0.001, 0.25])
    upper = np.array([0.72, 0.035, 1.00])
    dim = 3
    x = lower + rng.random((particles, dim)) * (upper - lower)
    v = rng.normal(0, 0.05, size=(particles, dim)) * (upper - lower)
    pbest = x.copy()
    pbest_score = np.full(particles, -np.inf)
    gbest = x[0].copy()
    gbest_score = -np.inf
    convergence = []

    def fitness(params):
        threshold, stop_loss, exposure = params
        bt = backtest_probabilities(
            probs_val, returns_val, threshold=threshold, trailing_stop=stop_loss,
            exposure=exposure, transaction_cost=transaction_cost, mode=mode
        )
        met = performance_metrics(bt["returns"], periods_per_year)
        return (
            met["total_return"]
            - lambda_drawdown * met["max_drawdown"]
            + 0.05 * np.nan_to_num(met["sharpe"], nan=0.0)
            - 0.02 * bt["turnover"] / max(len(returns_val), 1)
        )

    w = 0.729
    c1 = 1.494
    c2 = 1.494
    for _ in range(iterations):
        for i in range(particles):
            score = fitness(x[i])
            if score > pbest_score[i]:
                pbest_score[i] = score
                pbest[i] = x[i].copy()
            if score > gbest_score:
                gbest_score = score
                gbest = x[i].copy()
        r1 = rng.random((particles, dim))
        r2 = rng.random((particles, dim))
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        x = np.clip(x + v, lower, upper)
        convergence.append(gbest_score)
    return {
        "threshold": float(gbest[0]),
        "trailing_stop": float(gbest[1]),
        "exposure": float(gbest[2]),
        "fitness": float(gbest_score),
        "convergence": convergence,
    }


# ============================================================
# 7. WALK-FORWARD EXPERIMENT
# ============================================================

def run_symbol_experiment(df, technical_features, all_features, symbol, config):
    train_size = config["train_days"] * config["bars_per_day"]
    val_size = config["validation_days"] * config["bars_per_day"]
    test_size = config["test_days"] * config["bars_per_day"]
    purge = config["purge_bars"]
    min_required = train_size + purge + test_size
    if len(df) < min_required:
        raise RuntimeError(f"Not enough rows for {symbol}. Rows={len(df)}, required={min_required}")

    window_rows, class_rows, equity_rows, pso_rows, weight_rows = [], [], [], [], []
    start = 0
    window_id = 0
    total_windows = (len(df) - min_required) // test_size + 1
    print(f"\nRunning {symbol}: {total_windows} walk-forward windows")

    with tqdm(total=total_windows, desc=f"Walk-forward {symbol}") as pbar:
        while start + min_required <= len(df):
            train_start = start
            train_end = start + train_size
            test_start = train_end + purge
            test_end = test_start + test_size
            train_df = df.iloc[train_start:train_end].copy()
            test_df = df.iloc[test_start:test_end].copy()
            fit_df = train_df.iloc[:-val_size].copy()
            val_df = train_df.iloc[-val_size:].copy()

            y_fit = fit_df["target"].values
            y_val = val_df["target"].values
            y_train = train_df["target"].values
            y_test = test_df["target"].values
            ret_val = val_df["next_ret"].values
            ret_test = test_df["next_ret"].values
            dt_test = test_df["datetime"].values
            seed = config["random_seed"] + window_id

            X_fit_all = fit_df[all_features].values
            X_val_all = val_df[all_features].values
            X_train_all = train_df[all_features].values
            X_test_all = test_df[all_features].values

            model_specs = []
            sc_of_val = fit_sc_of(X_fit_all, y_fit, X_val_all, y_val, seed, config)
            sc_of_test = refit_sc_of_for_test(X_train_all, y_train, seed, config, sc_of_val["weight_rf"])
            model_specs.append({
                "name": "SC-OF Proposed",
                "probs_val": predict_sc_of(sc_of_val, X_val_all),
                "probs_test": predict_sc_of(sc_of_test, X_test_all),
                "weight_rf": sc_of_val["weight_rf"],
                "validation_auc": sc_of_val["validation_auc"],
            })
            weight_rows.append({
                "symbol": symbol,
                "window_id": window_id,
                "weight_rf": sc_of_val["weight_rf"],
                "weight_et": 1.0 - sc_of_val["weight_rf"],
                "validation_auc": sc_of_val["validation_auc"],
            })

            baseline_builders = [
                ("SC-ORF Ablation", make_rf(seed, config), all_features),
                ("SC-OET Ablation", make_et(seed, config), all_features),
                ("SC-ODT Ablation", make_odt(seed, config), all_features),
                ("Technical RF", make_rf(seed + 10, config), technical_features),
                ("Technical ET", make_et(seed + 20, config), technical_features),
                ("Logistic Regression", make_lr(seed + 30), all_features),
                ("HistGradientBoosting", make_hgb(seed + 40), all_features),
            ]

            for name, model, feat_cols in baseline_builders:
                X_fit = fit_df[feat_cols].values
                X_val = val_df[feat_cols].values
                X_train = train_df[feat_cols].values
                X_test = test_df[feat_cols].values
                val_model = clone(model)
                test_model = clone(model)
                val_model.fit(X_fit, y_fit)
                test_model.fit(X_train, y_train)
                probs_val = predict_proba_safe(val_model, X_val)
                probs_test = predict_proba_safe(test_model, X_test)
                model_specs.append({
                    "name": name,
                    "probs_val": probs_val,
                    "probs_test": probs_test,
                    "weight_rf": np.nan,
                    "validation_auc": safe_auc(y_val, probs_val),
                })

            for spec in model_specs:
                cls = classification_metrics(y_test, spec["probs_test"])
                class_rows.append({
                    "symbol": symbol,
                    "window_id": window_id,
                    "model": spec["name"],
                    "validation_auc": spec["validation_auc"],
                    "weight_rf": spec["weight_rf"],
                    **cls,
                })
                for cost in config["transaction_cost_grid"]:
                    for mode in ["long_only", "long_short"]:
                        pso = pso_calibrate(
                            probs_val=spec["probs_val"], returns_val=ret_val,
                            transaction_cost=cost, periods_per_year=config["periods_per_year"],
                            mode=mode, particles=config["pso_particles"],
                            iterations=config["pso_iterations"],
                            lambda_drawdown=config["pso_lambda_drawdown"], seed=seed,
                        )
                        bt = backtest_probabilities(
                            probs=spec["probs_test"], next_returns=ret_test,
                            threshold=pso["threshold"], trailing_stop=pso["trailing_stop"],
                            exposure=pso["exposure"], transaction_cost=cost, mode=mode,
                        )
                        met = performance_metrics(bt["returns"], config["periods_per_year"])
                        window_rows.append({
                            "symbol": symbol,
                            "window_id": window_id,
                            "model": spec["name"],
                            "variant": f"PSO_{mode}",
                            "transaction_cost": cost,
                            "test_start": str(pd.to_datetime(dt_test[0])),
                            "test_end": str(pd.to_datetime(dt_test[-1])),
                            "threshold": pso["threshold"],
                            "trailing_stop": pso["trailing_stop"],
                            "exposure": pso["exposure"],
                            "trades": bt["trades"],
                            "turnover": bt["turnover"],
                            "exposure_rate": bt["exposure_rate"],
                            **met,
                        })
                        for i in range(len(bt["returns"])):
                            equity_rows.append({
                                "symbol": symbol,
                                "window_id": window_id,
                                "datetime": pd.to_datetime(dt_test[i]),
                                "model": spec["name"],
                                "variant": f"PSO_{mode}",
                                "transaction_cost": cost,
                                "strategy_return": bt["returns"][i],
                                "position": bt["positions"][i],
                            })
                        if spec["name"] == "SC-OF Proposed" and cost == 0.0005 and mode == "long_short":
                            for it, fit_val in enumerate(pso["convergence"]):
                                pso_rows.append({
                                    "symbol": symbol,
                                    "window_id": window_id,
                                    "model": spec["name"],
                                    "variant": f"PSO_{mode}",
                                    "transaction_cost": cost,
                                    "iteration": it + 1,
                                    "best_fitness": fit_val,
                                })

            # Static ODT fixed execution baseline.
            static_model = make_odt(seed, config)
            static_model.fit(X_train_all, y_train)
            probs_static = predict_proba_safe(static_model, X_test_all)
            for cost in config["transaction_cost_grid"]:
                for mode in ["long_only", "long_short"]:
                    bt_static = backtest_probabilities(
                        probs_static, ret_test, threshold=0.55, trailing_stop=0.01,
                        exposure=1.0, transaction_cost=cost, mode=mode,
                    )
                    met_static = performance_metrics(bt_static["returns"], config["periods_per_year"])
                    window_rows.append({
                        "symbol": symbol,
                        "window_id": window_id,
                        "model": "Static ODT Fixed",
                        "variant": f"Fixed_{mode}",
                        "transaction_cost": cost,
                        "test_start": str(pd.to_datetime(dt_test[0])),
                        "test_end": str(pd.to_datetime(dt_test[-1])),
                        "threshold": 0.55,
                        "trailing_stop": 0.01,
                        "exposure": 1.0,
                        "trades": bt_static["trades"],
                        "turnover": bt_static["turnover"],
                        "exposure_rate": bt_static["exposure_rate"],
                        **met_static,
                    })
                    for i in range(len(bt_static["returns"])):
                        equity_rows.append({
                            "symbol": symbol,
                            "window_id": window_id,
                            "datetime": pd.to_datetime(dt_test[i]),
                            "model": "Static ODT Fixed",
                            "variant": f"Fixed_{mode}",
                            "transaction_cost": cost,
                            "strategy_return": bt_static["returns"][i],
                            "position": bt_static["positions"][i],
                        })

            # Buy-and-hold baseline.
            for cost in config["transaction_cost_grid"]:
                bh_returns = ret_test.copy()
                bh_returns[0] -= cost
                bh_met = performance_metrics(bh_returns, config["periods_per_year"])
                window_rows.append({
                    "symbol": symbol,
                    "window_id": window_id,
                    "model": "Buy-and-Hold",
                    "variant": "Long_Only",
                    "transaction_cost": cost,
                    "test_start": str(pd.to_datetime(dt_test[0])),
                    "test_end": str(pd.to_datetime(dt_test[-1])),
                    "threshold": np.nan,
                    "trailing_stop": np.nan,
                    "exposure": 1.0,
                    "trades": 1,
                    "turnover": 1.0,
                    "exposure_rate": 1.0,
                    **bh_met,
                })
                for i in range(len(ret_test)):
                    equity_rows.append({
                        "symbol": symbol,
                        "window_id": window_id,
                        "datetime": pd.to_datetime(dt_test[i]),
                        "model": "Buy-and-Hold",
                        "variant": "Long_Only",
                        "transaction_cost": cost,
                        "strategy_return": bh_returns[i],
                        "position": 1.0,
                    })

            window_id += 1
            start += test_size
            pbar.update(1)

    return (pd.DataFrame(window_rows), pd.DataFrame(class_rows), pd.DataFrame(equity_rows),
            pd.DataFrame(pso_rows), pd.DataFrame(weight_rows))


# ============================================================
# 8. SUMMARY TABLES
# ============================================================

def summarize_window_metrics(window_df):
    summary = window_df.groupby(["symbol", "model", "variant", "transaction_cost"]).agg({
        "total_return": ["mean", "std"],
        "sharpe": ["mean", "std"],
        "sortino": ["mean", "std"],
        "max_drawdown": ["mean", "std"],
        "calmar": ["mean", "std"],
        "trades": ["mean", "sum"],
        "turnover": ["mean", "sum"],
        "exposure_rate": ["mean", "std"],
    })
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


def classification_summary(class_df):
    summary = class_df.groupby(["symbol", "model"]).agg({
        "accuracy": ["mean", "std"],
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "f1": ["mean", "std"],
        "roc_auc": ["mean", "std"],
        "validation_auc": ["mean", "std"],
    })
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


def total_oos_performance(equity_df, periods_per_year):
    rows = []
    for keys, sub in equity_df.groupby(["symbol", "model", "variant", "transaction_cost"]):
        symbol, model, variant, cost = keys
        sub = sub.sort_values("datetime")
        r = sub["strategy_return"].values
        equity = np.cumprod(1 + r)
        mdd, _ = max_drawdown(equity)
        rows.append({
            "symbol": symbol,
            "model": model,
            "variant": variant,
            "transaction_cost": cost,
            "total_out_of_sample_return": equity[-1] - 1,
            "total_max_drawdown": mdd,
            "full_oos_sharpe": (np.mean(r) / (np.std(r) + 1e-12)) * np.sqrt(periods_per_year),
            "n_observations": len(r),
        })
    return pd.DataFrame(rows)


def wilcoxon_tests(window_df, proposed_model="SC-OF Proposed", proposed_variant="PSO_long_short"):
    rows = []
    for symbol in sorted(window_df["symbol"].unique()):
        for cost in sorted(window_df["transaction_cost"].unique()):
            sub = window_df[(window_df["symbol"] == symbol) & (window_df["transaction_cost"] == cost)]
            proposed = sub[(sub["model"] == proposed_model) & (sub["variant"] == proposed_variant)][["window_id", "total_return"]].rename(columns={"total_return": "proposed_return"})
            for model in sorted(sub["model"].unique()):
                for variant in sorted(sub[sub["model"] == model]["variant"].unique()):
                    if model == proposed_model and variant == proposed_variant:
                        continue
                    base = sub[(sub["model"] == model) & (sub["variant"] == variant)][["window_id", "total_return"]].rename(columns={"total_return": "baseline_return"})
                    merged = proposed.merge(base, on="window_id", how="inner")
                    if len(merged) >= 3:
                        try:
                            stat, p = wilcoxon(merged["proposed_return"], merged["baseline_return"], alternative="greater")
                        except Exception:
                            stat, p = np.nan, np.nan
                    else:
                        stat, p = np.nan, np.nan
                    rows.append({
                        "symbol": symbol,
                        "transaction_cost": cost,
                        "comparison": f"{proposed_model} {proposed_variant} vs {model} {variant}",
                        "n_windows": len(merged),
                        "proposed_mean_return": merged["proposed_return"].mean(),
                        "baseline_mean_return": merged["baseline_return"].mean(),
                        "wilcoxon_statistic": stat,
                        "p_value_one_sided": p,
                    })
    return pd.DataFrame(rows)


# ============================================================
# 9. FIGURES
# ============================================================

def plot_equity(equity_df, symbol, cost, output_dir):
    selected = [
        ("SC-OF Proposed", "PSO_long_short"),
        ("SC-ORF Ablation", "PSO_long_short"),
        ("SC-OET Ablation", "PSO_long_short"),
        ("SC-ODT Ablation", "PSO_long_short"),
        ("Static ODT Fixed", "Fixed_long_short"),
        ("Buy-and-Hold", "Long_Only"),
    ]
    plt.figure(figsize=(12, 6))
    for model, variant in selected:
        sub = equity_df[(equity_df["symbol"] == symbol) & (equity_df["transaction_cost"] == cost) &
                        (equity_df["model"] == model) & (equity_df["variant"] == variant)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("datetime")
        equity = np.cumprod(1 + sub["strategy_return"].values)
        plt.plot(sub["datetime"].values, equity, linewidth=1.4, label=model)
    plt.xlabel("Date")
    plt.ylabel("Cumulative Equity")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    path = Path(output_dir) / f"equity_SC_OF_{symbol}_cost_{cost}.png"
    plt.savefig(path, dpi=300)
    plt.close()


def plot_cost_sensitivity(total_df, symbol, output_dir):
    selected = [
        ("SC-OF Proposed", "PSO_long_short"),
        ("SC-ORF Ablation", "PSO_long_short"),
        ("SC-OET Ablation", "PSO_long_short"),
        ("SC-ODT Ablation", "PSO_long_short"),
        ("Buy-and-Hold", "Long_Only"),
    ]
    plt.figure(figsize=(9, 5))
    for model, variant in selected:
        sub = total_df[(total_df["symbol"] == symbol) & (total_df["model"] == model) &
                       (total_df["variant"] == variant)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("transaction_cost")
        plt.plot(sub["transaction_cost"].values * 100, sub["total_out_of_sample_return"].values * 100,
                 marker="o", linewidth=1.5, label=model)
    plt.xlabel("Transaction Cost per Position Change (%)")
    plt.ylabel("Total Out-of-Sample Return (%)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    path = Path(output_dir) / f"cost_sensitivity_SC_OF_{symbol}.png"
    plt.savefig(path, dpi=300)
    plt.close()


def plot_pso_convergence(pso_df, symbol, output_dir):
    sub = pso_df[(pso_df["symbol"] == symbol) & (pso_df["window_id"] == 0)].copy()
    if sub.empty:
        return
    plt.figure(figsize=(8, 5))
    plt.plot(sub["iteration"], sub["best_fitness"], marker="o", linewidth=1.4)
    plt.xlabel("PSO Iteration")
    plt.ylabel("Best Fitness")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = Path(output_dir) / f"pso_convergence_SC_OF_{symbol}.png"
    plt.savefig(path, dpi=300)
    plt.close()


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():
    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(exist_ok=True)
    raw_dir = output_dir / "raw_data"
    raw_dir.mkdir(exist_ok=True)

    all_window, all_class, all_equity, all_pso, all_weights = [], [], [], [], []

    for symbol in CONFIG["symbols"]:
        raw_path = raw_dir / f"{symbol}_{CONFIG['interval']}.csv"
        if raw_path.exists():
            df_raw = pd.read_csv(raw_path)
            df_raw["datetime"] = pd.to_datetime(df_raw["datetime"])
            print(f"Loaded cached data for {symbol}")
        else:
            df_raw = download_binance_dataset(
                symbol=symbol,
                interval=CONFIG["interval"],
                start_year=CONFIG["start_year"],
                start_month=CONFIG["start_month"],
                end_year=CONFIG["end_year"],
                end_month=CONFIG["end_month"],
            )
            df_raw.to_csv(raw_path, index=False)

        df_feat, technical_features, ordinal_features, all_features = add_features(df_raw)
        print(f"\n{symbol}")
        print(f"Raw rows: {len(df_raw):,}")
        print(f"Feature rows: {len(df_feat):,}")
        print(f"Technical features: {len(technical_features)}")
        print(f"Ordinal features: {len(ordinal_features)}")
        print(f"All features: {len(all_features)}")

        window_df, class_df, equity_df, pso_df, weight_df = run_symbol_experiment(
            df_feat, technical_features, all_features, symbol, CONFIG
        )
        all_window.append(window_df)
        all_class.append(class_df)
        all_equity.append(equity_df)
        all_pso.append(pso_df)
        all_weights.append(weight_df)

    window_df = pd.concat(all_window, ignore_index=True)
    class_df = pd.concat(all_class, ignore_index=True)
    equity_df = pd.concat(all_equity, ignore_index=True)
    pso_df = pd.concat(all_pso, ignore_index=True)
    weight_df = pd.concat(all_weights, ignore_index=True)

    summary_df = summarize_window_metrics(window_df)
    class_summary_df = classification_summary(class_df)
    total_df = total_oos_performance(equity_df, CONFIG["periods_per_year"])
    wilcoxon_df = wilcoxon_tests(window_df)

    # Save tables.
    window_df.to_csv(output_dir / "window_metrics_final.csv", index=False)
    class_df.to_csv(output_dir / "classification_windows_final.csv", index=False)
    equity_df.to_csv(output_dir / "equity_returns_final.csv", index=False)
    pso_df.to_csv(output_dir / "pso_convergence_final.csv", index=False)
    weight_df.to_csv(output_dir / "sc_of_validation_weights.csv", index=False)
    summary_df.to_csv(output_dir / "summary_window_level_final.csv", index=False)
    class_summary_df.to_csv(output_dir / "summary_classification_final.csv", index=False)
    total_df.to_csv(output_dir / "total_oos_performance_final.csv", index=False)
    wilcoxon_df.to_csv(output_dir / "wilcoxon_tests_final.csv", index=False)
    pd.Series(CONFIG).to_csv(output_dir / "experiment_config_final.csv")

    print("\nTOTAL OUT-OF-SAMPLE PERFORMANCE")
    print(total_df.sort_values(["symbol", "transaction_cost", "total_out_of_sample_return"],
                               ascending=[True, True, False]).head(30).to_string(index=False))
    print("\nCLASSIFICATION SUMMARY")
    print(class_summary_df.head(30).to_string(index=False))

    # Figures.
    for symbol in CONFIG["symbols"]:
        plot_equity(equity_df, symbol, 0.0005, output_dir)
        plot_cost_sensitivity(total_df, symbol, output_dir)
        plot_pso_convergence(pso_df, symbol, output_dir)

    # Zip outputs.
    zip_name = "ASOC_Final_SC_OF_Results.zip"
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(output_dir):
            for file in files:
                full_path = Path(root) / file
                arcname = full_path.relative_to(output_dir)
                z.write(full_path, arcname)
    print(f"\nDone. Results saved in: {output_dir}")
    print(f"Zipped results: {zip_name}")


if __name__ == "__main__":
    main()
