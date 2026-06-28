# Swarm-Calibrated Ordinal Forests (SC-OF)

This repository contains the final reproducible Python code for the manuscript:

**Swarm-Calibrated Ordinal Forests for Risk-Aware Forecasting in Non-Stationary Intraday Financial Time Series**

## Description

The code downloads public Binance 5-minute spot kline data, constructs technical and ordinal symbolic features, evaluates the proposed Swarm-Calibrated Ordinal Forests (SC-OF) framework using purged walk-forward validation, applies PSO-based execution calibration, and exports all result tables and figures.

## Main features

- Public Binance 5-minute OHLCV/kline data.
- Assets: BTCUSDT, ETHUSDT, BNBUSDT.
- Technical and ordinal symbolic feature construction.
- Validation-weighted random forest / extra trees ordinal ensemble.
- Particle swarm optimization for threshold, trailing stop, and exposure calibration.
- Purged walk-forward validation.
- Static ODT, single-tree ablation, ordinal-forest ablations, technical-feature-only baselines, logistic regression, histogram gradient boosting, and buy-and-hold comparisons.
- Transaction-cost sensitivity at 0.02%, 0.05%, 0.10%, and 0.20%.
- Wilcoxon signed-rank statistical tests.

## Installation

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install requirements:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script will create:

```text
ASOC_Final_SC_OF_Results/
ASOC_Final_SC_OF_Results.zip
```

## Output files

Main outputs include:

- `total_oos_performance_final.csv`
- `summary_classification_final.csv`
- `summary_window_level_final.csv`
- `wilcoxon_tests_final.csv`
- `sc_of_validation_weights.csv`
- `pso_convergence_final.csv`
- `equity_returns_final.csv`
- figures for equity curves, cost sensitivity, and PSO convergence

## Fast test settings

For a fast local test, edit `CONFIG` in `main.py`:

```python
"symbols": ["BTCUSDT"],
"transaction_cost_grid": [0.0005],
"pso_particles": 8,
"pso_iterations": 10,
```

After confirming that the code runs, return to the full manuscript settings.

## Data source

Public Binance data are downloaded from:

```text
https://data.binance.vision/
```

## Reproducibility note

The code uses public data and fixed random seeds. Minor differences can occur if library versions change.
