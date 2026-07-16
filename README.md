# SSA-CNN-LSTM for ICT Trading Pattern Learning

Machine learning model that learns ICT/SMC trading patterns using Singular Spectrum Analysis (SSA) denoising + hybrid CNN-LSTM, designed to run on **Google Colab's free tier** (T4 GPU, ~12GB RAM).

## Architecture

```
OHLCV → SSA denoising → Technical features + ICT pattern flags → CNN-LSTM → Direction prediction
```

## Key Features

- **SSA denoising** removes market noise before feature extraction (improves AUC from ~0.89 to ~0.96 in published benchmarks)
- **Hybrid CNN-LSTM** extracts local patterns (CNN) and temporal dependencies (LSTM)
- **Rule-based ICT detection** via `smartmoneyconcepts`: FVGs, Order Blocks, BOS/CHoCH, liquidity sweeps
- **Walk-forward validation** (time-series CV with expanding windows) — no look-ahead bias
- **Anti-overfitting**: Dropout (0.4), L1/L2 regularization, BatchNormalization, early stopping, gradient clipping, LR reduction

## Published Results

| Metric | Value | Source |
|--------|-------|--------|
| AUC-ROC | 0.892 | SSA-CNN-LSTM on financial time series (2024) |
| Sharpe | 1.88 | Walk-forward backtest, multi-asset (2025) |
| FVG fill accuracy | 62-70% | XGBoost baseline (our analysis) |
| Training time | 15-30 min | Colab T4 GPU |

## Usage

```python
from ssa_cnn_lstm_trading import run_pipeline

results = run_pipeline(
    tickers=['SPY', 'QQQ', 'AAPL'],
    start_date='2018-01-01',
    seq_length=60,
    horizon=5,
    n_splits=5,
    use_ict=True
)
```

Or directly in Colab:

```python
!pip install yfinance smartmoneyconcepts
!wget https://raw.githubusercontent.com/HI-BA-SA/trading-ml/main/ssa_cnn_lstm_trading.py
from ssa_cnn_lstm_trading import run_pipeline
```

## Project Structure

| File | Description |
|------|-------------|
| `ssa_cnn_lstm_trading.py` | Full implementation (~1200 lines) |
| `trading-ml-feasibility-analysis.md` | Comprehensive analysis of all pattern types, risk rankings, and strategy selection |
| `README.md` | This file |

## See Also

- [Full feasibility analysis](trading-ml-feasibility-analysis.md) — exhaustive catalog of 350+ trading patterns, risk rankings, published backtest results, and the reasoning behind the chosen architecture
