# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

This project uses a Conda environment named `fx_modeling`:
- Python interpreter: `/Users/mitsuru_urushibata/opt/anaconda3/envs/fx_modeling/bin/python`
- Activate with: `conda activate fx_modeling`

Key libraries: `yfinance`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

## Running Notebooks

Launch Jupyter and open notebooks in `source/modeling/`:
```
conda activate fx_modeling
jupyter notebook source/modeling/
```

## Project Architecture

This is a USD/JPY FX trading research project implemented entirely in Jupyter notebooks. The two notebooks follow the same pipeline:

### Notebooks
- `000_FX_usd_jpy.ipynb` — uses **Open** price for target calculation
- `000_FX_usd_jpy_close.ipynb` — uses **Close** price for target calculation (more refined simulation)

### Pipeline (same in both notebooks)
1. **Data**: Downloads USDJPY=X daily OHLCV via `yfinance` (2021-01-01 to present)
2. **Features**: MAs (5/21/75), price-MA divergence, MA slopes, ATR_14, RSI_14, daily returns/pips
3. **Target**: `Target_Next_Pips` — next day's price move in pips (1 pip = 0.01)
4. **Model**: `RandomForestRegressor` (500 trees, max_depth=6, min_samples_leaf=30, max_features=0.7)
5. **Split**: 70% train / 30% test
6. **Backtest**: Entry if |predicted pips| ≥ threshold (default 15 pips), 1-day hold, 0.4–0.6 pip spread cost

### Key Design Choices
- Shallow trees (`max_depth=6`) and large `min_samples_leaf=30` are intentional to reduce overfitting
- The 15-pip entry threshold filters ~90% of signals to select only high-confidence trades
- Transaction costs (spread) are included in P&L simulation
