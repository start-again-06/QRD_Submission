For submission at Conference on Quant, Risk and Data (IIT Bombay)

# Volatility and Value-at-Risk Forecasting for the Indian Equity Market

Replication code for *One-Day-Ahead Volatility and Value-at-Risk Forecasting in the Indian Equity Market: Evidence from Implied, Range-Based and Machine Learning Approaches*.

## Overview

The scripts forecast one-day-ahead variance of the NIFTY 50 and NIFTY Bank indices using a range-based variance proxy (squared overnight return plus the Garman-Klass estimator). Seven models are compared: EWMA, GARCH(1,1) with Student-t errors, GJR-GARCH(1,1), HAR, HAR-L (adds negative returns), HAR-X (adds India VIX), and a random forest (RF-X) that uses the HAR-X inputs.

Forecasts are made on an expanding window. The first 500 observations are used for estimation, and models are re-estimated every 22 trading days. Forecast accuracy is assessed with QLIKE and MSE, Diebold-Mariano tests (Newey-West) and the Model Confidence Set (block bootstrap). Value-at-Risk and Expected Shortfall are obtained by filtered historical simulation and backtested with the Kupiec, Christoffersen and Fissler-Ziegel (FZ0) tests.

Forecasts outside the in-sample range are clipped to it (the "insanity filter"). The number of clipped values for each model is recorded under `nclip` in `results.json`.

## Files

| File | Purpose |
|---|---|
| `analysis.py` | Models, forecasts, loss functions, DM and MCS tests, VaR/ES backtests. Writes `results.json`, `nifty_data.csv`, `nifty_forecasts.csv`, `bank_data.csv` and `bank_forecasts.csv`. |
| `conv.py` | Sensitivity checks: HAR-X under re-estimation intervals of 1 to 252 days, and random forest under 10 to 500 trees. Writes `conv.json`. |
| `figs.py` | Produces Figures 1 to 5 (`fig1.pdf` to `fig5.pdf`). |
| `nifty50.csv`, `niftybank.csv`, `indiavix.csv` | Daily open, high, low and close data. |

## Requirements

Python 3 with `numpy`, `pandas`, `scipy`, `scikit-learn`, `arch` and `matplotlib`.

## Usage

Place all files in one folder and run the scripts in this order:

```bash
python analysis.py
python conv.py
python figs.py
```

The scripts read and write files in the current folder. `analysis.py` takes several minutes, mostly because of the random forest (300 trees, refitted every 22 trading days) and the MCS bootstrap. The random forest uses fixed seeds, so results should reproduce exactly on the same library versions.

## Data

The data come from [BennyThadikaran/eod2_data](https://github.com/BennyThadikaran/eod2_data) at commit `dfe18a4`, which cites National Stock Exchange (NSE) of India daily reports. The repository states that the dataset is not meant for backtesting, and it does not state an explicit licence. Check the figures against NSE's own historical data before reuse.

The sample runs from June 2014 to December 2026 (3,076 trading days). The out-of-sample period starts in 2018 (variable `OOS` in `analysis.py`) and includes 2,215 days.

## Reproducing the paper

Running the three scripts regenerates the figures and the numbers in `results.json` and `conv.json`. Table I (descriptive statistics) is computed from the data files, and Tables II to V come from `results.json`. The sensitivity results come from `conv.json`.

## Citation

APA (7th edition):

Mahapatra, A. (2027). *One-day-ahead volatility and value-at-risk forecasting in the Indian equity market: Evidence from implied, range-based and machine learning approaches* [Manuscript submitted for publication]. QRD Conference.

BibTeX:

```bibtex
@unpublished{mahapatra2027volatility,
  author = {Mahapatra, Anjan},
  title  = {One-Day-Ahead Volatility and Value-at-Risk Forecasting in the Indian Equity Market: Evidence from Implied, Range-Based and Machine Learning Approaches},
  note   = {Submitted to the QRD Conference},
  year   = {2027}
}
```

Update both entries once the paper is accepted and published.
