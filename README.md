# Bitcoin Price Forecasting with Streamlit, ARIMA, and Prophet

An end-to-end time series forecasting project for Bitcoin (BTC/USD) price prediction using classical statistical modeling and modern additive forecasting.

This project provides an interactive Streamlit dashboard where you can upload Bitcoin historical data, preprocess it into daily OHLC format, train forecasting models (ARIMA and Prophet), compare predictions against actual values via backtesting, and visualize results with confidence intervals.

## Features

- Interactive Streamlit dashboard for BTC forecasting workflows
- CSV upload support plus local dataset fallback (`btcusd_1-min_data.csv`)
- Data preprocessing pipeline from minute-level records to daily OHLC series
- Forecasting with two model families:
	- ARIMA (with stationarity check and order selection)
	- Prophet (trend + seasonal decomposition)
- Adjustable forecast horizon (7 to 120 days)
- Configurable confidence interval (80% to 99%)
- 80/20 backtesting with side-by-side actual vs predicted comparisons
- Evaluation with MAE and RMSE
- Plotly interactive visualizations and model performance cards

## Tech Stack

- Python 3.x
- Streamlit
- Pandas, NumPy
- Statsmodels (ARIMA)
- Prophet
- Scikit-learn (metrics)
- Plotly

## Dataset

This project uses a Bitcoin historical market dataset from Kaggle ((https://www.kaggle.com/datasets/imranbukhari/comprehensive-btcusd-1m-data)).


How the project uses it:

- Validates uploaded/raw schema
- Converts timestamps to datetime
- Resamples minute data into daily OHLC values for robust forecasting
- Handles missing values and indexing for stable model training

## Project Structure

```text
.
|-- app.py                          # Streamlit app entrypoint
|-- btcusd_1-min_data.csv           # Local BTC dataset sample
|-- README.md
|-- requirements.txt
|-- data/                           # Optional data artifacts
|-- models/
|   |-- __init__.py
|   |-- arima_model.py              # ARIMA training, ADF-based differencing, AIC order search
|   `-- prophet_model.py            # Prophet training, seasonality config, forecasting
|-- utils/
|   |-- __init__.py
|   |-- metrics.py                  # MAE/RMSE utilities
|   |-- preprocessing.py            # Data cleaning/resampling + feature preparation
|   `-- validation.py               # Input and model-readiness validation
`-- visualization/
		|-- __init__.py
		`-- plotly_chart.py             # Interactive forecast/backtest charts and KPI cards
```

## How to Run

1. Clone the repository.

```bash
git clone <your-repo-url>
cd "Time_Series project"
```

2. Create and activate a virtual environment.

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Launch the Streamlit app.

```bash
streamlit run app.py
```

5. In the UI:

- Upload your BTC CSV (or use default local file)
- Choose model: Prophet or ARIMA
- Set forecast horizon and confidence interval
- Click **Generate Forecast**
- Inspect forecast plot and backtesting metrics

## Model Explanation

### ARIMA

ARIMA models a time series using autoregression, differencing, and moving averages.

- ADF Test (stationarity):
	- The project runs an ADF test on the training series.
	- If p-value < 0.05, data is treated as stationary (`d=0`); otherwise first differencing is applied (`d=1`).
- Order Selection:
	- A grid search evaluates `(p, d, q)` combinations.
	- The model with the lowest AIC is selected.
- Backtesting:
	- Uses an 80/20 split on daily data.
	- Trains on 80%, predicts the 20% holdout, and computes MAE/RMSE.

### Prophet

Prophet models time series as trend + seasonality + optional holiday effects.

- Trend:
	- Captures long-term BTC price direction and structural shifts.
- Seasonality:
	- Weekly and yearly seasonalities are enabled in this project.
	- Multiplicative seasonality mode is used to better adapt to scale changes.
- Forecasting and uncertainty:
	- Generates future values with lower/upper confidence bounds.
- Backtesting:
	- Same 80/20 split strategy for fair comparison with ARIMA.

## Evaluation Metrics

### MAE (Mean Absolute Error)

- What it means: average absolute difference between predicted and actual price.
- Easy interpretation: "On average, how many USD is the model off?"
- Lower is better.

### RMSE (Root Mean Squared Error)

- What it means: square-rooted average of squared errors.
- Behavior: penalizes large mistakes more than MAE.
- Useful when big misses are especially important to avoid.
- Lower is better.


## Future Improvements

- Add automated hyperparameter tuning for ARIMA and Prophet
- Introduce walk-forward (rolling-origin) validation
- Add exogenous features (macro indicators, on-chain signals, sentiment)
- Compare against additional models (SARIMA, XGBoost, LSTM/GRU)
- Add model persistence and experiment tracking (MLflow)
- Add unit tests and CI pipeline for reliability
- Add Docker support for reproducible deployment



## Limitations

- Bitcoin price is highly volatile and influenced by external factors not included in the model.
- ARIMA struggles with non-stationary and highly noisy financial data.
- Prophet captures long-term trends but smooths short-term fluctuations.
- Forecasts should not be used for real trading decisions.

## Results Summary

- Both ARIMA and Prophet capture the overall trend of Bitcoin prices.
- Prophet generally produces smoother forecasts, while ARIMA reacts slightly more to recent changes.