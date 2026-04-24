"""Prophet forecasting module.

This module encapsulates Prophet model training, 80/20 backtesting,
and future forecasting into reusable functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from utils.metrics import calculate_mae_rmse
from utils.preprocessing import to_prophet_format

try:
    from prophet import Prophet
except ImportError:  # pragma: no cover - handled by caller.
    Prophet = None


@dataclass
class ProphetForecastResult:
    """Standard result payload for Prophet outputs."""

    model_name: str
    mae: float
    rmse: float
    train_size: int
    test_size: int
    forecast_df: pd.DataFrame
    backtest_df: pd.DataFrame


def train_and_forecast_prophet(
    df_daily: pd.DataFrame,
    horizon: int,
    confidence_interval: float,
    price_col: str = "Close",
) -> ProphetForecastResult:
    """Run Prophet backtesting and forecasting.

    Args:
        df_daily: Daily dataframe containing Date and price column.
        horizon: Number of days to forecast ahead.
        confidence_interval: Interval width for uncertainty bounds.
        price_col: Price column name in df_daily.

    Returns:
        ProphetForecastResult with metrics, forecast, and backtest frames.

    Raises:
        ImportError: If Prophet package is unavailable.
        ValueError: If data is insufficient for robust train/test split.
    """
    if Prophet is None:
        raise ImportError(
            "Prophet is not installed. Install the 'prophet' package to use this model."
        )

    prophet_df = to_prophet_format(df_daily, price_col=price_col)
    _validate_backtest_window(prophet_df)

    split_idx = int(len(prophet_df) * 0.8)
    train_df = prophet_df.iloc[:split_idx].copy()
    test_df = prophet_df.iloc[split_idx:].copy()

    backtest_model = _build_prophet_model(interval_width=confidence_interval)
    backtest_model.fit(train_df)

    test_future = backtest_model.make_future_dataframe(periods=len(test_df), freq="D")
    test_forecast = backtest_model.predict(test_future).tail(len(test_df))

    mae, rmse = calculate_mae_rmse(test_df["y"].values, test_forecast["yhat"].values)

    full_model = _build_prophet_model(interval_width=confidence_interval)
    full_model.fit(prophet_df)

    future = full_model.make_future_dataframe(periods=horizon, freq="D")
    pred = full_model.predict(future).tail(horizon)

    forecast_df = pred[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(columns={"ds": "Date"})
    backtest_df = pd.DataFrame(
        {
            "Date": test_df["ds"].values,
            "Actual": test_df["y"].values,
            "Predicted": test_forecast["yhat"].values,
        }
    )

    return ProphetForecastResult(
        model_name="Prophet",
        mae=float(mae),
        rmse=float(rmse),
        train_size=len(train_df),
        test_size=len(test_df),
        forecast_df=forecast_df,
        backtest_df=backtest_df,
    )


def _build_prophet_model(interval_width: float) -> Prophet:
    """Create configured Prophet model for crypto-like daily data."""
    return Prophet(
        interval_width=interval_width,
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
    )


def _validate_backtest_window(prophet_df: pd.DataFrame) -> None:
    """Validate minimum train/test sizes for 80/20 backtesting."""
    split_idx = int(len(prophet_df) * 0.8)
    if split_idx < 20 or (len(prophet_df) - split_idx) < 5:
        raise ValueError(
            "Insufficient daily observations for 80/20 backtesting (minimum train=20, test=5)."
        )
