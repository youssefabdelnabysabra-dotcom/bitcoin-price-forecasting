"""ARIMA forecasting module.

This module provides reusable ARIMA training, order selection,
80/20 backtesting, and confidence interval forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from utils.metrics import calculate_mae_rmse


@dataclass
class ARIMAForecastResult:
    """Standard result payload for ARIMA outputs."""

    model_name: str
    mae: float
    rmse: float
    train_size: int
    test_size: int
    forecast_df: pd.DataFrame
    backtest_df: pd.DataFrame
    order: Tuple[int, int, int]


def train_and_forecast_arima(
    df_daily: pd.DataFrame,
    horizon: int,
    confidence_interval: float,
    price_col: str = "Close",
    max_p: int = 6,
    max_q: int = 6,
) -> ARIMAForecastResult:
    """Run ARIMA backtesting and future forecasting.

    Args:
        df_daily: Daily dataframe with Date and price column.
        horizon: Number of days to forecast ahead.
        confidence_interval: Confidence interval width (0.8-0.99).
        price_col: Price column name to model.
        max_p: Maximum p for grid search.
        max_q: Maximum q for grid search.

    Returns:
        ARIMAForecastResult with metrics and forecast artifacts.
    """
    series = _prepare_series(df_daily, price_col=price_col)
    _validate_backtest_window(series)

    # Model log returns instead of price levels to reduce lag and over-smoothing.
    log_prices = np.log(series.clip(lower=1e-8))
    log_returns = log_prices.diff().dropna()

    split_idx = int(len(series) * 0.8)
    train_prices = series.iloc[:split_idx]
    test_prices = series.iloc[split_idx:]

    if len(train_prices) < 25:
        raise ValueError("Insufficient observations for ARIMA training after preprocessing.")

    test_start_date = test_prices.index.min()
    train_returns = log_returns[log_returns.index < test_start_date]
    if len(train_returns) < 25:
        raise ValueError("Insufficient log-return observations for robust ARIMA fitting.")

    order = select_arima_order(train_returns, max_p=max_p, max_q=max_q)

    backtest_model = ARIMA(train_returns, order=order).fit()
    backtest_fc = backtest_model.get_forecast(steps=len(test_prices))
    backtest_ret_mean = np.asarray(backtest_fc.predicted_mean, dtype=float)

    alpha = 1 - confidence_interval
    backtest_conf = backtest_fc.conf_int(alpha=alpha)
    if backtest_conf.shape[1] >= 2:
        backtest_ret_lower = np.asarray(backtest_conf.iloc[:, 0], dtype=float)
        backtest_ret_upper = np.asarray(backtest_conf.iloc[:, 1], dtype=float)
    else:
        backtest_ret_lower = backtest_ret_mean
        backtest_ret_upper = backtest_ret_mean

    backtest_pred, _, _ = _returns_to_price_paths(
        base_price=float(train_prices.iloc[-1]),
        returns_mean=backtest_ret_mean,
        returns_lower=backtest_ret_lower,
        returns_upper=backtest_ret_upper,
    )

    mae, rmse = calculate_mae_rmse(test_prices.values, backtest_pred)

    full_returns = log_returns
    full_model = ARIMA(full_returns, order=order).fit()
    fc_res = full_model.get_forecast(steps=horizon)

    conf = fc_res.conf_int(alpha=alpha)
    ret_mean = np.asarray(fc_res.predicted_mean, dtype=float)
    if conf.shape[1] >= 2:
        ret_lower = np.asarray(conf.iloc[:, 0], dtype=float)
        ret_upper = np.asarray(conf.iloc[:, 1], dtype=float)
    else:
        ret_lower = ret_mean
        ret_upper = ret_mean

    yhat, lower, upper = _returns_to_price_paths(
        base_price=float(series.iloc[-1]),
        returns_mean=ret_mean,
        returns_lower=ret_lower,
        returns_upper=ret_upper,
    )

    future_dates = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")

    forecast_df = pd.DataFrame(
        {
            "Date": future_dates,
            "yhat": yhat,
            "yhat_lower": lower,
            "yhat_upper": upper,
        }
    )

    backtest_df = pd.DataFrame(
        {
            "Date": test_prices.index,
            "Actual": test_prices.values,
            "Predicted": backtest_pred,
        }
    )

    return ARIMAForecastResult(
        model_name=f"ARIMA-Returns{order}",
        mae=float(mae),
        rmse=float(rmse),
        train_size=len(train_returns),
        test_size=len(test_prices),
        forecast_df=forecast_df,
        backtest_df=backtest_df,
        order=order,
    )


def select_arima_order(series: pd.Series, max_p: int = 6, max_q: int = 6) -> Tuple[int, int, int]:
    """Select ARIMA order using a lightweight auto_arima-like stepwise search."""
    y = series.dropna()
    if len(y) < 30:
        return 1, 1, 1

    d_candidates = (1, 2)
    return _stepwise_order_search(y, max_p=max_p, max_q=max_q, d_candidates=d_candidates)


def _stepwise_order_search(
    y: pd.Series,
    max_p: int,
    max_q: int,
    d_candidates: Iterable[int],
) -> Tuple[int, int, int]:
    """Run a constrained stepwise search over (p, d, q) by AIC.

    This follows an auto_arima-like spirit while staying dependency-free.
    """
    d_vals = [d for d in d_candidates if 0 <= d <= 5]
    if not d_vals:
        d_vals = [1, 2]

    best_order = (1, d_vals[0], 1)
    best_aic = np.inf
    tried: set[Tuple[int, int, int]] = set()

    def evaluate(order: Tuple[int, int, int]) -> float:
        nonlocal best_aic, best_order
        if order in tried:
            return np.inf
        tried.add(order)

        p, d, q = order
        if p < 0 or q < 0 or p > max_p or q > max_q:
            return np.inf

        try:
            fit = ARIMA(
                y,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
            score = float(fit.aic)
            if np.isfinite(score) and score < best_aic:
                best_aic = score
                best_order = order
            return score
        except Exception:
            return np.inf

    seeds = []
    for d in d_vals:
        seeds.extend(
            [
                (0, d, 0),
                (1, d, 0),
                (0, d, 1),
                (1, d, 1),
                (2, d, 1),
                (1, d, 2),
                (min(3, max_p), d, min(3, max_q)),
                (min(5, max_p), d, min(5, max_q)),
            ]
        )

    for seed in seeds:
        evaluate(seed)

    improved = True
    max_iterations = 80
    iterations = 0

    while improved and iterations < max_iterations:
        iterations += 1
        improved = False
        p0, d0, q0 = best_order

        neighbors = [
            (p0 + 1, d0, q0),
            (p0 - 1, d0, q0),
            (p0, d0, q0 + 1),
            (p0, d0, q0 - 1),
            (p0 + 1, d0, q0 + 1),
            (p0 + 1, d0, q0 - 1),
            (p0 - 1, d0, q0 + 1),
            (p0 - 1, d0, q0 - 1),
        ]

        for d_new in d_vals:
            if d_new != d0:
                neighbors.append((p0, d_new, q0))
                neighbors.append((max(0, p0 - 1), d_new, q0))
                neighbors.append((p0, d_new, max(0, q0 - 1)))

        prev_best = best_aic
        for candidate in neighbors:
            evaluate(candidate)

        if best_aic + 1e-8 < prev_best:
            improved = True

    return best_order


def _returns_to_price_paths(
    *,
    base_price: float,
    returns_mean: np.ndarray,
    returns_lower: np.ndarray,
    returns_upper: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map predicted log-return paths back to price space with exp(cumsum)."""
    base_log = float(np.log(max(base_price, 1e-8)))

    mean_log_path = base_log + np.cumsum(np.asarray(returns_mean, dtype=float))
    lower_log_path = base_log + np.cumsum(np.asarray(returns_lower, dtype=float))
    upper_log_path = base_log + np.cumsum(np.asarray(returns_upper, dtype=float))

    mean_price = np.exp(mean_log_path)
    lower_price = np.exp(lower_log_path)
    upper_price = np.exp(upper_log_path)
    return mean_price, lower_price, upper_price


def _prepare_series(df_daily: pd.DataFrame, price_col: str = "Close") -> pd.Series:
    """Build clean Date-indexed numeric series for ARIMA."""
    if "Date" not in df_daily.columns or price_col not in df_daily.columns:
        raise ValueError("Input must include Date and selected price columns.")

    series = df_daily[["Date", price_col]].copy()
    series["Date"] = pd.to_datetime(series["Date"], errors="coerce")
    series[price_col] = pd.to_numeric(series[price_col], errors="coerce")
    series = series.dropna(subset=["Date", price_col]).sort_values("Date")

    out = series.set_index("Date")[price_col].astype(float)
    out = out.asfreq("D").interpolate(method="linear", limit_direction="both").ffill().bfill()
    return out


def _validate_backtest_window(series: pd.Series) -> None:
    """Validate minimum train/test sizes for 80/20 split."""
    split_idx = int(len(series) * 0.8)
    if split_idx < 20 or (len(series) - split_idx) < 5:
        raise ValueError(
            "Insufficient daily observations for 80/20 backtesting (minimum train=20, test=5)."
        )
