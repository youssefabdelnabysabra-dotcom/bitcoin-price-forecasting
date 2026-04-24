"""Preprocessing utilities for Bitcoin time-series forecasting.

This module provides reusable helpers for:
- Detecting and parsing datetime columns (including UNIX timestamps)
- Detecting price columns
- Converting minute-level data to daily OHLC format
- Filling missing dates/values for model stability
- Creating Prophet-ready and indicator-enhanced datasets
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


def detect_datetime_column(df: pd.DataFrame) -> Tuple[Optional[str], Optional[pd.Series]]:
	"""Detect and parse a datetime column from a DataFrame.

	Supports common timestamp/date columns and UNIX timestamp units.

	Args:
		df: Raw input DataFrame.

	Returns:
		Tuple of:
			- detected column name (or None)
			- parsed datetime Series without timezone (or None)
	"""
	candidates = ["timestamp", "time", "date", "datetime", "unix", "unix_timestamp"]
	lower_to_original = {col.lower(): col for col in df.columns}

	for candidate in candidates:
		if candidate not in lower_to_original:
			continue

		col_name = lower_to_original[candidate]
		parsed = _parse_datetime_series(df[col_name])
		if parsed.notna().mean() >= 0.7:
			return col_name, parsed

	# Fallback: attempt parse on every column.
	for col_name in df.columns:
		parsed = _parse_datetime_series(df[col_name])
		if parsed.notna().mean() >= 0.7:
			return col_name, parsed

	return None, None


def detect_price_column(df: pd.DataFrame) -> Optional[str]:
	"""Detect the most likely price column for forecasting.

	Prioritizes close-style columns used in crypto datasets.
	"""
	priority = ["close", "weighted_price", "price", "last", "adj close", "adj_close"]
	lower_to_original = {col.lower(): col for col in df.columns}

	for candidate in priority:
		if candidate in lower_to_original:
			return lower_to_original[candidate]

	numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
	return numeric_cols[0] if numeric_cols else None


def preprocess_to_daily_ohlc(
	df: pd.DataFrame,
	datetime_col: str,
	price_col: str,
	fill_method: str = "interpolate_ffill",
) -> pd.DataFrame:
	"""Convert raw/minute data into clean daily OHLC candles.

	Args:
		df: Input DataFrame.
		datetime_col: Name of datetime column.
		price_col: Name of target price column.
		fill_method: Missing value handling strategy. Supported:
			- "interpolate_ffill": linear interpolation then ffill/bfill
			- "ffill": forward fill then backward fill

	Returns:
		DataFrame with columns: Date, Open, High, Low, Close

	Raises:
		ValueError: If required columns are missing or parsing fails.
	"""
	if datetime_col not in df.columns:
		raise ValueError(f"Datetime column '{datetime_col}' not found.")
	if price_col not in df.columns:
		raise ValueError(f"Price column '{price_col}' not found.")

	work_df = df.copy()
	parsed_dt = _parse_datetime_series(work_df[datetime_col])
	work_df[datetime_col] = parsed_dt

	work_df = work_df.dropna(subset=[datetime_col]).sort_values(datetime_col)
	if work_df.empty:
		raise ValueError("No valid datetime rows after parsing.")

	work_df = work_df.set_index(datetime_col)

	columns_lower = {col.lower(): col for col in work_df.columns}
	has_ohlc = all(key in columns_lower for key in ["open", "high", "low", "close"])

	if has_ohlc:
		daily = work_df.resample("D").agg(
			{
				columns_lower["open"]: "first",
				columns_lower["high"]: "max",
				columns_lower["low"]: "min",
				columns_lower["close"]: "last",
			}
		)
		daily.columns = ["Open", "High", "Low", "Close"]
	else:
		price_series = pd.to_numeric(work_df[price_col], errors="coerce")
		daily = (
			price_series.resample("D")
			.ohlc()
			.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
		)

	daily = daily.asfreq("D")
	daily = _fill_ohlc_values(daily, fill_method=fill_method)

	if daily["Close"].isna().all():
		raise ValueError("Close prices are all NaN after preprocessing.")

	daily = daily.reset_index().rename(columns={daily.index.name or datetime_col: "Date"})
	if "Date" not in daily.columns:
		daily = daily.rename(columns={daily.columns[0]: "Date"})

	return daily


def add_technical_indicators(
	df_daily: pd.DataFrame,
	add_sma: bool = False,
	add_ema: bool = False,
	window: int = 14,
) -> pd.DataFrame:
	"""Add optional SMA and EMA indicators to daily OHLC data."""
	out = df_daily.copy()

	if add_sma:
		out[f"SMA_{window}"] = out["Close"].rolling(window=window, min_periods=1).mean()
	if add_ema:
		out[f"EMA_{window}"] = out["Close"].ewm(span=window, adjust=False).mean()

	return out


def to_prophet_format(df_daily: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
	"""Convert daily data to Prophet input format (ds, y)."""
	required_cols = {"Date", price_col}
	if not required_cols.issubset(df_daily.columns):
		raise ValueError("Input must include Date and selected price columns.")

	prophet_df = df_daily[["Date", price_col]].rename(columns={"Date": "ds", price_col: "y"}).copy()
	prophet_df["ds"] = pd.to_datetime(prophet_df["ds"], errors="coerce")
	prophet_df["y"] = pd.to_numeric(prophet_df["y"], errors="coerce")
	prophet_df = prophet_df.dropna(subset=["ds", "y"]).sort_values("ds")

	return prophet_df


def _parse_datetime_series(series: pd.Series) -> pd.Series:
	"""Parse a series into timezone-naive datetime values.

	Numeric series are interpreted as UNIX timestamps using inferred units.
	"""
	if pd.api.types.is_numeric_dtype(series):
		non_na = series.dropna()
		if non_na.empty:
			return pd.to_datetime(series, errors="coerce")

		sample_abs = float(non_na.iloc[0])
		if sample_abs > 1e17:
			unit = "ns"
		elif sample_abs > 1e14:
			unit = "us"
		elif sample_abs > 1e11:
			unit = "ms"
		else:
			unit = "s"

		parsed = pd.to_datetime(series, unit=unit, errors="coerce", utc=True)
		return parsed.dt.tz_convert(None)

	parsed = pd.to_datetime(series, errors="coerce", utc=True)
	return parsed.dt.tz_convert(None)


def _fill_ohlc_values(df_ohlc: pd.DataFrame, fill_method: str = "interpolate_ffill") -> pd.DataFrame:
	"""Fill missing OHLC values using configured strategy."""
	out = df_ohlc.copy()
	cols = ["Open", "High", "Low", "Close"]

	if fill_method == "ffill":
		out[cols] = out[cols].ffill().bfill()
		return out

	out[cols] = out[cols].interpolate(method="linear", limit_direction="both").ffill().bfill()
	return out
