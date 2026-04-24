"""Validation utilities for Bitcoin forecasting workflows.

This module centralizes data validation logic so the UI and model layer can
apply consistent rules before training.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from utils.preprocessing import detect_datetime_column, detect_price_column


def validate_uploaded_dataframe(df: pd.DataFrame) -> Dict[str, object]:
	"""Validate uploaded dataset structure and required columns.

	Args:
		df: Raw uploaded DataFrame.

	Returns:
		Validation report with fields:
			- is_valid: bool
			- errors: List[str]
			- warnings: List[str]
			- datetime_col: str | None
			- price_col: str | None
	"""
	errors: List[str] = []
	warnings: List[str] = []

	if df is None or df.empty:
		errors.append("Uploaded file is empty or unreadable.")
		return _build_report(False, errors, warnings, None, None)

	datetime_col, parsed_datetime = detect_datetime_column(df)
	if datetime_col is None or parsed_datetime is None:
		errors.append("No date column found.")

	price_col = detect_price_column(df)
	if price_col is None:
		errors.append("No price column found.")

	if not errors and parsed_datetime is not None:
		invalid_ratio = 1.0 - float(parsed_datetime.notna().mean())
		if invalid_ratio > 0.1:
			warnings.append(
				"More than 10% of date values could not be parsed and may be dropped during preprocessing."
			)

	is_valid = len(errors) == 0
	return _build_report(is_valid, errors, warnings, datetime_col, price_col)


def validate_daily_dataframe(df_daily: pd.DataFrame) -> Dict[str, object]:
	"""Validate processed daily OHLC data before modeling.

	Required columns: Date, Open, High, Low, Close
	"""
	required = ["Date", "Open", "High", "Low", "Close"]
	errors: List[str] = []
	warnings: List[str] = []

	if df_daily is None or df_daily.empty:
		errors.append("Processed daily dataset is empty.")
		return {"is_valid": False, "errors": errors, "warnings": warnings}

	for col in required:
		if col not in df_daily.columns:
			errors.append(f"Missing required column: {col}")

	if errors:
		return {"is_valid": False, "errors": errors, "warnings": warnings}

	temp = df_daily.copy()
	temp["Date"] = pd.to_datetime(temp["Date"], errors="coerce")
	if temp["Date"].isna().any():
		errors.append("Date column contains invalid datetime values.")

	for col in ["Open", "High", "Low", "Close"]:
		temp[col] = pd.to_numeric(temp[col], errors="coerce")
		if temp[col].isna().all():
			errors.append(f"Column {col} contains no valid numeric values.")

	if errors:
		return {"is_valid": False, "errors": errors, "warnings": warnings}

	if not temp["Date"].is_monotonic_increasing:
		warnings.append("Dates are not strictly chronological. Consider sorting before modeling.")

	min_date = temp["Date"].min()
	max_date = temp["Date"].max()
	expected_days = pd.date_range(min_date, max_date, freq="D")
	missing_days = len(expected_days.difference(temp["Date"]))
	if missing_days > 0:
		warnings.append(f"Detected {missing_days} missing daily timestamps.")

	missing_values = int(temp[["Open", "High", "Low", "Close"]].isna().sum().sum())
	if missing_values > 0:
		warnings.append(f"Detected {missing_values} missing OHLC values.")

	return {"is_valid": True, "errors": errors, "warnings": warnings}


def validate_model_readiness(df_daily: pd.DataFrame, min_rows: int = 60) -> Dict[str, object]:
	"""Check whether daily dataset is sufficient for train/test forecasting.

	Uses 80/20 split assumptions and warns if the test window would be too small.
	"""
	errors: List[str] = []
	warnings: List[str] = []

	if df_daily is None or df_daily.empty:
		errors.append("No preprocessed data available for model training.")
		return {"is_valid": False, "errors": errors, "warnings": warnings}

	n_rows = len(df_daily)
	if n_rows < min_rows:
		errors.append(
			f"At least {min_rows} daily observations are recommended for robust forecasting; found {n_rows}."
		)

	train_size = int(n_rows * 0.8)
	test_size = n_rows - train_size
	if train_size < 20 or test_size < 5:
		errors.append("Insufficient rows for 80/20 split backtesting (minimum train=20 and test=5).")

	if n_rows < 120:
		warnings.append("Short history can reduce forecast reliability for volatile crypto markets.")

	return {"is_valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def _build_report(
	is_valid: bool,
	errors: List[str],
	warnings: List[str],
	datetime_col: str | None,
	price_col: str | None,
) -> Dict[str, object]:
	"""Build a standardized validation report."""
	return {
		"is_valid": is_valid,
		"errors": errors,
		"warnings": warnings,
		"datetime_col": datetime_col,
		"price_col": price_col,
	}
