"""Metrics utilities for forecasting evaluation."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_mae_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
	"""Compute MAE and RMSE as floats.

	Args:
		y_true: Ground-truth values.
		y_pred: Predicted values.

	Returns:
		Tuple of (mae, rmse).
	"""
	mae = mean_absolute_error(y_true, y_pred)
	rmse = np.sqrt(mean_squared_error(y_true, y_pred))
	return float(mae), float(rmse)


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
	"""Return MAE and RMSE in a dictionary structure."""
	mae, rmse = calculate_mae_rmse(y_true, y_pred)
	return {"mae": mae, "rmse": rmse}


def format_usd(value: float) -> str:
	"""Format numeric value as USD string."""
	return f"${value:,.2f}"
