"""Plotly visualization utilities for Bitcoin forecasting dashboard.

This module contains reusable rendering helpers for:
- Historical and forecast charting with confidence intervals
- Forecast start marker
- Optional SMA/EMA overlays
- Streamlit metric cards for model performance
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def build_forecast_figure(
	df_daily: pd.DataFrame,
	forecast_df: pd.DataFrame,
	forecast_start: pd.Timestamp,
	show_sma: bool = False,
	show_ema: bool = False,
	chart_title: str = "Bitcoin Daily Price Forecast",
) -> go.Figure:
	"""Create a professional interactive Plotly forecast chart.

	Args:
		df_daily: Historical daily data with Date and Close columns.
		forecast_df: Forecast frame with Date, yhat, yhat_lower, yhat_upper.
		forecast_start: Date where forecasting begins.
		show_sma: Whether to overlay SMA_14 if available.
		show_ema: Whether to overlay EMA_14 if available.
		chart_title: Figure title.

	Returns:
		Plotly Figure object.
	"""
	_validate_chart_inputs(df_daily, forecast_df)

	fig = go.Figure()

	fig.add_trace(
		go.Scatter(
			x=df_daily["Date"],
			y=df_daily["Close"],
			mode="lines",
			name="Historical Close",
			line=dict(color="#60a5fa", width=2.6),
			hovertemplate="%{x|%Y-%m-%d}<br>Close: $%{y:,.2f}<extra></extra>",
		)
	)

	fig.add_trace(
		go.Scatter(
			x=forecast_df["Date"],
			y=forecast_df["yhat"],
			mode="lines",
			name="Forecast",
			line=dict(color="#d97706", width=2.4),
			hovertemplate="%{x|%Y-%m-%d}<br>Forecast: $%{y:,.2f}<extra></extra>",
		)
	)

	# Draw interval band by plotting upper first, then filling to lower.
	fig.add_trace(
		go.Scatter(
			x=forecast_df["Date"],
			y=forecast_df["yhat_upper"],
			mode="lines",
			line=dict(width=0),
			showlegend=False,
			hoverinfo="skip",
		)
	)
	fig.add_trace(
		go.Scatter(
			x=forecast_df["Date"],
			y=forecast_df["yhat_lower"],
			mode="lines",
			fill="tonexty",
			fillcolor="rgba(217, 119, 6, 0.18)",
			line=dict(width=0),
			name="Confidence Interval",
			hoverinfo="skip",
		)
	)

	if show_sma and "SMA_14" in df_daily.columns:
		fig.add_trace(
			go.Scatter(
				x=df_daily["Date"],
				y=df_daily["SMA_14"],
				mode="lines",
				name="SMA (14)",
				line=dict(color="#0891b2", width=1.9, dash="dot"),
			)
		)

	if show_ema and "EMA_14" in df_daily.columns:
		fig.add_trace(
			go.Scatter(
				x=df_daily["Date"],
				y=df_daily["EMA_14"],
				mode="lines",
				name="EMA (14)",
				line=dict(color="#7c3aed", width=1.9, dash="dash"),
			)
		)

	# Avoid Plotly add_vline Timestamp arithmetic issues on newer pandas versions.
	forecast_x = pd.to_datetime(forecast_start).to_pydatetime()
	fig.add_shape(
		type="line",
		x0=forecast_x,
		x1=forecast_x,
		y0=0,
		y1=1,
		xref="x",
		yref="paper",
		line=dict(color="#ef4444", width=2, dash="dash"),
	)
	fig.add_annotation(
		x=forecast_x,
		y=1,
		xref="x",
		yref="paper",
		text="Forecast Start",
		showarrow=False,
		yshift=10,
		xanchor="left",
		font=dict(color="#ef4444", size=12),
	)

	fig.update_layout(
		title=chart_title,
		xaxis_title="Date",
		yaxis_title="Price (USD)",
		template="plotly_white",
		hovermode="x unified",
		height=620,
		margin=dict(l=20, r=20, t=70, b=20),
		legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
	)

	return fig


def build_backtest_figure(
	backtest_df: pd.DataFrame,
	chart_title: str = "Backtest Performance: Actual vs Predicted",
) -> go.Figure:
	"""Create a professional Plotly chart for backtest actual vs predicted values.

	Args:
		backtest_df: Dataframe with Date, Actual, Predicted columns.
		chart_title: Figure title.

	Returns:
		Plotly Figure object.
	"""
	required = {"Date", "Actual", "Predicted"}
	if not required.issubset(backtest_df.columns):
		raise ValueError("Backtest data must include Date, Actual, and Predicted columns.")

	df = backtest_df.copy()
	df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
	df = df.dropna(subset=["Date", "Actual", "Predicted"]).sort_values("Date")

	fig = go.Figure()

	fig.add_trace(
		go.Scatter(
			x=df["Date"],
			y=df["Actual"],
			mode="lines",
			name="Actual",
			line=dict(color="#0b6bcb", width=3, shape="spline", smoothing=1.1),
			hovertemplate="%{x|%Y-%m-%d}<br>Actual: $%{y:,.2f}<extra></extra>",
		)
	)

	fig.add_trace(
		go.Scatter(
			x=df["Date"],
			y=df["Predicted"],
			mode="lines",
			name="Predicted",
			line=dict(color="#f59e0b", width=3, shape="spline", smoothing=1.1),
			hovertemplate="%{x|%Y-%m-%d}<br>Predicted: $%{y:,.2f}<extra></extra>",
		)
	)

	fig.update_layout(
		title=chart_title,
		template="plotly_white",
		hovermode="x unified",
		height=460,
		margin=dict(l=20, r=20, t=70, b=20),
		xaxis_title="Date",
		yaxis_title="Price (USD)",
		legend=dict(
			orientation="h",
			yanchor="bottom",
			y=1.02,
			xanchor="left",
			x=0,
			bgcolor="rgba(255,255,255,0.85)",
			bordercolor="rgba(15,23,42,0.12)",
			borderwidth=1,
		),
	)

	fig.update_xaxes(showgrid=False)
	fig.update_yaxes(gridcolor="rgba(15,23,42,0.08)", zeroline=False)

	return fig


def render_metric_cards(
	*,
	model_name: str,
	mae: float,
	rmse: float,
	train_size: int,
	test_size: int,
	mae_help: Optional[str] = None,
	rmse_help: Optional[str] = None,
) -> None:
	"""Render compact Streamlit metric cards for model evaluation."""
	col1, col2, col3, col4 = st.columns(4)

	with col1:
		st.markdown(
			f"""
			<div class='metric-card'>
				<div style='color:#64748b;font-size:0.76rem;font-weight:700;letter-spacing:0.4px;text-transform:uppercase;'>Model</div>
				<div style='color:#0f172a;font-size:1.55rem;font-weight:800;line-height:1.15;margin-top:0.2rem;'>{model_name}</div>
			</div>
			""",
			unsafe_allow_html=True,
		)

	with col2:
		st.markdown(
			f"""
			<div class='metric-card'>
				<div style='color:#64748b;font-size:0.76rem;font-weight:700;letter-spacing:0.4px;text-transform:uppercase;'>MAE</div>
				<div style='color:#0f172a;font-size:1.55rem;font-weight:800;line-height:1.15;margin-top:0.2rem;'>${mae:,.2f}</div>
				<div style='color:#64748b;font-size:0.78rem;margin-top:0.35rem;'>{mae_help or "Mean Absolute Error in USD"}</div>
			</div>
			""",
			unsafe_allow_html=True,
		)

	with col3:
		st.markdown(
			f"""
			<div class='metric-card'>
				<div style='color:#64748b;font-size:0.76rem;font-weight:700;letter-spacing:0.4px;text-transform:uppercase;'>RMSE</div>
				<div style='color:#0f172a;font-size:1.55rem;font-weight:800;line-height:1.15;margin-top:0.2rem;'>${rmse:,.2f}</div>
				<div style='color:#64748b;font-size:0.78rem;margin-top:0.35rem;'>{rmse_help or "Root Mean Squared Error in USD"}</div>
			</div>
			""",
			unsafe_allow_html=True,
		)

	with col4:
		st.markdown(
			f"""
			<div class='metric-card'>
				<div style='color:#64748b;font-size:0.76rem;font-weight:700;letter-spacing:0.4px;text-transform:uppercase;'>Train/Test</div>
				<div style='color:#0f172a;font-size:1.55rem;font-weight:800;line-height:1.15;margin-top:0.2rem;'>{train_size}/{test_size}</div>
				<div style='color:#64748b;font-size:0.78rem;margin-top:0.35rem;'>Backtest split</div>
			</div>
			""",
			unsafe_allow_html=True,
		)


def _validate_chart_inputs(df_daily: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
	"""Validate required columns before chart rendering."""
	hist_required = {"Date", "Close"}
	forecast_required = {"Date", "yhat", "yhat_lower", "yhat_upper"}

	if not hist_required.issubset(df_daily.columns):
		raise ValueError("Historical data must include Date and Close columns.")
	if not forecast_required.issubset(forecast_df.columns):
		raise ValueError(
			"Forecast data must include Date, yhat, yhat_lower, and yhat_upper columns."
		)
