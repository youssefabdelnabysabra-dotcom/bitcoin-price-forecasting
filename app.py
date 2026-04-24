"""Streamlit app for Bitcoin price forecasting.

The app provides a production-style workflow for:
- Uploading and validating Kaggle-style BTC CSV datasets
- Resampling minute data to daily OHLC for stable modeling
- Forecasting with Prophet or ARIMA
- Interactive Plotly visualization and backtesting metrics
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from models.arima_model import train_and_forecast_arima
from models.prophet_model import train_and_forecast_prophet
from utils.metrics import format_usd
from utils.preprocessing import (
    add_technical_indicators,
    preprocess_to_daily_ohlc,
)
from utils.validation import (
    validate_daily_dataframe,
    validate_model_readiness,
    validate_uploaded_dataframe,
)
from visualization.plotly_chart import (
    build_backtest_figure,
    build_forecast_figure,
    render_metric_cards,
)


def _inject_custom_css() -> None:
    """Inject modern UI styling for the Streamlit dashboard."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-soft: #f3f7fb;
            --panel: #ffffff;
            --ink: #0f172a;
            --muted: #4b5563;
            --line: #dce5f1;
            --accent: #0b6bcb;
            --accent-2: #0ea5a4;
        }

        html, body, [class*="css"] {
            font-family: 'Manrope', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, #dbeafe 0%, rgba(219, 234, 254, 0) 30%),
                radial-gradient(circle at 88% 5%, #ccfbf1 0%, rgba(204, 251, 241, 0) 28%),
                linear-gradient(180deg, #f8fbff 0%, var(--bg-soft) 100%);
        }

        /* Keep all main-area text dark for readability on light cards/backgrounds. */
        .stApp .main,
        .stApp .main p,
        .stApp .main span,
        .stApp .main label,
        .stApp .main li,
        .stApp .main div,
        .stApp .main h1,
        .stApp .main h2,
        .stApp .main h3,
        .stApp .main h4,
        .stApp .main h5,
        .stApp .main h6,
        .stApp .main [data-testid="stMarkdownContainer"] p,
        .stApp .main [data-testid="stMarkdownContainer"] strong,
        .stApp .main [data-testid="stHeading"] {
            color: var(--ink) !important;
        }

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 1.8rem;
            max-width: 1280px;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f1c33 0%, #132443 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] * {
            color: #e5eefc;
        }

        [data-testid="stSidebar"] .stFileUploader label,
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stSlider label,
        [data-testid="stSidebar"] .stCheckbox label {
            color: #d6e5ff;
        }

        .hero {
            background: linear-gradient(120deg, #0b3a67 0%, #075985 45%, #0f766e 100%);
            border-radius: 18px;
            padding: 1.2rem 1.4rem;
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
            margin-bottom: 1rem;
        }

        .hero-title {
            font-size: 2rem;
            line-height: 1.15;
            font-weight: 800;
            color: #ffffff !important;
            letter-spacing: 0.2px;
            margin: 0;
        }

        .hero-subtitle {
            color: rgba(255, 255, 255, 0.92) !important;
            margin-top: 0.3rem;
            margin-bottom: 0.65rem;
            font-size: 0.98rem;
        }

        .hero-badges {
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
        }

        .hero-badge {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #ffffff !important;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.77rem;
            font-weight: 700;
        }

        .fin-panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.75rem;
            color: #0f172a !important;
        }

        .overview-title {
            color: #0f172a !important;
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0.75rem 0 0.45rem 0;
            letter-spacing: 0.2px;
        }

        .overview-meta {
            color: #334155 !important;
            font-size: 1.02rem;
            font-weight: 700;
            margin: 0.15rem 0;
        }

        .section-title {
            color: #0f172a !important;
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0.8rem 0 0.5rem 0;
            letter-spacing: 0.2px;
        }

        .section-title-sm {
            color: #0f172a !important;
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0.8rem 0 0.5rem 0;
            letter-spacing: 0.2px;
        }

        .fin-kpi {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 0.7rem 0.9rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }

        .fin-kpi-label {
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.12rem;
        }

        .fin-kpi-value {
            color: var(--ink);
            font-size: 1.1rem;
            font-weight: 800;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            background: #e8f0fb;
            color: #0b2443;
            border: 1px solid #cdddff;
            height: 40px;
            padding: 0 0.9rem;
            font-weight: 700;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(180deg, #0b6bcb 0%, #075aa9 100%);
            color: #ffffff;
            border-color: #0b6bcb;
        }

        .sidebar-brand {
            border: 1px solid rgba(255, 255, 255, 0.22);
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.04));
            border-radius: 14px;
            padding: 0.75rem 0.8rem;
            margin-bottom: 0.8rem;
        }

        .sidebar-brand h4 {
            margin: 0 0 0.3rem 0;
            font-size: 1rem;
            color: #f8fafc;
            font-weight: 800;
        }

        .sidebar-brand p {
            margin: 0;
            font-size: 0.8rem;
            color: #c7ddff;
            line-height: 1.35;
        }

        .metric-card {
            border: 1px solid #d9e4f3;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            background: linear-gradient(180deg, #ffffff 0%, #f5f9ff 100%);
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
        }

        /* Improve visibility of spinner status text during model training. */
        [data-testid="stSpinner"] > div,
        [data-testid="stSpinner"] p,
        [data-testid="stSpinner"] span {
            color: #0f172a !important;
            font-weight: 700;
        }

        [data-testid="stSpinner"] {
            background: rgba(255, 255, 255, 0.84);
            border: 1px solid #dce5f1;
            border-radius: 10px;
            padding: 0.35rem 0.6rem;
            width: fit-content;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_raw_data(uploaded_file) -> pd.DataFrame:
    """Load CSV from uploader, or fallback to local sample dataset."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("btcusd_1-min_data.csv")


@st.cache_data(show_spinner=False)
def prepare_daily_data(raw_df: pd.DataFrame, datetime_col: str, price_col: str) -> pd.DataFrame:
    """Preprocess raw BTC data into daily OHLC format."""
    return preprocess_to_daily_ohlc(raw_df, datetime_col=datetime_col, price_col=price_col)


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="Bitcoin Price Forecasting Portal", layout="wide")
    _inject_custom_css()

    st.markdown(
        """
        <div class='hero'>
            <h1 class='hero-title'>Bitcoin Price Forecasting Portal</h1>
            <div class='hero-subtitle'>
                Institutional-style analytics for crypto time-series modeling with Prophet and ARIMA.
            </div>
            <div class='hero-badges'>
                <span class='hero-badge'>Daily OHLC Engine</span>
                <span class='hero-badge'>80/20 Backtesting</span>
                <span class='hero-badge'>Interactive Forecast Lab</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            """
            <div class='sidebar-brand'>
                <h4>FinSight Console</h4>
                <p>Configure data, model settings, and indicators for forecast generation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.header("Configuration")

        uploaded_file = st.file_uploader("Upload Bitcoin CSV", type=["csv"])
        model_choice = st.selectbox("Model", ["Prophet", "ARIMA"])
        horizon = st.slider("Forecast Horizon (days)", min_value=7, max_value=120, value=30)
        conf_interval = st.slider("Confidence Interval", min_value=0.80, max_value=0.99, value=0.95, step=0.01)

        st.subheader("Technical Indicators")
        show_sma = st.checkbox("SMA (Simple Moving Average)", value=False)
        show_ema = st.checkbox("EMA (Exponential Moving Average)", value=False)

        run_forecast = st.button("Generate Forecast", type="primary", use_container_width=True)

    try:
        raw_df = load_raw_data(uploaded_file)
    except Exception as exc:
        st.error(f"Invalid file format. Unable to read CSV. Details: {exc}")
        st.stop()

    upload_report = validate_uploaded_dataframe(raw_df)
    if not upload_report["is_valid"]:
        for message in upload_report["errors"]:
            st.warning(message)
        st.stop()

    for message in upload_report["warnings"]:
        st.info(message)

    detected_datetime_col = upload_report["datetime_col"]
    detected_price_col = upload_report["price_col"]

    try:
        daily_df = prepare_daily_data(raw_df, datetime_col=detected_datetime_col, price_col=detected_price_col)
    except Exception as exc:
        st.error(f"Preprocessing failed: {exc}")
        st.stop()

    daily_report = validate_daily_dataframe(daily_df)
    if not daily_report["is_valid"]:
        for message in daily_report["errors"]:
            st.error(message)
        st.stop()
    for message in daily_report["warnings"]:
        st.warning(message)

    readiness_report = validate_model_readiness(daily_df)
    if not readiness_report["is_valid"]:
        for message in readiness_report["errors"]:
            st.error(message)
        st.stop()
    for message in readiness_report["warnings"]:
        st.info(message)

    daily_df = add_technical_indicators(daily_df, add_sma=show_sma, add_ema=show_ema, window=14)

    latest_close = float(daily_df["Close"].iloc[-1])
    date_start = pd.to_datetime(daily_df["Date"].min()).strftime("%Y-%m-%d")
    date_end = pd.to_datetime(daily_df["Date"].max()).strftime("%Y-%m-%d")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            f"<div class='fin-kpi'><div class='fin-kpi-label'>Latest Close</div><div class='fin-kpi-value'>{format_usd(latest_close)}</div></div>",
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            f"<div class='fin-kpi'><div class='fin-kpi-label'>Data Window</div><div class='fin-kpi-value'>{date_start}</div></div>",
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            f"<div class='fin-kpi'><div class='fin-kpi-label'>Last Date</div><div class='fin-kpi-value'>{date_end}</div></div>",
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            f"<div class='fin-kpi'><div class='fin-kpi-label'>Daily Records</div><div class='fin-kpi-value'>{len(daily_df):,}</div></div>",
            unsafe_allow_html=True,
        )

    tab_overview, tab_forecast = st.tabs(["Market Data", "Forecast Studio"])

    with tab_overview:
        st.markdown(
            "<div class='fin-panel'><span style='color:#0f172a !important; font-weight:800; font-size:1.95rem;'>Dataset Diagnostics</span></div>",
            unsafe_allow_html=True,
        )
        info_col1, info_col2, info_col3 = st.columns(3)
        info_col1.markdown(
            f"<div class='overview-meta'>Detected date column: {detected_datetime_col}</div>",
            unsafe_allow_html=True,
        )
        info_col2.markdown(
            f"<div class='overview-meta'>Detected price column: {detected_price_col}</div>",
            unsafe_allow_html=True,
        )
        info_col3.markdown(
            "<div class='overview-meta'>Pipeline: Minute-to-daily OHLC resampling enabled</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='overview-title'>Daily Resampled Data Preview</div>", unsafe_allow_html=True)
        st.dataframe(daily_df.tail(10), use_container_width=True)

    with tab_forecast:
        st.markdown(
            "<div class='fin-panel'><span style='color:#0f172a !important; font-weight:700;'>Forecast Engine</span> - <span style='color:#0f172a !important;'>Run and review model performance outputs.</span></div>",
            unsafe_allow_html=True,
        )

        if run_forecast:
            with st.spinner("Training model and generating forecast..."):
                try:
                    if model_choice == "Prophet":
                        result = train_and_forecast_prophet(
                            daily_df,
                            horizon=horizon,
                            confidence_interval=conf_interval,
                            price_col="Close",
                        )
                    else:
                        result = train_and_forecast_arima(
                            daily_df,
                            horizon=horizon,
                            confidence_interval=conf_interval,
                            price_col="Close",
                        )
                except Exception as exc:
                    st.error(f"Model execution failed: {exc}")
                    st.stop()

            st.markdown(
                "<div class='section-title'>Backtesting Metrics (80/20 split)</div>",
                unsafe_allow_html=True,
            )
            render_metric_cards(
                model_name=result.model_name,
                mae=result.mae,
                rmse=result.rmse,
                train_size=result.train_size,
                test_size=result.test_size,
                mae_help="Mean Absolute Error in USD",
                rmse_help="Root Mean Squared Error in USD",
            )

            forecast_start = daily_df["Date"].max() + pd.Timedelta(days=1)
            figure = build_forecast_figure(
                df_daily=daily_df,
                forecast_df=result.forecast_df,
                forecast_start=forecast_start,
                show_sma=show_sma,
                show_ema=show_ema,
            )

            st.markdown(
                "<div class='section-title-sm'>Forecast Visualization</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(figure, use_container_width=True)

            st.markdown(
                "<div class='section-title-sm'>Backtest Performance Visualization</div>",
                unsafe_allow_html=True,
            )
            backtest_figure = build_backtest_figure(result.backtest_df)
            st.plotly_chart(backtest_figure, use_container_width=True)

            with st.expander("Backtest Details"):
                st.dataframe(result.backtest_df.tail(30), use_container_width=True)
                st.caption(
                    f"MAE: {format_usd(result.mae)} | RMSE: {format_usd(result.rmse)} (USD on test window)."
                )
        else:
            st.info("Select parameters in the sidebar and click Generate Forecast to run the model.")


if __name__ == "__main__":
    main()
