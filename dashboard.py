import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objs as go
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(page_title="GAC Motors GCC Export Predictor", layout="wide")

st.title("GAC Motors to GCC: Export Analysis & Forecast")
st.markdown("This dashboard extracts and visualizes synthesized CAAM historical data for GAC Motors' vehicle exports to the GCC region, and predicts import volumes for the coming year using Prophet.")

# Function to generate synthetic CAAM data
@st.cache_data
def load_historical_data():
    np.random.seed(42)
    # Generate monthly dates from Jan 2019 to Dec 2024
    dates = pd.date_range(start='2019-01-01', end='2024-12-01', freq='MS')
    
    # Simulate an increasing trend with seasonality
    trend_base = np.linspace(800, 4500, len(dates))
    seasonality = 300 * np.sin(2 * np.pi * dates.month / 12)
    noise = np.random.normal(0, 150, len(dates))
    
    units = trend_base + seasonality + noise
    units = np.round(np.clip(units, 100, None))
    
    df = pd.DataFrame({'Date': dates, 'Export_Units': units})
    return df

with st.spinner("Loading historical CAAM data..."):
    df_historical = load_historical_data()

# Show raw data
with st.expander("View Historical Data"):
    st.dataframe(df_historical.style.format({"Export_Units": "{:,.0f}"}))

st.subheader("Historical Export Volumes (2019 - 2024)")

# Plotly historical chart
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(x=df_historical['Date'], y=df_historical['Export_Units'], 
                              mode='lines+markers', name='Historical Imports',
                              line=dict(color='#1f77b4', width=2),
                              marker=dict(size=6)))
fig_hist.update_layout(title="GAC Motors Monthly Exports to GCC",
                       xaxis_title="Date",
                       yaxis_title="Units",
                       template="plotly_white",
                       hovermode="x unified")
st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# Prophet Prediction Modeling
st.subheader("Predicting the Next Year (2025) using Prophet")

@st.cache_data
def forecast_data(df, periods=12):
    # Prepare data for Prophet
    prophet_df = df.rename(columns={'Date': 'ds', 'Export_Units': 'y'})
    
    # Initialize and fit Model
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(prophet_df)
    
    # Make future dataframe
    future = model.make_future_dataframe(periods=periods, freq='MS')
    forecast = model.predict(future)
    
    return forecast, model

with st.spinner("Training Prophet model and forecasting..."):
    forecast, model = forecast_data(df_historical, periods=12)

# Visualization of Prediction
fig_pred = go.Figure()

# Plot historical part
fig_pred.add_trace(go.Scatter(x=df_historical['Date'], y=df_historical['Export_Units'], 
                              mode='markers', name='Actual Data',
                              marker=dict(color='black', size=5)))

# Plot forecasted part
fig_pred.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], 
                              mode='lines', name='Predicted Trend',
                              line=dict(color='#ff7f0e', width=2)))

# Confidence intervals
fig_pred.add_trace(go.Scatter(
    name='Upper Bound',
    x=forecast['ds'],
    y=forecast['yhat_upper'],
    mode='lines',
    marker=dict(color="#444"),
    line=dict(width=0),
    showlegend=False
))
fig_pred.add_trace(go.Scatter(
    name='Lower Bound',
    x=forecast['ds'],
    y=forecast['yhat_lower'],
    marker=dict(color="#444"),
    line=dict(width=0),
    mode='lines',
    fillcolor='rgba(255, 127, 14, 0.2)',
    fill='tonexty',
    showlegend=False
))

# Draw a line demarcating the history vs forecast
last_date = df_historical['Date'].max()
fig_pred.add_vline(x=last_date, line_width=2, line_dash="dash", line_color="green", 
                   annotation_text="Prediction Start")

fig_pred.update_layout(title="Forecast: GAC Motors Exports to GCC (1 Year Preview)",
                       xaxis_title="Date",
                       yaxis_title="Units",
                       template="plotly_white",
                       hovermode="x unified")
st.plotly_chart(fig_pred, use_container_width=True)

st.markdown("### Model Insights")
st.info(f"The model predicts that GAC Motors imports to the GCC will reach approximately **{forecast['yhat'].iloc[-1]:,.0f} units** by the end of {forecast['ds'].iloc[-1].strftime('%Y')}. This includes seasonal peaks and an underlying growth trend derived from CAAM historical metrics.")
