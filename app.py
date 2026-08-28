import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

st.set_page_config(page_title="AeroScreen: Parametric Burn-in AI", layout="wide")

st.title("🛰️ AeroScreen: Space-Grade Parametric Screening & Drift Predictor")
st.markdown("Early-rejection dynamic outlier detection and time-series forecasting for Burn-in Testing.")

# 1. Sidebar Controls
with st.sidebar:
    st.header("⚙️ Lot Screening Parameters")
    grid_dim = st.slider("Wafer Grid Dimension (N x N)", min_value=6, max_value=16, value=10)
    dpat_k = st.slider("DPAT Outlier Tolerance (k * IQR)", min_value=1.5, max_value=4.5, value=3.0, step=0.1)
    slope_k = st.slider("Safety Slope Multiplier", min_value=1.5, max_value=4.0, value=2.5, step=0.1)

# 2. Physics-Based Synthetic Generator (Built-in)
def generate_wafer_burnin_data(n_rows, n_cols):
    np.random.seed(42)
    total_dies = n_rows * n_cols
    die_ids = [f"DIE_{r}_{c}" for r in range(n_rows) for c in range(n_cols)]
    
    val_0h = np.random.normal(10.0, 1.2, total_dies)
    outlier_idx = np.random.choice(total_dies, size=max(1, int(0.05 * total_dies)), replace=False)
    val_0h[outlier_idx] += np.random.uniform(18.0, 25.0, len(outlier_idx))
    
    kinetic_rate = np.random.uniform(0.15, 0.35, total_dies)
    latent_idx = np.random.choice([i for i in range(total_dies) if i not in outlier_idx], size=max(1, int(0.08 * total_dies)), replace=False)
    kinetic_rate[latent_idx] += np.random.uniform(1.8, 3.2, len(latent_idx))
    
    val_24h = val_0h + kinetic_rate * (24 ** 0.5) + np.random.normal(0, 0.1, total_dies)
    val_96h = val_0h + kinetic_rate * (96 ** 0.5) + np.random.normal(0, 0.2, total_dies)
    val_168h = val_0h + kinetic_rate * (168 ** 0.5) + np.random.normal(0, 0.3, total_dies)
    
    return pd.DataFrame({
        'die_id': die_ids,
        'grid_x': [c for _ in range(n_rows) for c in range(n_cols)],
        'grid_y': [r for r in range(n_rows) for _ in range(n_cols)],
        'val_0h': np.round(val_0h, 3),
        'val_24h': np.round(val_24h, 3),
        'val_96h': np.round(val_96h, 3),
        'val_168h_actual': np.round(val_168h, 3),
        'datasheet_max': 50.0
    })

# 3. ML Pipeline Execution
df_raw = generate_wafer_burnin_data(grid_dim, grid_dim)

# Module A: DPAT Screening
median = df_raw['val_0h'].median()
iqr = df_raw['val_0h'].quantile(0.75) - df_raw['val_0h'].quantile(0.25)
dpat_lower = median - (dpat_k * iqr)
dpat_upper = median + (dpat_k * iqr)
dpat_outliers = (df_raw['val_0h'] < dpat_lower) | (df_raw['val_0h'] > dpat_upper)

# Module B: Time-Series Drift Regression
X = pd.DataFrame()
X['val_0h'] = df_raw['val_0h']
X['val_24h'] = df_raw['val_24h']
X['delta_24_0'] = df_raw['val_24h'] - df_raw['val_0h']
X['early_slope'] = X['delta_24_0'] / 24.0

reg = HistGradientBoostingRegressor(random_state=42)
reg.fit(X, df_raw['val_168h_actual'])
pred_168h = reg.predict(X)
pred_drift_rate = (pred_168h - df_raw['val_24h']) / (168.0 - 24.0)

typical_slope = np.median(X['early_slope'])
slope_iqr = np.percentile(X['early_slope'], 75) - np.percentile(X['early_slope'], 25) + 1e-6
max_slope_limit = typical_slope + (slope_k * slope_iqr)

drift_reject = (pred_drift_rate > max_slope_limit) | (pred_168h > df_raw['datasheet_max'])
status = np.where(dpat_outliers | drift_reject, 'REJECT', 'PASS')

df_raw['pred_168h'] = np.round(pred_168h, 3)
df_raw['status'] = status

# 4. KPI Summary
tot = len(df_raw)
rej = int((df_raw['status'] == 'REJECT').sum())
pas = tot - rej

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Tested Dies", f"{tot} units")
c2.metric("Screened / Passed", f"{pas} units", delta="Flight Ready")
c3.metric("Early Rejections", f"{rej} units", delta=f"{(rej/tot)*100:.1f}% Yield Loss", delta_color="inverse")
c4.metric("Burn-In Hours Saved", f"{rej * 144:,} hrs", delta="85.7% per reject")

st.divider()

# 5. Visuals Row
col_left, col_right = st.columns([5, 5])

with col_left:
    st.subheader("🗺️ Wafer Screening Heatmap")
    fig_map = px.scatter(
        df_raw,
        x='grid_x',
        y='grid_y',
        color='status',
        color_discrete_map={'PASS': '#2e7d32', 'REJECT': '#d32f2f'},
        hover_data=['die_id', 'val_0h', 'val_24h', 'pred_168h']
    )
    fig_map.update_traces(marker=dict(size=16, symbol='square', line=dict(width=1, color='black')))
    st.plotly_chart(fig_map, use_container_width=True)

with col_right:
    st.subheader("🔍 Component Drift Inspector")
    sel_die = st.selectbox("Select Die ID:", options=df_raw['die_id'].tolist())
    die_row = df_raw[df_raw['die_id'] == sel_die].iloc[0]

    fig_drift = go.Figure()
    fig_drift.add_trace(go.Scatter(x=[0, 24, 96, 168], y=[die_row['val_0h'], die_row['val_24h'], die_row['val_96h'], die_row['val_168h_actual']], mode='lines+markers', name='Actual', line=dict(color='#1976d2', width=3)))
    fig_drift.add_trace(go.Scatter(x=[24, 168], y=[die_row['val_24h'], die_row['pred_168h']], mode='lines+markers', name='ML Forecast (24h->168h)', line=dict(color='#f57c00', dash='dash', width=3)))
    fig_drift.add_hline(y=50.0, line_dash="dot", line_color="red", annotation_text="Datasheet Max (50µA)")
    st.plotly_chart(fig_drift, use_container_width=True)

# 6. QA Audit Card
st.subheader("📋 QA Inspector Audit Card")
reason = "DPAT Outlier or Accelerated Wear Drift" if die_row['status'] == 'REJECT' else "Nominal parametric stability verified."
st.info(f"**Die:** `{sel_die}` | **Decision:** `{die_row['status']}` | **Predicted 168h:** `{die_row['pred_168h']} µA`\n\n**Diagnosis:** {reason}")