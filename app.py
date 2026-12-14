
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px
import os

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AeroGuard AI",
    page_icon="✈️",
    layout="wide"
)

BASE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------
# LOAD MODELS AND DATA
# ---------------------------------

@st.cache_resource
def load_models():
    model = joblib.load(
        f"{BASE}/models/aeroguard_xgboost.pkl"
    )

    anomaly_model = joblib.load(
        f"{BASE}/models/aeroguard_isolation_forest.pkl"
    )

    features = joblib.load(
        f"{BASE}/models/feature_columns.pkl"
    )

    explainer = shap.TreeExplainer(model)

    return model, anomaly_model, features, explainer


@st.cache_data
def load_data():
    dashboard = pd.read_csv(
        f"{BASE}/data/dashboard_data.csv"
    )

    sensor_history = pd.read_csv(
        f"{BASE}/data/test_sensor_history.csv"
    )

    return dashboard, sensor_history


model, anomaly_model, features, explainer = load_models()
dashboard, sensor_history = load_data()

# ---------------------------------
# HEADER
# ---------------------------------

st.title("✈️ AeroGuard AI")
st.subheader("Aircraft Engine Health Monitoring & RUL Prediction")

st.markdown(
    "An AI-powered research prototype for remaining useful life "
    "prediction and unusual sensor-pattern detection."
)

st.divider()

# ---------------------------------
# MAIN METRICS
# ---------------------------------

total_engines = len(dashboard)

normal_count = (
    dashboard["Status"] == "Normal"
).sum()

anomaly_count = (
    dashboard["Status"] == "Anomaly"
).sum()

average_rul = dashboard["Predicted_RUL"].mean()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Engines", total_engines)
c2.metric("Normal Patterns", normal_count)
c3.metric("Anomaly Patterns", anomaly_count)
c4.metric("Average Predicted RUL", f"{average_rul:.1f} cycles")

st.divider()

# ---------------------------------
# ENGINE SELECTION
# ---------------------------------

st.header("Engine Analysis")

engine_ids = sorted(
    dashboard["engine_id"].unique()
)

selected_engine = st.selectbox(
    "Select Engine ID",
    engine_ids
)

engine_row = dashboard[
    dashboard["engine_id"] == selected_engine
].iloc[0]

engine_sensor_data = sensor_history[
    sensor_history["engine_id"] == selected_engine
].sort_values("cycle")

# ---------------------------------
# SELECTED ENGINE METRICS
# ---------------------------------

st.subheader(f"Engine {selected_engine} Overview")

a, b, c = st.columns(3)

a.metric(
    "Predicted RUL",
    f"{engine_row['Predicted_RUL']:.2f} cycles"
)

b.metric(
    "Anomaly Score",
    f"{engine_row['Anomaly_Score']:.4f}"
)

c.metric(
    "Detection Status",
    engine_row["Status"]
)

if engine_row["Status"] == "Anomaly":
    st.warning(
        "Unusual sensor pattern detected. "
        "Further investigation is recommended."
    )
else:
    st.success(
        "No unusual sensor pattern detected by the model."
    )

st.info(
    "These outputs are research-model results, not certified "
    "aircraft maintenance or safety decisions."
)

st.divider()

# ---------------------------------
# RUL COMPARISON CHART
# ---------------------------------

st.header("RUL Prediction Analysis")

fig_rul = px.bar(
    dashboard,
    x="engine_id",
    y="Predicted_RUL",
    color="Status",
    title="Predicted Remaining Useful Life by Engine",
    labels={
        "engine_id": "Engine ID",
        "Predicted_RUL": "Predicted RUL (cycles)"
    }
)

st.plotly_chart(fig_rul, use_container_width=True)

# ---------------------------------
# SENSOR MONITORING
# ---------------------------------

st.header("Sensor Monitoring")

available_sensors = [
    f for f in features
    if f.startswith("sensor_")
]

selected_sensor = st.selectbox(
    "Select Sensor",
    available_sensors
)

if not engine_sensor_data.empty:
    fig_sensor = px.line(
        engine_sensor_data,
        x="cycle",
        y=selected_sensor,
        title=f"{selected_sensor} Trend – Engine {selected_engine}",
        markers=True
    )

    st.plotly_chart(
        fig_sensor,
        use_container_width=True
    )
else:
    st.warning("Sensor history is unavailable for this engine.")

st.divider()

# ---------------------------------
# SHAP EXPLANATION
# ---------------------------------

st.header("Explainable AI – SHAP")

selected_features = engine_sensor_data.tail(1)[features]

if not selected_features.empty:

    shap_values = explainer.shap_values(
        selected_features
    )

    contributions = np.asarray(shap_values)

    if contributions.ndim == 3:
        contributions = contributions[0, :, 0]
    elif contributions.ndim == 2:
        contributions = contributions[0]

    shap_df = pd.DataFrame({
        "Feature": features,
        "SHAP Contribution": contributions
    })

    shap_df["Absolute Contribution"] = (
        shap_df["SHAP Contribution"].abs()
    )

    shap_df = shap_df.sort_values(
        "Absolute Contribution",
        ascending=False
    ).head(10)

    fig_shap = px.bar(
        shap_df.sort_values("SHAP Contribution"),
        x="SHAP Contribution",
        y="Feature",
        orientation="h",
        title="Top 10 Features Influencing RUL Prediction"
    )

    st.plotly_chart(
        fig_shap,
        use_container_width=True
    )

    st.caption(
        "Positive SHAP contributions push the model prediction higher; "
        "negative contributions push it lower."
    )

st.divider()

# ---------------------------------
# ANOMALY TABLE
# ---------------------------------

st.header("Engine Anomaly Report")

st.dataframe(
    dashboard.sort_values(
        "Anomaly_Score"
    ),
    use_container_width=True
)

# ---------------------------------
# DOWNLOAD REPORT
# ---------------------------------

st.header("Download Reports")

csv_data = dashboard.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Engine Report (CSV)",
    data=csv_data,
    file_name="AeroGuard_AI_Engine_Report.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "AeroGuard AI | NASA C-MAPSS FD001 Research Prototype"
)
