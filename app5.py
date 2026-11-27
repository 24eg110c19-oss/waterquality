import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Water Quality Prediction Using Data Science Techniques",
    layout="wide"
)

model = joblib.load("water_quality_model.pkl")
FEATURES = model.feature_names_in_.tolist()

# --------------------------------------------------
# WHO LIMITS
# --------------------------------------------------
WHO_LIMITS = {
    "ph": 8.5,
    "Hardness": 300,
    "Solids": 500,
    "Chloramines": 4,
    "Sulfate": 250,
    "Conductivity": 800,
    "Organic_carbon": 15,
    "Trihalomethanes": 80,
    "Turbidity": 5
}

# --------------------------------------------------
# PREMIUM DASHBOARD UI
# --------------------------------------------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(-45deg,#0f172a,#1e293b,#0f2027,#111827);
    background-size: 400% 400%;
    animation: gradientMove 12s ease infinite;
    color: #f1f5f9;
}

@keyframes gradientMove {
    0% {background-position:0% 50%;}
    50% {background-position:100% 50%;}
    100% {background-position:0% 50%;}
}

section[data-testid="stSidebar"] {
    background-color:#0b1120;
}

.glass-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(14px);
    border-radius:18px;
    padding:25px;
    border:1px solid rgba(255,255,255,0.08);
    box-shadow:0 8px 32px rgba(0,0,0,0.3);
}

.safe-box {
    background: linear-gradient(135deg,#065f46,#10b981);
    padding:25px;
    border-radius:16px;
    color:white;
    text-align:center;
    font-size:22px;
    font-weight:bold;
    box-shadow:0 0 20px rgba(16,185,129,0.5);
}

.unsafe-box {
    background: linear-gradient(135deg,#7f1d1d,#ef4444);
    padding:25px;
    border-radius:16px;
    color:white;
    text-align:center;
    font-size:22px;
    font-weight:bold;
    box-shadow:0 0 20px rgba(239,68,68,0.5);
}

div.stButton > button {
    background: linear-gradient(90deg,#06b6d4,#3b82f6);
    color:white;
    border-radius:12px;
    font-weight:bold;
    height:3em;
    border:none;
}

.footer {
    text-align:center;
    opacity:0.6;
    margin-top:40px;
    font-size:14px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div style='text-align:center; padding:20px;'>
<h1 style='font-size:42px; font-weight:700;'>💧 AI Water Intelligence Dashboard</h1>
<p style='font-size:18px; opacity:0.8;'>
Real-Time ML Prediction • WHO Compliance • Scientific WQI • Risk Profiling
</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔬 Smart Prediction", "📊 Bulk Analysis"])

# --------------------------------------------------
# WQI FUNCTION
# --------------------------------------------------
def calculate_wqi(values):

    weights = {
        "ph": 4,
        "Hardness": 2,
        "Solids": 4,
        "Chloramines": 3,
        "Sulfate": 4,
        "Conductivity": 2,
        "Organic_carbon": 2,
        "Trihalomethanes": 3,
        "Turbidity": 5
    }

    weighted_sum = 0
    weight_total = 0

    for param in FEATURES:
        if param in WHO_LIMITS:
            value = values[param]
            limit = WHO_LIMITS[param]
            rating = min((value / limit) * 100, 100)
            weighted_sum += rating * weights[param]
            weight_total += weights[param]

    wqi = 100 - (weighted_sum / weight_total)
    return round(np.clip(wqi, 0, 100), 2)

# --------------------------------------------------
# TAB 1 — SMART PREDICTION
# --------------------------------------------------
with tab1:

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        ph = st.number_input("pH", 0.0, 14.0, 7.0)
        hardness = st.number_input("Hardness", 0.0, 500.0, 150.0)
        solids = st.number_input("Solids", 0.0, 30000.0, 500.0)

    with col2:
        chloramines = st.number_input("Chloramines", 0.0, 20.0, 3.0)
        sulfate = st.number_input("Sulfate", 0.0, 1000.0, 200.0)
        organic_carbon = st.number_input("Organic Carbon", 0.0, 30.0, 10.0)

    with col3:
        trihalomethanes = st.number_input("Trihalomethanes", 0.0, 200.0, 50.0)
        turbidity = st.number_input("Turbidity", 0.0, 20.0, 3.0)
        conductivity = st.number_input("Conductivity", 0.0, 2000.0, 400.0)

    if st.button("🚀 Run AI Analysis"):

        input_dict = {
            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity
        }

        input_df = pd.DataFrame([input_dict])[FEATURES]

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        confidence = round(np.max(probabilities) * 100, 2)

        wqi_score = calculate_wqi(input_dict)

        colA, colB = st.columns(2)

        with colA:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=wqi_score,
                title={'text': "Water Quality Index"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'steps': [
                        {'range': [0, 40], 'color': "#7f1d1d"},
                        {'range': [40, 70], 'color': "#ca8a04"},
                        {'range': [70, 100], 'color': "#065f46"},
                    ],
                    'bar': {'color': "white"}
                }
            ))
            st.plotly_chart(gauge, use_container_width=True)

        with colB:
            if prediction == 1:
                st.markdown(f"<div class='safe-box'>💧 SAFE FOR DRINKING<br><br>AI Confidence: {confidence}%</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='unsafe-box'>⚠ UNSAFE FOR DRINKING<br><br>AI Confidence: {confidence}%</div>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# TAB 2 — BULK ANALYSIS
# --------------------------------------------------
with tab2:

    st.markdown("### Upload CSV for Bulk AI Analysis")
    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        data = pd.read_csv(file)

        try:
            data = data[FEATURES]
            predictions = model.predict(data)
            probabilities = model.predict_proba(data)[:, 1]

            data["Prediction"] = predictions
            data["Confidence"] = probabilities

            st.dataframe(data.head())
            st.plotly_chart(px.pie(data, names="Prediction"), use_container_width=True)
            st.plotly_chart(px.histogram(data, x="Confidence"), use_container_width=True)

            csv = data.to_csv(index=False).encode()
            st.download_button("Download Results", csv, "water_predictions.csv")

        except Exception:
            st.error("CSV format must match model feature columns exactly.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("""
<div class="footer">
AI Water Intelligence System • Built Using Machine Learning & Data Science
</div>
""", unsafe_allow_html=True)
