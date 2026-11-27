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

# Automatically get correct feature names from model
FEATURES = model.feature_names_in_.tolist()

# --------------------------------------------------
# WHO LIMITS (Match training columns exactly)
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
# PREMIUM UI
# --------------------------------------------------
st.markdown("""
<style>
body {background: linear-gradient(135deg,#0f172a,#1e293b);}
h1,h2,h3,h4 {color:white;}

.safe-box {
    background: linear-gradient(135deg,#065f46,#059669);
    padding: 25px;
    border-radius: 16px;
    color: white;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

.unsafe-box {
    background: linear-gradient(135deg,#7f1d1d,#dc2626);
    padding: 25px;
    border-radius: 16px;
    color: white;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='text-align:center;'>💧 Water Quality Prediction Using Data Science Techniques</h1>",
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["🔬 Smart Prediction", "📊 Bulk Analysis"])

# --------------------------------------------------
# SCIENTIFIC WEIGHTED WQI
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

        colA, colB = st.columns([1, 1])

        # ------------------ WQI Gauge ------------------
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
            gauge.update_layout(height=350)
            st.plotly_chart(gauge, use_container_width=True)

        # ------------------ Prediction Box ------------------
        with colB:
            if prediction == 1:
                st.markdown(f"""
                <div class="safe-box">
                💧 SAFE FOR DRINKING <br><br>
                AI Confidence: {confidence}%
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="unsafe-box">
                ⚠ UNSAFE FOR DRINKING <br><br>
                AI Confidence: {confidence}%
                </div>
                """, unsafe_allow_html=True)

        # ------------------ AI Confidence Breakdown ------------------
        st.markdown("## 🤖 AI Prediction Confidence Breakdown")

        prob_df = pd.DataFrame({
            "Class": model.classes_,
            "Probability": probabilities
        })

        prob_chart = px.bar(
            prob_df,
            x="Class",
            y="Probability",
            color="Probability",
            color_continuous_scale="blues",
            text=prob_df["Probability"].apply(lambda x: f"{round(x*100,2)}%")
        )

        st.plotly_chart(prob_chart, use_container_width=True)

        # ------------------ WHO Comparison ------------------
        st.markdown("## ⚖ WHO Compliance Comparison")

        who_df = pd.DataFrame({
            "Parameter": FEATURES,
            "Actual Value": [input_dict[f] for f in FEATURES],
            "WHO Limit": [WHO_LIMITS.get(f, 0) for f in FEATURES]
        })

        who_chart = px.bar(
            who_df,
            x="Parameter",
            y=["Actual Value", "WHO Limit"],
            barmode="group"
        )

        st.plotly_chart(who_chart, use_container_width=True)

        # ------------------ Radar Chart ------------------
        st.markdown("## 🕸 Parameter Risk Profile")

        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(
            r=[input_dict[f] for f in FEATURES],
            theta=FEATURES,
            fill='toself'
        ))

        radar.update_layout(height=450, polar=dict(radialaxis=dict(visible=True)))
        st.plotly_chart(radar, use_container_width=True)

        # ------------------ Feature Importance ------------------
        if hasattr(model, "feature_importances_"):

            st.markdown("## 📊 Advanced Feature Importance")

            imp_df = pd.DataFrame({
                "Feature": FEATURES,
                "Importance": model.feature_importances_
            }).sort_values(by="Importance", ascending=False)

            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="viridis"
            )

            st.plotly_chart(fig_imp, use_container_width=True)
            st.info(f"🔍 Most Influential Parameter: {imp_df.iloc[0]['Feature']}")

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
