import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Marine ML Predictor 🌊", layout="wide")

st.title("🌊 Marine Ecosystem ML Predictor")
st.markdown("Predict *Species Count* (Regression) or *Coral Bleaching Risk* (Classification) using trained ML models.")

# Sidebar
st.sidebar.header("⚙ Select Model Type")
model_type = st.sidebar.selectbox("Choose model type:", ["Regression", "Classification"])

# ------------------ REGRESSION ------------------
if model_type == "Regression":
    st.header("🐠 Regression Model: Predict Species Observed")
    model = joblib.load("best_model_regression.pkl")
    scaler = joblib.load("scaler_regression.pkl")

    st.subheader("🎛 Enter Environmental Conditions")
    with st.form("regression_input_form"):
        sst = st.number_input("SST (°C)", 10.0, 40.0, 27.0)
        ph = st.number_input("pH Level", 6.0, 9.0, 8.1)
        severity = st.slider("Bleaching Severity (0–1)", 0.0, 1.0, 0.2)
        heatwave = st.selectbox("Marine Heatwave (0=No, 1=Yes)", [0, 1])
        lat = st.number_input("Latitude", -90.0, 90.0, 20.0)
        lon = st.number_input("Longitude", -180.0, 180.0, 72.0)
        year = st.number_input("Year", 2000, 2030, 2024)
        month = st.slider("Month", 1, 12, 5)
        location = st.selectbox("Location Code", [1, 2, 3, 4])
        submitted = st.form_submit_button("Predict Species Count")

    if submitted:
        input_data = np.array([[sst, ph, severity, heatwave, lat, lon, year, month, location]])
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0]
        st.success(f"🌿 Predicted Species Observed: *{prediction:.2f}*")

# ------------------ CLASSIFICATION ------------------
elif model_type == "Classification":
    st.header("🪸 Classification Model: Predict Bleaching Risk")
    model = joblib.load("best_model_classification.pkl")
    scaler = joblib.load("scaler_classification.pkl")

    st.subheader("🎛 Enter Environmental Conditions")
    with st.form("classification_input_form"):
        sst = st.number_input("SST (°C)", 10.0, 40.0, 28.0)
        ph = st.number_input("pH Level", 6.0, 9.0, 8.0)
        heatwave = st.selectbox("Marine Heatwave (0=No, 1=Yes)", [0, 1])
        lat = st.number_input("Latitude", -90.0, 90.0, 18.0)
        lon = st.number_input("Longitude", -180.0, 180.0, 75.0)
        year = st.number_input("Year", 2000, 2030, 2024)
        location = st.selectbox("Location Code", [1, 2, 3, 4])
        month = st.slider("Month", 1, 12, 5)
        submitted = st.form_submit_button("Predict Bleaching Risk")

    if submitted:
        Month_Sin = np.sin(2 * np.pi * month / 12)
        Month_Cos = np.cos(2 * np.pi * month / 12)
        Temp_Anomaly = sst - 28.5372
        Acid_Stress = 8.1 - ph
        Heat_Stress = int(sst > 30)
        SST_Heat_Interaction = sst * Heat_Stress
        pH_Acid_Interaction = ph * Acid_Stress
        MarineHeat_TempAnomaly = heatwave * Temp_Anomaly

        input_data = np.array([[sst, ph, heatwave, lat, lon, year, location,
                                Month_Sin, Month_Cos, Temp_Anomaly, Acid_Stress,
                                Heat_Stress, SST_Heat_Interaction, pH_Acid_Interaction,
                                MarineHeat_TempAnomaly]])
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0]
        risk = "High" if prediction == 1 else "Low"
        st.success(f"🪸 Predicted Bleaching Risk: *{risk}*")

st.markdown("---")
st.caption("🌍 Developed as part of a Marine Ecosystem ML Prototype Project.")
