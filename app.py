import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, classification_report
)

st.set_page_config(page_title="Marine ML Dashboard 🌊", layout="wide")

st.title("🌊 Marine Ecosystem ML Prototype")
st.markdown("This prototype demonstrates ML models for predicting **species count** (Regression) and **coral bleaching risk** (Classification).")

# Sidebar
st.sidebar.header("⚙️ Select Model Type")
model_type = st.sidebar.selectbox("Choose model type:", ["Regression", "Classification"])

uploaded_file = st.sidebar.file_uploader("📂 Upload CSV dataset", type=["csv"])

# ===== Dataset Upload Mode =====
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())
    st.write(f"Shape: {df.shape}")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month

    # ====================== REGRESSION ============================
    if model_type == "Regression":
        st.header("🐠 Regression Model: Predict Species Observed")

        model = joblib.load("best_model_regression.pkl")
        scaler = joblib.load("scaler_regression.pkl")

        features = ['SST (°C)', 'pH Level', 'Bleaching Severity', 'Marine Heatwave',
                    'Latitude', 'Longitude', 'Year', 'Month', 'Location']
        features = [f for f in features if f in df.columns]

        # -------- Dataset Prediction --------
        if all(col in df.columns for col in features):
            X = df[features].copy()

            # Convert text to numeric if any
            for col in X.columns:
                if X[col].dtype == 'object':
                    X[col] = X[col].replace({
                        'High': 1, 'Low': 0,
                        'Yes': 1, 'No': 0,
                        'True': 1, 'False': 0
                    })
                    X[col] = pd.to_numeric(X[col], errors='coerce')

            X = X.dropna()

            if len(X) == 0:
                st.error("⚠️ No valid data rows found for prediction. Please check your CSV columns or data.")
            else:
                X_scaled = scaler.transform(X)
                preds = model.predict(X_scaled)

                df["Predicted Species"] = preds
                st.subheader("📈 Predictions")
                st.dataframe(df[[*features, "Predicted Species"]].head())

                # Evaluation
                if "Species Observed" in df.columns:
                    y_true = df["Species Observed"].iloc[:len(preds)]
                    mae = mean_absolute_error(y_true, preds)
                    rmse = np.sqrt(mean_squared_error(y_true, preds))
                    r2 = r2_score(y_true, preds)

                    st.subheader("📊 Model Evaluation")
                    st.write(f"**MAE:** {mae:.3f} | **RMSE:** {rmse:.3f} | **R²:** {r2:.3f}")
        else:
            st.error("Dataset missing required regression features.")


        # -------- User Input Section --------
        st.markdown("---")
        st.subheader("🎛️ Try Manual Input (Optional)")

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
            st.success(f"🌿 Predicted Species Observed: **{prediction:.2f}**")

    # ====================== CLASSIFICATION ============================
    elif model_type == "Classification":
        st.header("🪸 Classification Model: Predict Bleaching Risk")

        model = joblib.load("best_model_classification.pkl")
        scaler = joblib.load("scaler_classification.pkl")

        features = ['SST (°C)', 'pH Level', 'Marine Heatwave', 'Latitude', 'Longitude', 'Year']
        features = [f for f in features if f in df.columns]

        # -------- Dataset Prediction --------
        if all(col in df.columns for col in features):
            X = df[features].dropna()

            if len(X) == 0:
                st.error("⚠️ No valid data rows found for prediction. Please check your CSV columns or data.")
            else:
                X_scaled = scaler.transform(X)
                preds = model.predict(X_scaled)

                df["Predicted Risk"] = ["High" if p == 1 else "Low" for p in preds]
                st.subheader("📈 Predicted Bleaching Risk")
                st.dataframe(df[[*features, "Predicted Risk"]].head())

            if "Bleaching_Risk" in df.columns:
                y_true = df["Bleaching_Risk"]
                acc = accuracy_score(y_true, preds)
                f1 = f1_score(y_true, preds)
                st.subheader("📊 Model Evaluation")
                st.write(f"**Accuracy:** {acc:.3f} | **F1-score:** {f1:.3f}")

                st.text("Classification Report:")
                st.text(classification_report(y_true, preds))

                fig = px.bar(x=["Accuracy", "F1-score"], y=[acc, f1],
                             color=["Accuracy", "F1-score"], title="Classification Metrics")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("🌡️ Domain Visualization")
            fig4 = px.scatter(df, x="SST (°C)", y="pH Level", color="Predicted Risk",
                              title="Predicted Coral Bleaching Risk Zones")
            st.plotly_chart(fig4, use_container_width=True)

            fig5 = px.histogram(df, x="Predicted Risk", color="Predicted Risk",
                                title="Distribution of Predicted Bleaching Risks")
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.error("Dataset missing required classification features.")

        st.markdown("---")
        st.subheader("🎛️ Try Manual Input (Optional)")

        with st.form("classification_input_form"):
            sst = st.number_input("SST (°C)", 10.0, 40.0, 28.0)
            ph = st.number_input("pH Level", 6.0, 9.0, 8.0)
            heatwave = st.selectbox("Marine Heatwave (0=No, 1=Yes)", [0, 1])
            lat = st.number_input("Latitude", -90.0, 90.0, 18.0)
            lon = st.number_input("Longitude", -180.0, 180.0, 75.0)
            year = st.number_input("Year", 2000, 2030, 2024)

            submitted = st.form_submit_button("Predict Bleaching Risk")

        if submitted:
            input_data = np.array([[sst, ph, heatwave, lat, lon, year]])
            scaled_input = scaler.transform(input_data)
            prediction = model.predict(scaled_input)[0]
            risk = "High" if prediction == 1 else "Low"
            st.success(f"🪸 Predicted Bleaching Risk: **{risk}**")

else:
    st.info("👆 Upload a CSV file to start analysis.")
