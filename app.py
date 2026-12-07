import sqlite3
from datetime import datetime
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

DB_PATH = "heart.db"
MODEL_PATH = "heart_model.pkl"
THRESHOLD = 0.35

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title("Heart Disease Prediction System")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def init_predictions_table():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            age INTEGER,
            sex TEXT,
            cp TEXT,
            trestbps INTEGER,
            chol INTEGER,
            thalch INTEGER,
            oldpeak REAL,
            probability REAL,
            risk_label TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(data, probability, risk_label):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO predictions (
            timestamp, age, sex, cp, trestbps, chol, thalch, oldpeak, probability, risk_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        data["age"],
        data["sex"],
        data["cp"],
        data["trestbps"],
        data["chol"],
        data["thalch"],
        data["oldpeak"],
        round(float(probability), 4),
        risk_label
    ))
    conn.commit()
    conn.close()


def load_prediction_history():
    conn = sqlite3.connect(DB_PATH)
    df_hist = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()
    return df_hist


model = load_model()
init_predictions_table()

tab_predict, tab_history = st.tabs(["Predict", "Prediction History"])

with tab_predict:
    st.write(f"Enter the patient's clinical details below. Screening threshold is set to {THRESHOLD:.0%} to prioritize recall.")

    with st.form("patient_form"):
        st.subheader("Patient Clinical Information")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=55)
            sex = st.selectbox("Sex", ["Male", "Female"])
            cp = st.selectbox(
                "Chest Pain Type (cp)",
                ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
            )
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=130)
            chol = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=600, value=240)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            restecg = st.selectbox(
                "Resting ECG Results",
                ["normal", "st-t abnormality", "lv hypertrophy"]
            )

        with col2:
            thalch = st.number_input("Max Heart Rate Achieved (thalch)", min_value=50, max_value=250, value=150)
            exang = st.selectbox("Exercise-Induced Angina", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            oldpeak = st.number_input("ST Depression (oldpeak)", min_value=-3.0, max_value=10.0, value=1.0, step=0.1)
            slope = st.selectbox("Slope of Peak Exercise ST Segment", ["upsloping", "flat", "downsloping"])
            ca = st.selectbox("Number of Major Vessels Colored (ca)", [0.0, 1.0, 2.0, 3.0])
            thal = st.selectbox("Thalassemia (thal)", ["normal", "fixed defect", "reversable defect"])

        submitted = st.form_submit_button("Predict Heart Disease Risk")

    if submitted:
        patient_record = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalch": thalch,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }
        input_df = pd.DataFrame([patient_record])

        probability = model.predict_proba(input_df)[0][1]
        is_high_risk = probability >= THRESHOLD
        risk_label = "High Risk" if is_high_risk else "Low Risk"

        log_prediction(patient_record, probability, risk_label)

        st.divider()
        st.subheader("Prediction Result")

        if is_high_risk:
            st.error(f"High Risk of Heart Disease (Estimated Probability: {probability:.1%})")
        else:
            st.success(f"Low Risk of Heart Disease (Estimated Probability: {probability:.1%})")

        st.subheader("Model Explanation (SHAP)")
        prep = model.named_steps["preprocessor"]
        clf = model.named_steps["classifier"]

        transformed = prep.transform(input_df)
        clean_names = [
            name.replace("num__", "").replace("cat__", "")
            for name in prep.get_feature_names_out()
        ]
        transformed_df = pd.DataFrame(transformed, columns=clean_names)

        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer(transformed_df)

        fig, ax = plt.subplots()
        shap.plots.waterfall(shap_vals[0], max_display=8, show=False)
        st.pyplot(plt.gcf())
        plt.clf()

        st.caption("Disclaimer: This tool is for educational and portfolio purposes only and is not a medical diagnosis.")

with tab_history:
    st.subheader("Logged Predictions (SQLite)")
    history_df = load_prediction_history()
    if history_df.empty:
        st.info("No predictions logged yet. Run a prediction in the Predict tab to see it appear here.")
    else:
        st.dataframe(history_df, use_container_width=True)