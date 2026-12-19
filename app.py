import os
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from monitoring import log_prediction


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DECISION_THRESHOLD = 0.60

# ── Custom CSS (works cleanly in both dark & light themes) ─────────────────────
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(230, 57, 70, 0.16), rgba(69, 123, 157, 0.14));
        border: 1px solid rgba(230, 57, 70, 0.28);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #ff6b78;
        background: rgba(230, 57, 70, 0.15);
        border: 1px solid rgba(230, 57, 70, 0.35);
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.85;
        margin: 0;
    }
    .section-header {
        font-size: 1.05rem;
        font-weight: 700;
        padding-bottom: 0.45rem;
        margin-bottom: 0.85rem;
        border-bottom: 2px solid rgba(230, 57, 70, 0.35);
    }
    .kpi-card {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.82rem;
        opacity: 0.75;
        margin-bottom: 0.25rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
    }
    .result-banner {
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        margin-top: 1rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
    }
    .result-high {
        background: rgba(230, 57, 70, 0.14);
        border-left: 6px solid #E63946;
    }
    .result-low {
        background: rgba(42, 157, 143, 0.14);
        border-left: 6px solid #2A9D8F;
    }
    .gauge-wrap {
        margin-top: 1rem;
        margin-bottom: 0.4rem;
    }
    .gauge-track {
        position: relative;
        height: 14px;
        border-radius: 999px;
        background: linear-gradient(90deg, #2A9D8F 0%, #E9C46A 58%, #E63946 100%);
        overflow: visible;
    }
    .gauge-marker {
        position: absolute;
        top: -5px;
        width: 4px;
        height: 24px;
        background: #ffffff;
        border: 2px solid #1d3557;
        border-radius: 3px;
        transform: translateX(-50%);
    }
    .gauge-thresh {
        position: absolute;
        top: -3px;
        width: 2px;
        height: 20px;
        border-left: 2px dashed rgba(255, 255, 255, 0.85);
        transform: translateX(-50%);
    }
    .factor-pill {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        margin: 0.2rem 0.35rem 0.2rem 0;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 500;
        background: rgba(230, 57, 70, 0.14);
        border: 1px solid rgba(230, 57, 70, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Load artefacts ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    if os.path.exists("preprocessor.pkl"):
        try:
            preprocessor = joblib.load("preprocessor.pkl")
        except Exception:
            with open("preprocessor.pkl", "rb") as f:
                preprocessor = pickle.load(f)
    else:
        raise FileNotFoundError("preprocessor.pkl not found.")

    model_path = "model.keras" if os.path.exists("model.keras") else "heart_disease_ann.keras"
    if not os.path.exists(model_path):
        raise FileNotFoundError("model.keras (or heart_disease_ann.keras) not found.")

    model = tf.keras.models.load_model(model_path)
    return preprocessor, model, model_path


try:
    preprocessor, model, loaded_model_name = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📦 System Status")
    if artifacts_loaded:
        st.success(f"Loaded `{loaded_model_name}` & `preprocessor.pkl`")
    else:
        st.error("Model artefacts missing")

    st.divider()
    st.caption(
        "⚕️ **Disclaimer:** Academic Deep Learning demonstration only. "
        "Not a substitute for professional medical diagnosis."
    )

# ── Hero Header ────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">Deep Learning • Keras ANN</div>
        <div class="hero-title">❤️ Heart Disease Risk Prediction</div>
        <p class="hero-subtitle">
            Complete the patient clinical, lifestyle, and medical history profile below to estimate
            cardiovascular disease risk in real time.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Make sure `preprocessor.pkl` and `model.keras` are in the same "
        f"directory as this script.\n\n`{load_error}`"
    )
    st.stop()

# ── Input form ─────────────────────────────────────────────────────────────────
AGE_CATEGORIES = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
    "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
]
GEN_HEALTH_OPTIONS = ["Poor", "Fair", "Good", "Very good", "Excellent"]
RACE_OPTIONS = [
    "White",
    "Hispanic",
    "Black",
    "Other",
    "Asian",
    "American Indian/Alaskan Native",
]
DIABETIC_OPTIONS = [
    "No",
    "Yes",
    "No, borderline diabetes",
    "Yes (during pregnancy)",
]

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown('<div class="section-header">👤 Patient Profile</div>', unsafe_allow_html=True)
        gender = st.selectbox("Sex", ["Female", "Male"])
        age_category = st.selectbox("Age Category", AGE_CATEGORIES, index=6)
        origin = st.selectbox("Race / Ethnicity", RACE_OPTIONS)
        gen_health = st.selectbox("General Health", GEN_HEALTH_OPTIONS, index=2)
        diff_walking = st.selectbox("Difficulty Walking / Stairs", ["No", "Yes"])

    with col2:
        st.markdown('<div class="section-header">🏃 Lifestyle & Vitals</div>', unsafe_allow_html=True)
        bmi = st.number_input(
            "BMI (Body Mass Index)",
            min_value=10.0,
            max_value=70.0,
            value=27.3,
            step=0.1,
            help="Clipped to [15, 60] during preprocessing",
        )
        sleep_time = st.slider(
            "Sleep Time (Hours / 24h)",
            min_value=1,
            max_value=24,
            value=7,
            help="Clipped to [3, 12] during preprocessing",
        )
        physical_health = st.slider("Poor Physical Health Days (0–30)", 0, 30, 0)
        mental_health = st.slider("Poor Mental Health Days (0–30)", 0, 30, 0)
        physical_activity = st.selectbox("Regular Physical Activity", ["Yes", "No"])

    with col3:
        st.markdown('<div class="section-header">🩺 Medical History</div>', unsafe_allow_html=True)
        smoking = st.selectbox("Smoking (100+ cigarettes)", ["No", "Yes"])
        alcohol_drinking = st.selectbox("Heavy Alcohol Drinking", ["No", "Yes"])
        stroke = st.selectbox("History of Stroke", ["No", "Yes"])
        diabetic = st.selectbox("Diabetic Status", DIABETIC_OPTIONS)
        asthma = st.selectbox("Asthma", ["No", "Yes"])
        kidney_disease = st.selectbox("Kidney Disease", ["No", "Yes"])
        skin_cancer = st.selectbox("Skin Cancer", ["No", "Yes"])

    st.markdown("")
    submitted = st.form_submit_button(
        "🔍 Analyse Heart Disease Risk",
        use_container_width=True,
        type="primary",
    )

# ── Prediction ──────────────────────────────────────────────────────────────────
if submitted:
    clipped_bmi = float(np.clip(bmi, 15.0, 60.0))
    clipped_sleep = int(np.clip(sleep_time, 3, 12))

    row = pd.DataFrame([{
        "BMI":               clipped_bmi,
        "Smoking":           smoking,
        "AlcoholDrinking":   alcohol_drinking,
        "Stroke":            stroke,
        "PhysicalHealth":    int(physical_health),
        "MentalHealth":      int(mental_health),
        "DiffWalking":       diff_walking,
        "gender":            gender,
        "AgeCategory":       age_category,
        "origin":            origin,
        "Diabetic":          diabetic,
        "PhysicalActivity":  physical_activity,
        "GenHealth":         gen_health,
        "SleepTime":         clipped_sleep,
        "Asthma":            asthma,
        "KidneyDisease":     kidney_disease,
        "SkinCancer":        skin_cancer,
    }])

    try:
        X_transformed = preprocessor.transform(row)
        prob = float(model.predict(X_transformed, verbose=0)[0][0])
        prediction = int(prob >= DECISION_THRESHOLD)

        # Monitoring: save this prediction to prediction_log.csv
        try:
            log_prediction(row, prob)
        except Exception as log_err:
            st.warning(f"Logging failed: {log_err}")

        pct = min(max(prob * 100.0, 0.0), 100.0)

        st.divider()
        st.subheader("📊 Risk Assessment Result")

        k1, k2 = st.columns(2)
        status_text = "HIGH RISK" if prediction == 1 else "LOW RISK"
        status_color = "#E63946" if prediction == 1 else "#2A9D8F"

        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Predicted Probability</div>
                    <div class="kpi-value" style="color: {status_color};">{prob:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Classification</div>
                    <div class="kpi-value" style="color: {status_color};">{status_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Visual risk meter
        st.markdown(
            f"""
            <div class="gauge-wrap">
                <div class="gauge-track">
                    <div class="gauge-marker" style="left: {pct:.1f}%;" title="Predicted {prob:.1%}"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.78rem; opacity:0.7; margin-top:0.35rem;">
                    <span>0% (Low Risk)</span>
                    <span>100% (High Risk)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if prediction == 1:
            st.markdown(
                f"""
                <div class="result-banner result-high">
                    <h4 style="margin:0 0 0.4rem 0;">🚨 Elevated Heart Disease Risk Detected ({prob:.1%})</h4>
                    <p style="margin:0;">
                        The model indicates an elevated cardiovascular risk profile.
                        Consider consulting a healthcare professional for further evaluation.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-banner result-low">
                    <h4 style="margin:0 0 0.4rem 0;">✅ Low Heart Disease Risk ({prob:.1%})</h4>
                    <p style="margin:0;">
                        The model indicates a low cardiovascular risk profile.
                        Maintain healthy sleep, physical activity, and routine medical checkups.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Notable clinical / lifestyle risk indicators selected
        factors = []
        if smoking == "Yes":
            factors.append("Smoking History")
        if stroke == "Yes":
            factors.append("Prior Stroke")
        if diabetic in ("Yes", "No, borderline diabetes"):
            factors.append(f"Diabetic ({diabetic})")
        if diff_walking == "Yes":
            factors.append("Difficulty Walking")
        if gen_health in ("Poor", "Fair"):
            factors.append(f"General Health: {gen_health}")
        if kidney_disease == "Yes":
            factors.append("Kidney Disease")
        if physical_activity == "No":
            factors.append("No Regular Physical Activity")
        if clipped_bmi >= 30.0:
            factors.append(f"Elevated BMI ({clipped_bmi:.1f})")

        if factors:
            pills_html = "".join(f'<span class="factor-pill">{f}</span>' for f in factors)
            st.markdown(
                f"<div style='margin-top:1rem;'><strong>Notable Risk Indicators:</strong><br>{pills_html}</div>",
                unsafe_allow_html=True,
            )

        with st.expander("📋 View Input Features"):
            st.dataframe(row, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Heart Disease Prediction"
)