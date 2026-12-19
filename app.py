import json
import os
import pickle

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from scipy import stats

from monitoring import LOG_FILE, log_prediction

st.set_page_config(
    page_title="Heart Disease MLOps Platform",
    page_icon="❤️",
    layout="wide",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 1.5rem; }
    .hero {
        display: flex; align-items: center; justify-content: space-between;
        background: linear-gradient(135deg, rgba(230,57,70,0.18), rgba(69,123,157,0.16));
        border: 1px solid rgba(230,57,70,0.28);
        border-radius: 18px; padding: 2.2rem 2.4rem; margin: 0.8rem 0 1rem 0;
    }
    .hero-title { font-size: 1.5rem; font-weight: 800; margin: 0 0 0.3rem 0; }
    .hero-sub { font-size: 1.02rem; opacity: 0.85; margin: 0; max-width: 560px; }
    .hero-icon { font-size: 4.2rem; line-height: 1; }
    .card-head { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.6rem; }
    .card-icon {
        width: 46px; height: 46px; border-radius: 12px; display: flex;
        align-items: center; justify-content: center; font-size: 1.4rem;
        background: rgba(230,57,70,0.14);
    }
    .card-title { font-size: 1.12rem; font-weight: 700; line-height: 1.2; }
    .card-sub { font-size: 0.9rem; opacity: 0.7; }
    .champion {
        background: rgba(69,123,157,0.14); border-radius: 10px;
        padding: 0.75rem 0.9rem; font-size: 1.02rem; margin-bottom: 0.8rem;
    }
    .kpi {
        background: rgba(128,128,128,0.08); border: 1px solid rgba(128,128,128,0.22);
        border-radius: 12px; padding: 1rem; text-align: center;
    }
    .kpi-label { font-size: 0.8rem; opacity: 0.75; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.8rem; font-weight: 800; }
    .gauge { height: 14px; border-radius: 999px; position: relative; margin: 1rem 0 0.3rem 0;
             background: linear-gradient(90deg,#2A9D8F 0%,#E9C46A 58%,#E63946 100%); }
    .gauge-marker { position: absolute; top: -5px; width: 4px; height: 24px; background: #fff;
                    border: 2px solid #1d3557; border-radius: 3px; transform: translateX(-50%); }
    .banner { border-radius: 14px; padding: 1.2rem 1.4rem; margin-top: 1rem;
              border: 1px solid rgba(128,128,128,0.25); }
    .banner-high { background: rgba(230,57,70,0.14); border-left: 6px solid #E63946; }
    .banner-low { background: rgba(42,157,143,0.14); border-left: 6px solid #2A9D8F; }
    .pill { display: inline-block; padding: 0.25rem 0.7rem; margin: 0.2rem 0.3rem 0.2rem 0;
            border-radius: 999px; font-size: 0.84rem; background: rgba(230,57,70,0.14);
            border: 1px solid rgba(230,57,70,0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)


def card_header(icon, title, subtitle):
    st.markdown(
        f'<div class="card-head"><div class="card-icon">{icon}</div>'
        f'<div><div class="card-title">{title}</div>'
        f'<div class="card-sub">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )


# ── Load model, preprocessor and dashboard data ─────────────────────────────────
@st.cache_resource
def load_artifacts():
    if not os.path.exists("preprocessor.pkl"):
        raise FileNotFoundError("preprocessor.pkl not found.")
    try:
        preprocessor = joblib.load("preprocessor.pkl")
    except Exception as joblib_err:
        try:
            with open("preprocessor.pkl", "rb") as f:
                preprocessor = pickle.load(f)
        except Exception:
            raise joblib_err
    path = "model.keras" if os.path.exists("model.keras") else "heart_disease_ann.keras"
    if not os.path.exists(path):
        raise FileNotFoundError("model.keras not found.")
    return preprocessor, tf.keras.models.load_model(path), path


@st.cache_data
def load_info():
    if os.path.exists("artifacts.json"):
        with open("artifacts.json") as f:
            return json.load(f)
    return None


def read_log():
    if LOG_FILE.exists():
        try:
            return pd.read_csv(LOG_FILE)
        except Exception:
            return None
    return None


try:
    preprocessor, model, model_name = load_artifacts()
    loaded = True
except Exception as e:
    loaded, load_error = False, str(e)

info = load_info()
THRESHOLD = info["threshold"] if info else 0.60
log = read_log()


# ── Drift calculation ───────────────────────────────────────────────────────────
def drift_table(live, ref):
    rows = []
    for col, sample in ref["numeric"].items():
        if col in live:
            vals = live[col].dropna()
            if len(vals) == 0:
                continue
            res = stats.ks_2samp(sample, vals)
            rows.append({"Feature": col, "Type": "Numeric", "Test": "KS",
                         "Effect size": float(res.statistic), "p-value": float(res.pvalue)})
    for col, props in ref["categorical"].items():
        if col in live:
            live_col = live[col].dropna()
            if len(live_col) == 0:
                continue
            cats = sorted(set(props) | set(live_col.unique()))
            q = np.array([props.get(c, 0.0) for c in cats])
            obs = live_col.value_counts().reindex(cats, fill_value=0).to_numpy()
            if obs.sum() == 0:
                continue
            tvd = 0.5 * np.abs(obs / obs.sum() - q).sum()
            exp = np.clip(q * obs.sum(), 0.5, None)
            exp = exp * obs.sum() / exp.sum()
            rows.append({"Feature": col, "Type": "Category", "Test": "Chi-square",
                         "Effect size": float(tvd),
                         "p-value": float(stats.chisquare(obs, exp).pvalue)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["Status"] = np.where((df["p-value"] < 0.05) & (df["Effect size"] >= 0.2),
                            "⚠️ Drift", "✅ OK")
    return df


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ❤️ MLOps Platform")
    st.caption("Heart disease risk model serving")
    st.markdown("### 🏆 Active Champion")
    st.markdown('<div class="champion"><b>Model:</b> Keras ANN</div>', unsafe_allow_html=True)

    champion = info["comparison"][0] if info else None
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{champion['roc_auc']:.3f}" if champion else "—")
    c2.metric("PR-AUC", f"{champion['pr_auc']:.3f}" if champion else "—")
    c3, c4 = st.columns(2)
    c3.metric("Recall", f"{champion['recall']:.3f}" if champion else "—")
    c4.metric("Size", f"{info['model_size_mb']} MB" if info else "—")
    st.caption(f"Recall measured at threshold {THRESHOLD:.2f}")

    with st.expander("Selection Rationale"):
        if info:
            ann, lr, gb = info["comparison"]
            st.write(
                f"The Keras ANN is the model this project is built around. "
                f"On the held-out test set it reaches ROC-AUC {ann['roc_auc']:.3f}, "
                f"compared with {lr['roc_auc']:.3f} for logistic regression and "
                f"{gb['roc_auc']:.3f} for gradient boosting. The decision threshold "
                f"is {THRESHOLD:.2f}, chosen to balance recall and precision on an "
                f"imbalanced dataset ({info['positive_rate']:.1%} positive cases)."
            )
        else:
            st.write("Run `python make_artifacts.py` to generate this section.")

    st.divider()
    st.markdown("### 📡 Live Monitoring")
    m1, m2 = st.columns(2)
    has_scores = log is not None and not log.empty and "score" in log.columns
    m1.metric("Logged inferences", 0 if log is None else len(log))
    m2.metric("Avg score", f"{log['score'].mean():.2f}" if has_scores else "—")
    st.divider()
    st.caption("⚕️ Academic demonstration only. Not a substitute for professional medical advice.")

if not loaded:
    st.error(f"Could not load the model files.\n\n`{load_error}`")
    st.stop()

tab_inf, tab_lineage, tab_drift = st.tabs(
    ["📋 Live Inference", "📊 Model Lineage & Metrics", "🛡️ Data Drift & Monitoring"]
)

# ════════════════════════════ TAB 1: LIVE INFERENCE ════════════════════════════
AGE = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59",
       "60-64", "65-69", "70-74", "75-79", "80 or older"]
HEALTH = ["Poor", "Fair", "Good", "Very good", "Excellent"]
RACE = ["White", "Hispanic", "Black", "Other", "Asian", "American Indian/Alaskan Native"]
DIABETIC = ["No", "Yes", "No, borderline diabetes", "Yes (during pregnancy)"]

with tab_inf:
    st.markdown(
        """
        <div class="hero">
            <div>
                <div class="hero-title">Heart disease risk check</div>
                <p class="hero-sub">Answer a few questions about your health and habits and get
                an estimate of your risk. It takes about a minute.</p>
            </div>
            <div class="hero-icon">❤️</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("patient_form"):
        with st.container(border=True):
            card_header("👤", "About you", "A few basic details.")
            a, b, c = st.columns(3)
            age_category = a.selectbox("Age category", AGE, index=6)
            gender = b.selectbox("Sex", ["Female", "Male"])
            origin = c.selectbox("Race / ethnicity", RACE)

        with st.container(border=True):
            card_header("🏃", "Lifestyle", "Daily habits and general health.")
            a, b, c = st.columns(3)
            bmi = a.number_input("BMI", 10.0, 70.0, 27.3, 0.1,
                                 help="Clipped to 15–60 before prediction")
            sleep_time = b.slider("Sleep (hours per day)", 1, 24, 7,
                                  help="Clipped to 3–12 before prediction")
            gen_health = c.selectbox("General health", HEALTH, index=2)
            a, b, c = st.columns(3)
            physical_health = a.slider("Poor physical health days (of 30)", 0, 30, 0)
            mental_health = b.slider("Poor mental health days (of 30)", 0, 30, 0)
            physical_activity = c.selectbox("Regular physical activity", ["Yes", "No"])
            a, b, c = st.columns(3)
            smoking = a.selectbox("Smoked 100+ cigarettes", ["No", "Yes"])
            alcohol = b.selectbox("Heavy alcohol drinking", ["No", "Yes"])
            diff_walking = c.selectbox("Difficulty walking or climbing stairs", ["No", "Yes"])

        with st.container(border=True):
            card_header("🩺", "Medical history", "Conditions you have been diagnosed with.")
            a, b, c = st.columns(3)
            diabetic = a.selectbox("Diabetes", DIABETIC)
            stroke = b.selectbox("Stroke", ["No", "Yes"])
            asthma = c.selectbox("Asthma", ["No", "Yes"])
            a, b, c = st.columns(3)
            kidney = a.selectbox("Kidney disease", ["No", "Yes"])
            skin_cancer = b.selectbox("Skin cancer", ["No", "Yes"])

        submitted = st.form_submit_button("🔍 Analyse heart disease risk",
                                          use_container_width=True, type="primary")

    if submitted:
        bmi_c = float(np.clip(bmi, 15.0, 60.0))
        sleep_c = int(np.clip(sleep_time, 3, 12))
        row = pd.DataFrame([{
            "BMI": bmi_c, "Smoking": smoking, "AlcoholDrinking": alcohol,
            "Stroke": stroke, "PhysicalHealth": int(physical_health),
            "MentalHealth": int(mental_health), "DiffWalking": diff_walking,
            "gender": gender, "AgeCategory": age_category, "origin": origin,
            "Diabetic": diabetic, "PhysicalActivity": physical_activity,
            "GenHealth": gen_health, "SleepTime": sleep_c, "Asthma": asthma,
            "KidneyDisease": kidney, "SkinCancer": skin_cancer,
        }])
        try:
            prob = float(model.predict(preprocessor.transform(row), verbose=0)[0][0])
            high = prob >= THRESHOLD
            try:
                log_prediction(row, prob)
            except Exception as log_err:
                st.warning(f"Logging failed: {log_err}")

            color = "#E63946" if high else "#2A9D8F"
            k1, k2 = st.columns(2)
            k1.markdown(
                f'<div class="kpi"><div class="kpi-label">Model risk score</div>'
                f'<div class="kpi-value" style="color:{color}">{prob:.1%}</div></div>',
                unsafe_allow_html=True)
            k2.markdown(
                f'<div class="kpi"><div class="kpi-label">Classification</div>'
                f'<div class="kpi-value" style="color:{color}">'
                f'{"HIGH RISK" if high else "LOW RISK"}</div></div>',
                unsafe_allow_html=True)
            st.markdown(
                f'<div class="gauge"><div class="gauge-marker" '
                f'style="left:{min(max(prob * 100, 0), 100):.1f}%"></div></div>'
                f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;'
                f'opacity:0.7"><span>0% lower risk</span><span>100% higher risk</span></div>',
                unsafe_allow_html=True)

            if high:
                st.markdown(
                    '<div class="banner banner-high"><b>🚨 Elevated risk profile</b><br>'
                    'The model places these answers in the higher-risk group. Consider '
                    'speaking with a healthcare professional.</div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="banner banner-low"><b>✅ Lower risk profile</b><br>'
                    'The model places these answers in the lower-risk group. Keep up healthy '
                    'sleep, activity and regular check-ups.</div>',
                    unsafe_allow_html=True)

            factors = []
            if smoking == "Yes": factors.append("Smoking history")
            if stroke == "Yes": factors.append("Prior stroke")
            if diabetic in ("Yes", "No, borderline diabetes"): factors.append(f"Diabetes ({diabetic})")
            if diff_walking == "Yes": factors.append("Difficulty walking")
            if gen_health in ("Poor", "Fair"): factors.append(f"General health: {gen_health}")
            if kidney == "Yes": factors.append("Kidney disease")
            if physical_activity == "No": factors.append("No regular physical activity")
            if bmi_c >= 30: factors.append(f"BMI {bmi_c:.1f}")
            if factors:
                pills = "".join(f'<span class="pill">{f}</span>' for f in factors)
                st.markdown(f"**Notable risk indicators**<br>{pills}", unsafe_allow_html=True)

            st.caption("The score comes from class-weighted training, so it is a model "
                       "score, not a true probability.")
            with st.expander("View input features"):
                st.dataframe(row, use_container_width=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ═════════════════════ TAB 2: MODEL LINEAGE & METRICS ══════════════════════════
with tab_lineage:
    if not info:
        st.info("No metrics file yet. Run `python make_artifacts.py` and commit "
                "`artifacts.json` to fill this tab.")
    else:
        st.subheader("Model comparison (held-out test set)")
        cmp = pd.DataFrame(info["comparison"]).rename(columns={
            "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall",
            "precision": "Precision", "f1": "F1"})
        st.dataframe(cmp, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(format="%.3f")
            for c in ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]})
        st.caption(f"Recall, precision and F1 are measured at threshold {THRESHOLD:.2f}.")

        left, right = st.columns(2)
        with left:
            st.subheader("ROC curve (ANN)")
            roc = pd.DataFrame({"False positive rate": info["roc"]["fpr"],
                                "ANN": info["roc"]["tpr"],
                                "Chance": info["roc"]["fpr"]})
            st.line_chart(roc, x="False positive rate", y=["ANN", "Chance"])
        with right:
            st.subheader("Confusion matrix")
            cm = info["confusion"]
            st.dataframe(pd.DataFrame(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                index=["Actual: No", "Actual: Yes"],
                columns=["Predicted: No", "Predicted: Yes"]),
                use_container_width=True)
            st.subheader("Threshold trade-off")
            st.dataframe(pd.DataFrame(info["thresholds"]), hide_index=True,
                         use_container_width=True, column_config={
                             c: st.column_config.NumberColumn(format="%.3f")
                             for c in ["Recall", "Precision", "F1"]})

        st.subheader("Lineage")
        lineage = pd.DataFrame([
            ("Dataset", "BRFSS 2020 heart disease survey"),
            ("Dataset version (DVC md5)", info.get("dataset_md5") or "not recorded"),
            ("Rows after removing duplicates", f"{info['dataset_rows']:,}"),
            ("Train / test rows", f"{info['train_rows']:,} / {info['test_rows']:,}"),
            ("Positive cases", f"{info['positive_rate']:.1%}"),
            ("Model", f"Keras ANN, layer sizes {info['layer_units']}"),
            ("Parameters", f"{info['model_params']:,}"),
            ("Model file trained", info["trained_at"]),
            ("Experiment tracking", "MLflow (experiment: heart-disease-ann)"),
            ("Delivery", "GitHub Actions → Docker image → Streamlit Cloud"),
        ], columns=["Item", "Value"])
        st.dataframe(lineage, hide_index=True, use_container_width=True)

# ═══════════════════ TAB 3: DATA DRIFT & MONITORING ════════════════════════════
with tab_drift:
    st.subheader("Live inputs compared with training data")
    log_latest = read_log()
    if log_latest is None or log_latest.empty or "score" not in log_latest.columns:
        st.info("No predictions logged yet. Make a prediction in the first tab.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Logged predictions", len(log_latest))
        delta = None
        if info:
            delta = f"{log_latest['score'].mean() - info['test_mean_score']:+.3f} vs test set"
        k2.metric("Average live score", f"{log_latest['score'].mean():.3f}", delta)
        k3.metric(f"Flagged high risk (≥ {THRESHOLD:.2f})",
                  f"{(log_latest['score'] >= THRESHOLD).mean():.0%}")

        st.markdown("**Distribution of live scores**")
        counts, edges = np.histogram(log_latest["score"].dropna(), bins=10, range=(0, 1))
        st.bar_chart(pd.DataFrame(
            {"Predictions": counts},
            index=[f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(10)]))

        if not info:
            st.info("Run `python make_artifacts.py` to enable the drift table.")
        elif len(log_latest) < 30:
            st.warning(f"Only {len(log_latest)} predictions logged. Drift tests need at least 30.")
        else:
            table = drift_table(log_latest, info["reference"])
            if table.empty:
                st.info("No comparable feature columns found in prediction log.")
            else:
                flagged = int((table["Status"] != "✅ OK").sum())
                st.markdown(f"**{flagged} of {len(table)} features flagged**")
                st.dataframe(table, hide_index=True, use_container_width=True, column_config={
                    "Effect size": st.column_config.NumberColumn(format="%.3f"),
                    "p-value": st.column_config.NumberColumn(format="%.4f")})
                st.caption(
                    "A feature is flagged only when the test is significant (p < 0.05) and the "
                    "effect size is at least 0.2. The effect size is the KS statistic for numeric "
                    "features and the total variation distance for categories. Testing with your "
                    "own varied inputs will naturally look different from the survey data."
                )
        st.download_button("Download prediction log", log_latest.to_csv(index=False),
                           "prediction_log.csv", "text/csv")