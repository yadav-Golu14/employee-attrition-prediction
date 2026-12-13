"""Streamlit HR Analytics App for Case Study No. 190: Employee Attrition Prediction."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Employee Attrition Prediction System",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = Path("attrition_model.joblib")
METRICS_PATH = Path("model_metrics.json")

JOB_ROLES = [
    "Software Engineer",
    "Sales Executive",
    "Data Analyst",
    "Customer Support",
    "HR Specialist",
    "Product Manager",
    "Operations Manager",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def classify_risk(prob: float):
    if prob >= 0.60:
        return "High Risk", "#D32F2F", "Immediate proactive engagement recommended (workload, compensation, or role-fit check-in)."
    if prob >= 0.35:
        return "Moderate Risk", "#F57C00", "Monitor engagement and schedule a supportive 1-on-1 career & satisfaction check-in."
    return "Low Risk", "#2E7D32", "Employee appears stable; continue standard recognition and growth support."


def init_session_defaults():
    defaults = {
        "age": 32,
        "job_role": "Software Engineer",
        "salary": 78000,
        "experience": 5,
        "overtime": "No",
        "satisfaction": 4,
        "work_life_balance": 3,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset_name: str):
    if preset_name == "low":
        st.session_state.update(
            {
                "age": 38,
                "job_role": "Product Manager",
                "salary": 115000,
                "experience": 10,
                "overtime": "No",
                "satisfaction": 5,
                "work_life_balance": 4,
            }
        )
    elif preset_name == "high":
        st.session_state.update(
            {
                "age": 26,
                "job_role": "Sales Executive",
                "salary": 44000,
                "experience": 2,
                "overtime": "Yes",
                "satisfaction": 1,
                "work_life_balance": 1,
            }
        )


init_session_defaults()
model = load_model()
metadata = load_metrics()

st.title("📊 Employee Attrition Prediction System")
st.caption("Case Study No. 190 | Supervised Learning – Classification (CO5) | HR Engagement Support Tool")

# Sidebar: Sample Employee Inputs
with st.sidebar:
    st.header("Employee Profile")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("Low-Risk Sample", use_container_width=True):
            apply_preset("low")
    with col_p2:
        if st.button("High-Risk Sample", use_container_width=True):
            apply_preset("high")

    age = st.slider("Age", min_value=22, max_value=60, key="age")
    job_role = st.selectbox("Job Role", options=JOB_ROLES, key="job_role")
    salary = st.number_input(
        "Annual Salary (USD)",
        min_value=25000,
        max_value=200000,
        step=1000,
        key="salary",
    )
    experience = st.slider("Years of Experience", min_value=0, max_value=38, key="experience")
    overtime = st.radio("Works Overtime?", options=["No", "Yes"], horizontal=True, key="overtime")
    satisfaction = st.slider(
        "Job Satisfaction (1 = Very Low, 5 = Very High)",
        min_value=1,
        max_value=5,
        key="satisfaction",
    )
    work_life_balance = st.slider(
        "Work-Life Balance (1 = Poor, 4 = Excellent)",
        min_value=1,
        max_value=4,
        key="work_life_balance",
    )

input_df = pd.DataFrame(
    [
        {
            "age": age,
            "job_role": job_role,
            "salary": salary,
            "experience": experience,
            "overtime": overtime,
            "satisfaction": satisfaction,
            "work_life_balance": work_life_balance,
        }
    ]
)

prob = float(model.predict_proba(input_df)[0, 1])
pred_label = "Likely to Leave (Attrition = Yes)" if prob >= 0.50 else "Likely to Stay (Attrition = No)"
risk_tier, risk_color, recommendation = classify_risk(prob)

# Main Prediction Overview
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("Attrition Risk Assessment")
    m1, m2, m3 = st.columns(3)
    m1.metric("Attrition Probability", f"{prob:.1%}")
    m2.metric("Risk Tier", risk_tier)
    m3.metric("Predicted Class", "Leave" if prob >= 0.5 else "Stay")

    st.progress(min(max(prob, 0.0), 1.0))
    st.markdown(
        f"""
        <div style="padding: 1rem; border-left: 5px solid {risk_color}; background-color: rgba(128,128,128,0.08); border-radius: 4px;">
            <strong>Classification:</strong> {pred_label}<br/>
            <strong>HR Guidance:</strong> {recommendation}
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_right:
    st.subheader("Observed Risk Signals")
    signals = []
    if overtime == "Yes":
        signals.append("Overtime is **Yes** (elevated burnout & turnover risk)")
    if satisfaction <= 2:
        signals.append(f"Low job satisfaction (**{satisfaction}/5**)")
    if work_life_balance <= 2:
        signals.append(f"Low work-life balance (**{work_life_balance}/4**)")
    if salary < 55000:
        signals.append(f"Below-median compensation (**${salary:,}**)")
    if experience <= 2:
        signals.append(f"Early-tenure employee (**{experience} yrs** experience)")

    if signals:
        for s in signals:
            st.warning(s)
    else:
        st.success("No major attrition risk flags detected in the current profile.")

st.divider()

tab_models, tab_features, tab_ethics = st.tabs(
    ["Model Comparison", "Key Attrition Factors", "Ethics & Governance"]
)

with tab_models:
    st.subheader("Classifier Performance Comparison (Holdout Test Set)")
    if metadata and "metrics" in metadata:
        metrics_df = pd.DataFrame(metadata["metrics"])
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        chart_df = metrics_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
        st.bar_chart(chart_df)

        st.info(
            f"**Why {metadata['selected_model']} was selected:** "
            "Random Forest achieved the highest F1-Score (0.5652) and highest Accuracy (80.0%) on the stratified test set, "
            "capturing non-linear interactions between overtime, satisfaction, compensation, and experience without overfitting."
        )

with tab_features:
    st.subheader("Top Features Associated with Employee Attrition")
    if metadata and "top_features" in metadata:
        feat_df = pd.DataFrame(metadata["top_features"]).sort_values("Importance", ascending=True)
        st.bar_chart(feat_df.set_index("Feature")["Importance"])
        st.caption("Feature importances extracted from the trained Random Forest pipeline.")

with tab_ethics:
    st.subheader("Ethical Considerations & Responsible Use")
    st.markdown(
        """
        - **Synthetic Dataset:** Trained on 1,000 synthetic employee records modeled after realistic HR patterns; no real employee PII is stored or used.
        - **Privacy & Bias Awareness:** Employee attributes such as age, salary, and job role can reflect historical or structural disparities. Regular fairness audits and strict access controls are essential before any real-world deployment.
        - **Decision-Support Only:** Predictions **must only be used to support proactive employee engagement initiatives** (e.g., workload balancing, mentorship, compensation review) and **must never be used as the sole basis for employment decisions** such as termination, promotion, or hiring.
        """
    )
