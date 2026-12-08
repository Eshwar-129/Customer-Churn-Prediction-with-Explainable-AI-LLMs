"""Streamlit frontend dashboard for Customer Churn Prediction, XAI (SHAP/LIME), and LLM Retention Insights."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.explain import ChurnExplainer
from src.llm_service import LLMRetentionService
from src.preprocess import clean_features

def _get_default_api_url() -> str:
    try:
        if "FASTAPI_URL" in st.secrets:
            return str(st.secrets["FASTAPI_URL"])
    except Exception:
        pass
    env_url = os.getenv("FASTAPI_URL")
    if env_url:
        return env_url
    if Path("/mount/src").exists():
        return "https://customer-churn-prediction-with.onrender.com"
    return "http://localhost:8000"


DEFAULT_API_URL = _get_default_api_url()
MODEL_PATH = Path("models/churn_ensemble_pipeline.pkl")
BACKGROUND_PATH = Path("models/shap_background.joblib")
METADATA_PATH = Path("models/model_metadata.json")
DATA_PATH = Path("data/churn.csv")

PRESETS: Dict[str, Dict[str, Any]] = {
    "Custom Input": {},
    "High-Risk Fiber Month-to-Month": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 94.5,
        "TotalCharges": 189.0,
    },
    "Loyal Two-Year Customer": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 64.25,
        "TotalCharges": 4112.0,
    },
    "Mid-Risk One-Year Subscriber": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 18,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 85.0,
        "TotalCharges": 1530.0,
    },
}

st.set_page_config(
    page_title="Customer Churn XAI & Retention Studio",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_local_services() -> tuple[ChurnExplainer, LLMRetentionService]:
    """Load local explainer and LLM service if FastAPI is bypassed."""
    return ChurnExplainer.from_artifacts(MODEL_PATH, BACKGROUND_PATH), LLMRetentionService()


def fetch_explain_via_api(
    api_url: str,
    payload: Dict[str, Any],
    include_lime: bool,
    include_llm: bool,
    top_k: int,
) -> Dict[str, Any]:
    """Call FastAPI /explain endpoint."""
    resp = requests.post(
        f"{api_url.rstrip('/')}/explain",
        params={"include_lime": include_lime, "include_llm": include_llm, "top_k": top_k},
        json=payload,
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_metrics(api_url: str, use_local: bool) -> Dict[str, Any]:
    """Fetch global model evaluation metrics from API or local metadata file."""
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/metrics", timeout=45)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    if use_local and METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def build_gauge_chart(probability: float, risk_level: str) -> go.Figure:
    """Create a Plotly churn probability gauge."""
    pct = round(probability * 100, 1)
    color = "#ef4444" if pct >= 50 else ("#f59e0b" if pct >= 25 else "#10b981")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 42}},
            title={"text": f"Churn Probability ({risk_level} Risk)", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 25], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [25, 50], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [50, 75], "color": "rgba(249, 115, 22, 0.20)"},
                    {"range": [75, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#1f2937", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def build_shap_bar_chart(grouped_shap: list[dict[str, Any]], top_k: int) -> go.Figure:
    """Plot top local SHAP feature contributions (risk-increasing vs risk-reducing)."""
    top_items = grouped_shap[:top_k][::-1]
    labels = [f"{item['feature']} = {item['value']}" for item in top_items]
    values = [item["shap_value"] for item in top_items]
    colors = ["#ef4444" if v > 0 else "#0ea5e9" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in values],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#64748b")
    fig.update_layout(
        title="Local SHAP Feature Attributions (Probability Impact)",
        xaxis_title="SHAP Value (+ increases churn risk, - reduces churn risk)",
        yaxis_title="",
        height=380,
        margin=dict(l=10, r=40, t=45, b=35),
    )
    return fig


def render_sidebar() -> tuple[Dict[str, Any], str, bool, bool, bool, int, bool]:
    """Render sidebar inputs and configuration controls."""
    st.sidebar.title("Customer Risk Profiler")

    preset_name = st.sidebar.selectbox("Quick Customer Preset", list(PRESETS.keys()), index=1)
    preset = PRESETS[preset_name]

    def val(key: str, default: Any) -> Any:
        return preset.get(key, default)

    with st.sidebar.expander("Account & Contract", expanded=True):
        tenure = st.slider("Tenure (Months)", 0, 72, int(val("tenure", 2)))
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
            index=["Month-to-month", "One year", "Two year"].index(val("Contract", "Month-to-month")),
        )
        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"],
            index=["Yes", "No"].index(val("PaperlessBilling", "Yes")),
        )
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            index=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ].index(val("PaymentMethod", "Electronic check")),
        )

    with st.sidebar.expander("Billing & Charges", expanded=True):
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=300.0, value=float(val("MonthlyCharges", 94.5)), step=1.0
        )
        default_total = float(val("TotalCharges", round(monthly_charges * max(tenure, 1), 2)))
        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, max_value=20000.0, value=default_total, step=10.0
        )

    with st.sidebar.expander("Services & Add-ons", expanded=False):
        phone_service = st.selectbox("Phone Service", ["Yes", "No"], index=["Yes", "No"].index(val("PhoneService", "Yes")))
        multiple_opts = ["No", "Yes", "No phone service"]
        multiple_lines = st.selectbox(
            "Multiple Lines", multiple_opts, index=multiple_opts.index(val("MultipleLines", "No"))
        )
        internet_opts = ["Fiber optic", "DSL", "No"]
        internet_service = st.selectbox(
            "Internet Service", internet_opts, index=internet_opts.index(val("InternetService", "Fiber optic"))
        )
        sec_opts = ["No", "Yes", "No internet service"]
        online_security = st.selectbox("Online Security", sec_opts, index=sec_opts.index(val("OnlineSecurity", "No")))
        online_backup = st.selectbox("Online Backup", sec_opts, index=sec_opts.index(val("OnlineBackup", "No")))
        device_protection = st.selectbox(
            "Device Protection", sec_opts, index=sec_opts.index(val("DeviceProtection", "No"))
        )
        tech_support = st.selectbox("Tech Support", sec_opts, index=sec_opts.index(val("TechSupport", "No")))
        streaming_tv = st.selectbox("Streaming TV", sec_opts, index=sec_opts.index(val("StreamingTV", "Yes")))
        streaming_movies = st.selectbox(
            "Streaming Movies", sec_opts, index=sec_opts.index(val("StreamingMovies", "Yes"))
        )

    with st.sidebar.expander("Demographics", expanded=False):
        gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(val("gender", "Female")))
        senior = st.selectbox("Senior Citizen", [0, 1], index=int(val("SeniorCitizen", 0)))
        partner = st.selectbox("Partner", ["No", "Yes"], index=["No", "Yes"].index(val("Partner", "No")))
        dependents = st.selectbox("Dependents", ["No", "Yes"], index=["No", "Yes"].index(val("Dependents", "No")))

    st.sidebar.divider()
    st.sidebar.subheader("Backend & XAI Settings")
    api_url = st.sidebar.text_input("FastAPI URL", value=DEFAULT_API_URL)
    use_local = st.sidebar.checkbox("Fallback to Local Pipeline if API Offline", value=True)
    include_lime = st.sidebar.checkbox("Include LIME Explanations", value=True)
    include_llm = st.sidebar.checkbox("Generate LLM Retention Strategy", value=True)
    top_k = st.sidebar.slider("Top Features to Display", 4, 15, 8)

    run_btn = st.sidebar.button("Predict & Explain Churn", type="primary", use_container_width=True)

    customer_payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    return customer_payload, api_url, use_local, include_lime, include_llm, top_k, run_btn


def main() -> None:
    st.title("Customer Churn Prediction with Explainable AI & LLMs")
    st.caption(
        "Ensemble ML (XGBoost + LightGBM + Random Forest) | SMOTE Imbalance Handling | SHAP & LIME Attribution | Generative Retention Strategy"
    )

    customer_payload, api_url, use_local, include_lime, include_llm, top_k, run_btn = render_sidebar()

    tab_profile, tab_global, tab_batch = st.tabs(
        ["Customer Risk & XAI", "Global Model Performance", "Batch Scoring"]
    )

    with tab_profile:
        if "last_explanation" not in st.session_state or run_btn:
            with st.spinner("Running ensemble inference, SHAP/LIME attribution, and retention strategy..."):
                try:
                    result = fetch_explain_via_api(
                        api_url, customer_payload, include_lime=include_lime, include_llm=include_llm, top_k=top_k
                    )
                    result["_backend_mode"] = f"FastAPI ({api_url})"
                    st.session_state["last_explanation"] = result
                except requests.RequestException as exc:
                    if use_local and MODEL_PATH.exists() and BACKGROUND_PATH.exists():
                        try:
                            explainer, llm_service = load_local_services()
                            exp_res = explainer.explain_instance(
                                pd.DataFrame([customer_payload]),
                                include_lime=include_lime,
                                top_k=top_k,
                            )
                            if include_llm:
                                exp_res["retention_strategy"] = llm_service.generate_strategy(exp_res)
                            exp_res["_backend_mode"] = "Local In-Process Pipeline (FastAPI offline)"
                            st.session_state["last_explanation"] = exp_res
                        except Exception as local_exc:
                            st.error(
                                f"FastAPI backend at `{api_url}` is unreachable ({exc}), "
                                f"and local fallback failed ({type(local_exc).__name__}: {local_exc}). "
                                "Ensure your FastAPI URL is reachable and running."
                            )
                    else:
                        st.error(
                            f"Could not connect to FastAPI backend at `{api_url}` ({exc}). "
                            "Start the API with `uvicorn src.api:app --reload` or enable local fallback."
                        )

        result = st.session_state.get("last_explanation")
        if result:
            st.info(f"Inference Source: **{result.get('_backend_mode', 'API')}**")

            col_gauge, col_models = st.columns([1.2, 1.0])
            with col_gauge:
                st.plotly_chart(
                    build_gauge_chart(result["churn_probability"], result["risk_level"]),
                    use_container_width=True,
                )

            with col_models:
                st.subheader("Ensemble & Base Model Breakdown")
                verdict = "CHURN RISK" if result["churn_prediction"] == 1 else "LIKELY TO RETAIN"
                st.metric("Ensemble Decision", verdict, delta=f"{result['risk_level']} Tier")
                m_cols = st.columns(3)
                model_probs = result.get("model_probabilities", {})
                for idx, (m_name, label) in enumerate(
                    [("xgb", "XGBoost"), ("lgbm", "LightGBM"), ("rf", "Random Forest")]
                ):
                    if m_name in model_probs:
                        m_cols[idx].metric(label, f"{model_probs[m_name] * 100:.1f}%")
                st.caption(f"SHAP Baseline Expected Probability: {result['shap_base_value'] * 100:.1f}%")

            st.divider()
            col_shap, col_lime = st.columns([1.3, 1.0])
            with col_shap:
                st.plotly_chart(
                    build_shap_bar_chart(result["grouped_shap"], top_k=top_k),
                    use_container_width=True,
                )

            with col_lime:
                st.subheader("LIME Local Decision Rules")
                lime_rules = result.get("lime_explanations")
                if lime_rules:
                    lime_df = pd.DataFrame(lime_rules)
                    lime_df["Impact"] = lime_df["weight"].apply(
                        lambda w: "Risk +" if w > 0 else "Protective -"
                    )
                    st.dataframe(lime_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("LIME explanations disabled in sidebar settings.")

                with st.expander("Top Raw One-Hot SHAP Attributions"):
                    st.dataframe(
                        pd.DataFrame(result.get("top_encoded_shap", [])),
                        use_container_width=True,
                        hide_index=True,
                    )

            st.divider()
            st.subheader("AI-Generated Retention Strategy")
            strategy = result.get("retention_strategy")
            if strategy:
                src_label = (
                    f"OpenRouter / LLM (`{strategy.get('model_used')}`)"
                    if strategy.get("source") == "llm"
                    else "Deterministic XAI Fallback (Set OPENROUTER_API_KEY in .env for live LLM)"
                )
                st.caption(f"Generator: {src_label}")
                if strategy.get("note"):
                    st.warning(strategy["note"])
                st.markdown(strategy["narrative"])
            else:
                st.caption("LLM Retention Strategy generation disabled in sidebar.")

    with tab_global:
        metrics = fetch_metrics(api_url, use_local)
        if not metrics:
            st.warning("No model metadata found. Run `python -m src.train` first.")
        else:
            ens = metrics["ensemble_metrics"]
            st.subheader("Held-Out Test Set Performance (Voting Ensemble)")
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("ROC-AUC", f"{ens['roc_auc']:.4f}")
            k2.metric("PR-AUC", f"{ens['pr_auc']:.4f}")
            k3.metric("F1 Score", f"{ens['f1']:.4f}")
            k4.metric("Precision", f"{ens['precision']:.4f}")
            k5.metric("Recall", f"{ens['recall']:.4f}")

            st.divider()
            c_left, c_right = st.columns(2)
            with c_left:
                rows = [{"Model": "Ensemble (Voting)", **ens}]
                for m_key, m_label in [("xgb", "XGBoost"), ("lgbm", "LightGBM"), ("rf", "Random Forest")]:
                    if m_key in metrics.get("base_model_metrics", {}):
                        rows.append({"Model": m_label, **metrics["base_model_metrics"][m_key]})
                comp_df = pd.DataFrame(rows).melt(
                    id_vars="Model",
                    value_vars=["roc_auc", "pr_auc", "f1", "precision", "recall"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_comp = px.bar(
                    comp_df,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    title="Ensemble vs. Individual Models",
                    range_y=[0, 1],
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            with c_right:
                global_shap = pd.DataFrame(metrics.get("global_shap_grouped", [])[:12])[::-1]
                fig_global = px.bar(
                    global_shap,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Global SHAP Feature Importance (Mean |SHAP|)",
                    labels={"importance": "Mean |SHAP Probability Impact|", "feature": ""},
                )
                st.plotly_chart(fig_global, use_container_width=True)

            ds = metrics.get("dataset", {})
            st.subheader("Dataset & SMOTE Balancing Summary")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Total Dataset Rows", ds.get("total_rows", 0))
            d2.metric("Baseline Churn Rate", f"{ds.get('churn_rate', 0) * 100:.1f}%")
            d3.metric("Train Rows (Before SMOTE)", ds.get("train_rows_before_smote", 0))
            d4.metric("Train Rows (After SMOTE)", ds.get("train_rows_after_smote", 0))

    with tab_batch:
        st.subheader("Batch Customer Churn Scoring")
        uploaded = st.file_uploader("Upload a CSV with Telco customer features", type=["csv"])
        use_sample = st.button("Load & Score 50 Sample Customers from data/churn.csv")

        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_sample and DATA_PATH.exists():
            batch_df = pd.read_csv(DATA_PATH).sample(n=50, random_state=42)

        if batch_df is not None:
            scored = batch_df.copy()
            probs = None
            risk_levels = None
            try:
                records = batch_df.where(pd.notnull(batch_df), None).to_dict(orient="records")
                resp = requests.post(
                    f"{api_url.rstrip('/')}/predict_batch",
                    json={"records": records},
                    timeout=90,
                )
                resp.raise_for_status()
                preds = resp.json()
                probs = [p["churn_probability"] for p in preds]
                risk_levels = [p["risk_level"] for p in preds]
            except requests.RequestException as api_exc:
                if use_local and MODEL_PATH.exists() and BACKGROUND_PATH.exists():
                    try:
                        explainer, _ = load_local_services()
                        cleaned_batch = clean_features(batch_df)
                        probs = explainer.pipeline.predict_proba(cleaned_batch)[:, 1].tolist()
                        risk_levels = [
                            "Critical" if p >= 0.75 else ("High" if p >= 0.5 else ("Medium" if p >= 0.25 else "Low"))
                            for p in probs
                        ]
                    except Exception as local_exc:
                        st.error(
                            f"Batch API request failed ({api_exc}) and local scoring failed "
                            f"({type(local_exc).__name__}: {local_exc})."
                        )
                else:
                    st.error(f"Batch API request failed: {api_exc}")

            if probs is not None and risk_levels is not None:
                scored["churn_probability"] = [round(p * 100, 2) for p in probs]
                scored["risk_level"] = risk_levels
                scored = scored.sort_values("churn_probability", ascending=False)
                st.dataframe(scored, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Scored Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="churn_batch_predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
