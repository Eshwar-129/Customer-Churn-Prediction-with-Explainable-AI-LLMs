"""End-to-end tests for preprocessing, XAI explanations, and FastAPI endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.preprocess import ALL_INPUT_FEATURES, clean_features

SAMPLE_CUSTOMER = {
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
}


def test_clean_features_handles_blank_total_charges() -> None:
    df = pd.DataFrame([{**SAMPLE_CUSTOMER, "customerID": "0001-TEST", "TotalCharges": " "}])
    cleaned = clean_features(df)
    assert list(cleaned.columns) == ALL_INPUT_FEATURES
    assert pd.isna(cleaned.loc[0, "TotalCharges"])


def test_api_health_and_metrics() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        m_body = metrics.json()
        assert "ensemble_metrics" in m_body
        assert m_body["ensemble_metrics"]["roc_auc"] > 0.75


def test_api_predict_and_explain() -> None:
    with TestClient(app) as client:
        pred_resp = client.post("/predict", json=SAMPLE_CUSTOMER)
        assert pred_resp.status_code == 200
        pred = pred_resp.json()
        assert 0.0 <= pred["churn_probability"] <= 1.0
        assert pred["churn_prediction"] in (0, 1)
        assert set(pred["model_probabilities"].keys()) == {"xgb", "lgbm", "rf"}

        exp_resp = client.post(
            "/explain",
            params={"include_lime": True, "include_llm": True, "top_k": 6},
            json=SAMPLE_CUSTOMER,
        )
        assert exp_resp.status_code == 200
        exp = exp_resp.json()
        assert len(exp["grouped_shap"]) == len(ALL_INPUT_FEATURES)
        assert len(exp["lime_explanations"]) == 6
        assert exp["retention_strategy"]["narrative"]

        batch_resp = client.post("/predict_batch", json={"records": [SAMPLE_CUSTOMER]})
        assert batch_resp.status_code == 200
        batch = batch_resp.json()
        assert len(batch) == 1
        assert 0.0 <= batch[0]["churn_probability"] <= 1.0
