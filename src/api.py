"""FastAPI backend serving churn predictions, SHAP/LIME explanations, and LLM retention strategies."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.explain import ChurnExplainer, classify_risk
from src.llm_service import LLMRetentionService
from src.preprocess import clean_features

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/churn_ensemble_pipeline.pkl"))
BACKGROUND_PATH = Path(os.getenv("BACKGROUND_PATH", "models/shap_background.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", "models/model_metadata.json"))


class CustomerFeatures(BaseModel):
    """Input schema matching the Telco Customer Churn feature set."""

    gender: Literal["Male", "Female"] = Field(default="Female", description="Customer gender")
    SeniorCitizen: int = Field(default=0, ge=0, le=1, description="1 if senior citizen, else 0")
    Partner: Literal["Yes", "No"] = Field(default="No", description="Whether customer has a partner")
    Dependents: Literal["Yes", "No"] = Field(default="No", description="Whether customer has dependents")
    tenure: int = Field(default=3, ge=0, le=120, description="Months with the company")
    PhoneService: Literal["Yes", "No"] = Field(default="Yes")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(default="No")
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(default="Fiber optic")
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(default="No")
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(default="No")
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(default="No")
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(default="No")
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(default="Yes")
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(default="Yes")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(default="Month-to-month")
    PaperlessBilling: Literal["Yes", "No"] = Field(default="Yes")
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(default="Electronic check")
    MonthlyCharges: float = Field(default=89.5, ge=0.0, le=500.0)
    TotalCharges: float = Field(default=268.5, ge=0.0, le=50000.0)


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str
    model_probabilities: Dict[str, float]


class ShapDriver(BaseModel):
    feature: str
    value: Any
    shap_value: float
    direction: str


class LimeRule(BaseModel):
    rule: str
    weight: float


class LLMNarrative(BaseModel):
    narrative: str
    source: str
    model_used: Optional[str] = None
    note: Optional[str] = None


class ExplainResponse(PredictionResponse):
    shap_base_value: float
    grouped_shap: List[ShapDriver]
    top_risk_drivers: List[ShapDriver]
    top_protective_drivers: List[ShapDriver]
    top_encoded_shap: List[Dict[str, Any]]
    lime_explanations: Optional[List[LimeRule]] = None
    retention_strategy: Optional[LLMNarrative] = None


class AppState:
    explainer: Optional[ChurnExplainer] = None
    llm_service: Optional[LLMRetentionService] = None
    metadata: Dict[str, Any] = {}


state = AppState()


def load_app_state() -> None:
    """Load serialized model artifacts and services into memory."""
    if not MODEL_PATH.exists() or not BACKGROUND_PATH.exists():
        raise FileNotFoundError(
            f"Model artifacts missing. Expected '{MODEL_PATH}' and '{BACKGROUND_PATH}'. "
            "Run `python -m src.train` first."
        )
    state.explainer = ChurnExplainer.from_artifacts(MODEL_PATH, BACKGROUND_PATH)
    state.llm_service = LLMRetentionService()
    if METADATA_PATH.exists():
        state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        state.metadata = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if MODEL_PATH.exists() and BACKGROUND_PATH.exists():
        load_app_state()
    yield


app = FastAPI(
    title="Customer Churn Prediction & XAI API",
    description="Ensemble ML (XGBoost + LightGBM + Random Forest) with SHAP/LIME Explainability and LLM Retention Insights",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_explainer() -> ChurnExplainer:
    if state.explainer is None:
        if MODEL_PATH.exists() and BACKGROUND_PATH.exists():
            load_app_state()
        else:
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are not loaded. Run `python -m src.train` to train and export the pipeline.",
            )
    assert state.explainer is not None
    return state.explainer


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Check service and model artifact readiness."""
    return {
        "status": "ok",
        "model_loaded": state.explainer is not None,
        "llm_configured": state.llm_service.is_llm_configured() if state.llm_service else False,
    }


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    """Return stored evaluation metrics and global SHAP feature importance."""
    if not state.metadata and METADATA_PATH.exists():
        state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if not state.metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found. Train the model first.")
    return state.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures) -> PredictionResponse:
    """Compute churn probability, class prediction, risk tier, and base model breakdown."""
    explainer = _require_explainer()
    df = pd.DataFrame([customer.model_dump()])
    result = explainer.predict(df)
    return PredictionResponse(
        churn_probability=result["churn_probability"],
        churn_prediction=result["churn_prediction"],
        risk_level=result["risk_level"],
        model_probabilities=result["model_probabilities"],
    )


class BatchPredictRequest(BaseModel):
    records: List[Dict[str, Any]]


class BatchPredictionItem(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str


@app.post("/predict_batch", response_model=List[BatchPredictionItem])
def predict_batch(payload: BatchPredictRequest) -> List[BatchPredictionItem]:
    """Score a batch of raw customer records through the ensemble pipeline."""
    if not payload.records:
        return []
    explainer = _require_explainer()
    cleaned = clean_features(pd.DataFrame(payload.records))
    probs = explainer.pipeline.predict_proba(cleaned)[:, 1]
    return [
        BatchPredictionItem(
            churn_probability=round(float(p), 4),
            churn_prediction=int(p >= 0.5),
            risk_level=classify_risk(float(p)),
        )
        for p in probs
    ]


@app.post("/explain", response_model=ExplainResponse)
def explain_churn(
    customer: CustomerFeatures,
    include_lime: bool = Query(default=True, description="Include LIME local rule explanations"),
    include_llm: bool = Query(default=True, description="Include LLM retention strategy narrative"),
    top_k: int = Query(default=8, ge=3, le=19, description="Number of top drivers to return"),
) -> ExplainResponse:
    """Run prediction, SHAP/LIME XAI extraction, and LLM retention strategy generation."""
    explainer = _require_explainer()
    df = pd.DataFrame([customer.model_dump()])
    exp_result = explainer.explain_instance(df, include_lime=include_lime, top_k=top_k)

    retention_strategy = None
    if include_llm:
        llm = state.llm_service or LLMRetentionService()
        llm_out = llm.generate_strategy(exp_result)
        retention_strategy = LLMNarrative(
            narrative=llm_out["narrative"],
            source=llm_out["source"],
            model_used=llm_out.get("model_used"),
            note=llm_out.get("note"),
        )

    return ExplainResponse(
        churn_probability=exp_result["churn_probability"],
        churn_prediction=exp_result["churn_prediction"],
        risk_level=exp_result["risk_level"],
        model_probabilities=exp_result["model_probabilities"],
        shap_base_value=exp_result["shap_base_value"],
        grouped_shap=[ShapDriver(**d) for d in exp_result["grouped_shap"]],
        top_risk_drivers=[ShapDriver(**d) for d in exp_result["top_risk_drivers"]],
        top_protective_drivers=[ShapDriver(**d) for d in exp_result["top_protective_drivers"]],
        top_encoded_shap=exp_result["top_encoded_shap"],
        lime_explanations=[LimeRule(**r) for r in exp_result["lime_explanations"]]
        if exp_result["lime_explanations"] is not None
        else None,
        retention_strategy=retention_strategy,
    )
