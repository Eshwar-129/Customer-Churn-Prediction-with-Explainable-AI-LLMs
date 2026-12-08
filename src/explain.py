"""SHAP and LIME local/global explainability logic for the churn ensemble."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.preprocess import ALL_INPUT_FEATURES, clean_features


def build_estimator_explainer(estimator: Any, background: np.ndarray) -> Any:
    """Create a probability-space SHAP explainer, falling back to PermutationExplainer if needed."""
    try:
        return shap.TreeExplainer(
            estimator,
            data=background,
            model_output="probability",
            feature_perturbation="interventional",
        )
    except ValueError:
        # XGBoost >=3.1 serializes base_score as '[5E-1]' which older shap TreeExplainer rejects.
        return shap.PermutationExplainer(
            lambda x: estimator.predict_proba(x)[:, 1],
            background,
            seed=42,
        )


def compute_positive_shap_and_base(
    explainer: Any,
    X_sample: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Return (shap_matrix_class1, scalar_base_value) uniformly for TreeExplainer & PermutationExplainer."""
    if isinstance(explainer, shap.TreeExplainer):
        sv = explainer.shap_values(X_sample)
        if isinstance(sv, list):
            mat = np.asarray(sv[1], dtype=float)
        else:
            arr = np.asarray(sv, dtype=float)
            mat = arr[:, :, 1] if arr.ndim == 3 else arr

        ev = explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            ev_arr = np.asarray(ev, dtype=float).ravel()
            base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
        else:
            base = float(ev)
        return mat, base

    explanation = explainer(X_sample)
    mat = np.asarray(explanation.values, dtype=float)
    base_arr = np.asarray(explanation.base_values, dtype=float).ravel()
    base = float(base_arr[0]) if len(base_arr) > 0 else 0.0
    return mat, base


def aggregate_shap_by_base_feature(
    feature_names: List[str],
    shap_values: np.ndarray,
) -> Dict[str, float]:
    """Sum one-hot encoded SHAP contributions back to original input feature names."""
    grouped: Dict[str, float] = {feat: 0.0 for feat in ALL_INPUT_FEATURES}
    for fname, val in zip(feature_names, shap_values):
        for base in ALL_INPUT_FEATURES:
            if fname == base or fname.startswith(f"{base}_"):
                grouped[base] += float(val)
                break
    return grouped


def classify_risk(probability: float) -> str:
    """Map churn probability to a business risk tier."""
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.50:
        return "High"
    if probability >= 0.25:
        return "Medium"
    return "Low"


class ChurnExplainer:
    """Computes ensemble predictions, probability-space SHAP values, and LIME explanations."""

    def __init__(
        self,
        pipeline: Any,
        background_data: Dict[str, Any],
    ) -> None:
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]
        self.background_matrix: np.ndarray = np.asarray(
            background_data["background_matrix"], dtype=float
        )
        self.feature_names: List[str] = list(background_data["feature_names"])
        self.weights: List[float] = list(
            background_data.get("weights", [1.0] * len(self.classifier.named_estimators_))
        )
        self.class_names: List[str] = list(
            background_data.get("class_names", ["No Churn", "Churn"])
        )

        # Pre-initialize SHAP explainers for each base estimator in the VotingClassifier
        self.estimator_explainers: Dict[str, Any] = {
            name: build_estimator_explainer(est, self.background_matrix)
            for name, est in self.classifier.named_estimators_.items()
        }

        # Pre-initialize LIME tabular explainer on processed background matrix
        self.lime_explainer = LimeTabularExplainer(
            training_data=self.background_matrix,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )

    @classmethod
    def from_artifacts(
        cls,
        model_path: str | Path = "models/churn_ensemble_pipeline.pkl",
        background_path: str | Path = "models/shap_background.joblib",
    ) -> "ChurnExplainer":
        """Load pipeline and background artifacts from disk."""
        pipeline = joblib.load(model_path)
        background_data = joblib.load(background_path)
        return cls(pipeline=pipeline, background_data=background_data)

    def predict(self, customer_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute ensemble and per-model churn probabilities for a single customer row."""
        cleaned = clean_features(customer_df)
        X_proc = self.preprocessor.transform(cleaned)

        ensemble_prob = float(self.classifier.predict_proba(X_proc)[0, 1])
        model_probs: Dict[str, float] = {
            name: round(float(est.predict_proba(X_proc)[0, 1]), 4)
            for name, est in self.classifier.named_estimators_.items()
        }

        return {
            "churn_probability": round(ensemble_prob, 4),
            "churn_prediction": int(ensemble_prob >= 0.5),
            "risk_level": classify_risk(ensemble_prob),
            "model_probabilities": model_probs,
            "processed_row": X_proc,
            "cleaned_row": cleaned.iloc[0].to_dict(),
        }

    def explain_instance(
        self,
        customer_df: pd.DataFrame,
        include_lime: bool = True,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Return prediction, probability-space SHAP contributions, and optional LIME rules."""
        pred = self.predict(customer_df)
        X_proc: np.ndarray = pred.pop("processed_row")
        cleaned_row: Dict[str, Any] = pred["cleaned_row"]

        weight_sum = float(sum(self.weights))
        weighted_shap = np.zeros(X_proc.shape[1], dtype=float)
        weighted_base = 0.0

        for w, explainer in zip(self.weights, self.estimator_explainers.values()):
            norm_w = float(w) / weight_sum
            mat, base = compute_positive_shap_and_base(explainer, X_proc)
            weighted_shap += norm_w * mat[0]
            weighted_base += norm_w * base

        grouped_map = aggregate_shap_by_base_feature(self.feature_names, weighted_shap)
        grouped_list = [
            {
                "feature": feat,
                "value": cleaned_row.get(feat),
                "shap_value": round(contrib, 5),
                "direction": "increases_risk" if contrib >= 0 else "reduces_risk",
            }
            for feat, contrib in grouped_map.items()
        ]
        grouped_sorted = sorted(grouped_list, key=lambda item: abs(item["shap_value"]), reverse=True)

        top_risk_drivers = [item for item in grouped_sorted if item["shap_value"] > 0][:top_k]
        top_protective_drivers = [item for item in grouped_sorted if item["shap_value"] < 0][:top_k]

        encoded_sorted = sorted(
            [
                {"feature": fname, "shap_value": round(float(val), 5)}
                for fname, val in zip(self.feature_names, weighted_shap)
            ],
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )[:top_k]

        lime_explanations: Optional[List[Dict[str, Any]]] = None
        if include_lime:
            lime_exp = self.lime_explainer.explain_instance(
                data_row=X_proc[0],
                predict_fn=self.classifier.predict_proba,
                num_features=top_k,
                labels=(1,),
            )
            lime_explanations = [
                {"rule": rule, "weight": round(float(weight), 5)}
                for rule, weight in lime_exp.as_list(label=1)
            ]

        return {
            **pred,
            "shap_base_value": round(weighted_base, 5),
            "grouped_shap": grouped_sorted,
            "top_risk_drivers": top_risk_drivers,
            "top_protective_drivers": top_protective_drivers,
            "top_encoded_shap": encoded_sorted,
            "lime_explanations": lime_explanations,
        }
