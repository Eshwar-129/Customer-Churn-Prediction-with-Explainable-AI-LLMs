"""Ensemble model training pipeline (XGBoost + LightGBM + Random Forest + Voting)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.explain import (
    aggregate_shap_by_base_feature,
    build_estimator_explainer,
    compute_positive_shap_and_base,
)
from src.preprocess import load_data, prepare_dataset, split_and_preprocess

DEFAULT_DATA_PATH = Path("data/churn.csv")
DEFAULT_MODEL_PATH = Path("models/churn_ensemble_pipeline.pkl")
DEFAULT_BACKGROUND_PATH = Path("models/shap_background.joblib")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute binary classification metrics including ROC-AUC and PR-AUC."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_and_save(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    background_path: str | Path = DEFAULT_BACKGROUND_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run full training pipeline, evaluate models, compute global SHAP, and export artifacts."""
    df = load_data(data_path)
    X, y = prepare_dataset(df)

    data_bundle = split_and_preprocess(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        apply_smote=True,
    )

    preprocessor = data_bundle["preprocessor"]
    feature_names = data_bundle["feature_names"]
    X_train_proc = data_bundle["X_train_proc"]
    X_train_res = data_bundle["X_train_res"]
    y_train_res = data_bundle["y_train_res"]
    X_test_proc = data_bundle["X_test_proc"]
    y_test = data_bundle["y_test"]

    xgb_clf = XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    lgbm_clf = LGBMClassifier(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state,
        verbose=-1,
        n_jobs=-1,
    )
    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )

    weights = [2.0, 2.0, 1.0]
    voting_clf = VotingClassifier(
        estimators=[
            ("xgb", xgb_clf),
            ("lgbm", lgbm_clf),
            ("rf", rf_clf),
        ],
        voting="soft",
        weights=weights,
        n_jobs=-1,
    )

    print("Training ensemble (XGBoost + LightGBM + Random Forest) on SMOTE-balanced split...")
    voting_clf.fit(X_train_res, y_train_res)

    base_metrics: Dict[str, Any] = {}
    for name, est in voting_clf.named_estimators_.items():
        prob = est.predict_proba(X_test_proc)[:, 1]
        base_metrics[name] = compute_metrics(y_test, prob)

    ensemble_prob = voting_clf.predict_proba(X_test_proc)[:, 1]
    ensemble_metrics = compute_metrics(y_test, ensemble_prob)

    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", voting_clf),
        ]
    )

    # Background sample from non-SMOTE training data for unbiased SHAP & LIME expectations
    rng = np.random.default_rng(random_state)
    bg_size = min(80, X_train_proc.shape[0])
    bg_idx = rng.choice(X_train_proc.shape[0], size=bg_size, replace=False)
    background_sample = X_train_proc[bg_idx]

    # Compute global SHAP importance on a 60-row test sample
    sample_size = min(60, X_test_proc.shape[0])
    sample_idx = rng.choice(X_test_proc.shape[0], size=sample_size, replace=False)
    X_explain_sample = X_test_proc[sample_idx]

    weight_sum = sum(weights)
    weighted_shap = np.zeros_like(X_explain_sample, dtype=float)
    for w, (_, est) in zip(weights, voting_clf.named_estimators_.items()):
        explainer = build_estimator_explainer(est, background_sample)
        mat, _ = compute_positive_shap_and_base(explainer, X_explain_sample)
        weighted_shap += (w / weight_sum) * mat

    mean_abs_shap = np.mean(np.abs(weighted_shap), axis=0)
    global_encoded_importance = [
        {"feature": name, "importance": round(float(val), 5)}
        for name, val in sorted(
            zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True
        )[:20]
    ]

    grouped_map = aggregate_shap_by_base_feature(feature_names, mean_abs_shap)
    global_grouped_importance = [
        {"feature": k, "importance": round(v, 5)}
        for k, v in sorted(grouped_map.items(), key=lambda x: x[1], reverse=True)
    ]

    # Persist artifacts
    model_path = Path(model_path)
    background_path = Path(background_path)
    metadata_path = Path(metadata_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    background_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(full_pipeline, model_path)
    joblib.dump(
        {
            "background_matrix": background_sample,
            "feature_names": feature_names,
            "weights": weights,
            "class_names": ["No Churn", "Churn"],
        },
        background_path,
    )

    metadata = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows_before_smote": int(len(data_bundle["y_train"])),
            "train_rows_after_smote": int(len(data_bundle["y_train_res"])),
            "test_rows": int(len(y_test)),
            "churn_rate": round(float(y.mean()), 4),
            "train_dist_before_smote": data_bundle["train_dist_before"],
            "train_dist_after_smote": data_bundle["train_dist_after"],
        },
        "ensemble_weights": {"xgb": weights[0], "lgbm": weights[1], "rf": weights[2]},
        "ensemble_metrics": ensemble_metrics,
        "base_model_metrics": base_metrics,
        "global_shap_grouped": global_grouped_importance,
        "global_shap_encoded_top20": global_encoded_importance,
        "feature_names": feature_names,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved pipeline to {model_path}")
    print(f"Ensemble Test Metrics: {ensemble_metrics}")
    return metadata


if __name__ == "__main__":
    train_and_save()
