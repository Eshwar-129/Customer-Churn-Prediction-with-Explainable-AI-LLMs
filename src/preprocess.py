"""Data preprocessing, cleaning, feature schema, and SMOTE balancing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load raw telecom churn CSV data."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize feature columns for training or inference."""
    cleaned = df.copy()

    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = (
                cleaned[col]
                .astype(str)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
            )
        else:
            cleaned[col] = np.nan

    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            if col == "SeniorCitizen":
                cleaned[col] = cleaned[col].replace({"Yes": 1, "No": 0, True: 1, False: 0})
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        else:
            cleaned[col] = np.nan

    return cleaned[ALL_INPUT_FEATURES]


def prepare_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate cleaned features X and binary target y from raw dataframe."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")

    y_raw = df[TARGET_COLUMN]
    if y_raw.dtype == object or str(y_raw.dtype) == "string":
        y = y_raw.astype(str).str.strip().map({"Yes": 1, "No": 0})
    else:
        y = pd.to_numeric(y_raw, errors="coerce")

    if y.isna().any():
        raise ValueError("Target column contains unmapped or missing values.")

    X = clean_features(df)
    return X, y.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Build sklearn ColumnTransformer for numeric scaling and one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def split_and_preprocess(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_smote: bool = True,
) -> dict:
    """Split stratified train/test, fit preprocessor on train, and apply SMOTE on train only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    train_dist_before = {
        "no_churn": int((y_train == 0).sum()),
        "churn": int((y_train == 1).sum()),
    }

    if apply_smote:
        smote = SMOTE(random_state=random_state)
        X_train_res, y_train_res = smote.fit_resample(X_train_proc, y_train.to_numpy())
    else:
        X_train_res, y_train_res = X_train_proc, y_train.to_numpy()

    train_dist_after = {
        "no_churn": int((y_train_res == 0).sum()),
        "churn": int((y_train_res == 1).sum()),
    }

    return {
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train_proc": X_train_proc,
        "X_train_res": X_train_res,
        "y_train": y_train.to_numpy(),
        "y_train_res": y_train_res,
        "X_test_proc": X_test_proc,
        "y_test": y_test.to_numpy(),
        "train_dist_before": train_dist_before,
        "train_dist_after": train_dist_after,
    }
