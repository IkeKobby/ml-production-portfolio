"""Data preprocessing module."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Build sklearn preprocessing pipeline for numeric and categorical features.

    TODO: Add custom transformers for domain-specific preprocessing.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def preprocess_dataframe(
    df: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    target_column: str | None = None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Split features and target from a raw DataFrame.

    Returns:
        Tuple of (features_df, target_series or None).
    """
    feature_cols = numeric_columns + categorical_columns
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not in DataFrame: {missing}")

    X = df[feature_cols].copy()
    y = df[target_column].copy() if target_column and target_column in df.columns else None
    logger.info("Preprocessed %d rows with %d features", len(X), len(feature_cols))
    return X, y


def encode_target(y: pd.Series) -> pd.Series:
    """Encode binary target labels to 0/1 if needed."""
    if y.dtype == object or str(y.dtype) == "bool":
        mapping = {val: idx for idx, val in enumerate(sorted(y.dropna().unique()))}
        return y.map(mapping)
    return y
