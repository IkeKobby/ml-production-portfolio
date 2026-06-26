"""Model training module."""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.preprocess import build_preprocessor, encode_target, preprocess_dataframe
from src.features.build_features import build_features
from src.utils.logging import get_logger

logger = get_logger(__name__)


def get_model(model_name: str, hyperparameters: dict[str, Any] | None = None) -> Any:
    """Return a sklearn-compatible classifier by name."""
    hyperparameters = hyperparameters or {}
    defaults: dict[str, dict[str, Any]] = {
        "logistic_regression": {"max_iter": 1000},
        "random_forest": {"random_state": 42},
    }
    if model_name not in defaults:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(defaults.keys())}")
    params = {**defaults[model_name], **hyperparameters}
    if model_name == "logistic_regression":
        return LogisticRegression(**params)
    return RandomForestClassifier(**params)


def train_model(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[Pipeline, dict[str, Any]]:
    """Train a full sklearn pipeline: preprocess -> classifier.

    Args:
        df: Training DataFrame including features and target.
        config: Project configuration dictionary.

    Returns:
        Tuple of (fitted pipeline, training metadata).
    """
    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})
    train_cfg = config.get("training", {})

    df = build_features(df, feat_cfg)
    numeric_cols = feat_cfg.get("numeric", [])
    categorical_cols = feat_cfg.get("categorical", [])
    target_col = data_cfg.get("target_column")

    X, y = preprocess_dataframe(df, numeric_cols, categorical_cols, target_col)
    if y is None:
        raise ValueError("Target column required for training")
    y = encode_target(y)

    test_size = train_cfg.get("test_size", 0.2)
    random_seed = config.get("project", {}).get("random_seed", 42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )

    model_name = train_cfg.get("default_model", "logistic_regression")
    hyperparams = train_cfg.get("hyperparameters", {}).get(model_name, {})
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    classifier = get_model(model_name, hyperparams)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    pipeline.fit(X_train, y_train)
    train_score = pipeline.score(X_train, y_train)
    test_score = pipeline.score(X_test, y_test)

    metadata = {
        "model_name": model_name,
        "train_score": train_score,
        "test_score": test_score,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_columns": numeric_cols + categorical_cols,
    }
    logger.info("Trained %s | train_acc=%.4f test_acc=%.4f", model_name, train_score, test_score)
    return pipeline, metadata


def save_model(pipeline: Pipeline, path: str) -> None:
    """Persist trained pipeline to disk."""
    joblib.dump(pipeline, path)
    logger.info("Saved model to %s", path)
