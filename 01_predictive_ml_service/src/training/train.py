"""Model training module."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.preprocess import build_preprocessor, encode_target
from src.evaluation.metrics import compute_classification_metrics
from src.features.build_features import prepare_feature_matrix
from src.utils.logging import get_logger

logger = get_logger(__name__)

BASELINE_CANDIDATES = ("logistic_regression", "random_forest")


def get_model(model_name: str, hyperparameters: dict[str, Any] | None = None) -> Any:
    """Return a sklearn-compatible classifier by name."""
    hyperparameters = hyperparameters or {}
    if model_name == "logistic_regression":
        params = {"max_iter": 1000, "random_state": 42, **hyperparameters}
        return LogisticRegression(**params)
    if model_name == "random_forest":
        params = {"n_estimators": 100, "max_depth": 8, "random_state": 42, **hyperparameters}
        return RandomForestClassifier(**params)
    raise ValueError(f"Unknown model: {model_name}. Available: {list(BASELINE_CANDIDATES)}")


def _evaluate_split(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Compute classification metrics on a feature matrix."""
    y_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    metrics = compute_classification_metrics(y.values, y_pred, y_proba)
    return {k: v for k, v in metrics.items() if k != "confusion_matrix" or isinstance(v, list)}


def train_single_model(
    df: pd.DataFrame,
    config: dict[str, Any],
    model_name: str,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train one sklearn pipeline for a given model candidate.

    Args:
        df: Training DataFrame including features and target.
        config: Project configuration dictionary.
        model_name: Classifier name (logistic_regression or random_forest).

    Returns:
        Tuple of (fitted pipeline, training metadata with validation metrics).
    """
    train_cfg = config.get("training", {})
    X, y, feat_meta = prepare_feature_matrix(df, config)
    if y is None:
        raise ValueError("Target column required for training")

    y = encode_target(y)
    test_size = train_cfg.get("test_size", 0.2)
    random_seed = config.get("project", {}).get("random_seed", 42)
    threshold = float(config.get("inference", {}).get("probability_threshold", 0.5))

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_seed,
            stratify=y,
        )
    except ValueError:
        # Fallback when stratify fails on tiny datasets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed
        )

    hyperparams = train_cfg.get("hyperparameters", {}).get(model_name, {})
    preprocessor = build_preprocessor(feat_meta.numeric_columns, feat_meta.categorical_columns)
    classifier = get_model(model_name, hyperparams)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    pipeline.fit(X_train, y_train)

    train_metrics = _evaluate_split(pipeline, X_train, y_train, threshold)
    test_metrics = _evaluate_split(pipeline, X_test, y_test, threshold)

    metadata: dict[str, Any] = {
        "model_name": model_name,
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "target_column": feat_meta.target_column,
        "feature_columns": feat_meta.all_feature_columns,
        "numeric_columns": feat_meta.numeric_columns,
        "categorical_columns": feat_meta.categorical_columns,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "threshold": threshold,
        "metrics": {
            "train": train_metrics,
            "validation": test_metrics,
        },
        "roc_auc": test_metrics.get("roc_auc", float("nan")),
    }
    logger.info(
        "Trained %s | validation ROC-AUC=%.4f F1=%.4f",
        model_name,
        float(test_metrics.get("roc_auc", float("nan"))),
        float(test_metrics.get("f1", 0.0)),
    )
    return pipeline, metadata


def train_and_select_best(
    df: pd.DataFrame,
    config: dict[str, Any],
    candidates: tuple[str, ...] | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train multiple baseline models and select the best by validation ROC-AUC.

    Args:
        df: Training DataFrame.
        config: Project configuration.
        candidates: Model names to compare. Defaults to logistic_regression and random_forest.

    Returns:
        Tuple of (best pipeline, metadata including comparison table).
    """
    candidates = candidates or BASELINE_CANDIDATES
    train_cfg = config.get("training", {})
    configured = train_cfg.get("model_candidates", list(candidates))
    selected = [m for m in candidates if m in configured] or list(candidates)

    comparison: list[dict[str, Any]] = []
    best_pipeline: Pipeline | None = None
    best_metadata: dict[str, Any] | None = None
    best_auc = -1.0

    for model_name in selected:
        pipeline, metadata = train_single_model(df, config, model_name)
        auc = float(metadata.get("roc_auc", float("nan")))
        comparison.append(
            {
                "model_name": model_name,
                "roc_auc": auc,
                "f1": metadata["metrics"]["validation"].get("f1"),
                "accuracy": metadata["metrics"]["validation"].get("accuracy"),
            }
        )
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_pipeline = pipeline
            best_metadata = metadata

    if best_pipeline is None or best_metadata is None:
        raise RuntimeError("No model was successfully trained")

    best_metadata["comparison"] = comparison
    best_metadata["selection_metric"] = "roc_auc"
    logger.info(
        "Selected champion model: %s (ROC-AUC=%.4f)",
        best_metadata["model_name"],
        best_auc,
    )
    return best_pipeline, best_metadata


def train_model(df: pd.DataFrame, config: dict[str, Any]) -> tuple[Pipeline, dict[str, Any]]:
    """Train and select the best baseline model (backward-compatible entry point)."""
    return train_and_select_best(df, config)


def save_model(pipeline: Pipeline, path: str) -> None:
    """Persist a trained pipeline to disk with joblib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out)
    logger.info("Saved model to %s", out)
