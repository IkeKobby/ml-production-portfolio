"""Model evaluation orchestration."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.preprocess import encode_target
from src.evaluation.metrics import compute_classification_metrics, compute_subgroup_metrics
from src.features.build_features import prepare_feature_matrix
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_model(
    pipeline: Pipeline,
    df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a trained pipeline on a labeled dataset.

    Args:
        pipeline: Fitted sklearn pipeline.
        df: Evaluation DataFrame with features and target.
        config: Project configuration.

    Returns:
        Evaluation results including overall and subgroup metrics.
    """
    eval_cfg = config.get("evaluation", {})
    X, y, feat_meta = prepare_feature_matrix(df, config)
    if y is None:
        raise ValueError("Target column required for evaluation")

    y = encode_target(y)
    threshold = float(config.get("inference", {}).get("probability_threshold", 0.5))
    y_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    overall = compute_classification_metrics(y.values, y_pred, y_proba)
    results: dict[str, Any] = {
        "overall": overall,
        "n_samples": len(df),
        "feature_count": feat_meta.feature_count,
        "threshold": threshold,
        "model_name": config.get("registry", {}).get("model_name", "churn_predictor"),
    }

    subgroup_cols = eval_cfg.get("subgroup_columns", [])
    for col in subgroup_cols:
        if col in df.columns:
            results[f"subgroup_{col}"] = compute_subgroup_metrics(
                y.values, y_pred, df[col].values
            )

    logger.info("Evaluation complete | ROC-AUC=%s", overall.get("roc_auc"))
    return results
