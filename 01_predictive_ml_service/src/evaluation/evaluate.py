"""Model evaluation orchestration."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import compute_classification_metrics, compute_subgroup_metrics
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_model(
    pipeline: Pipeline,
    df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a trained pipeline on held-out data.

    Args:
        pipeline: Fitted sklearn pipeline.
        df: Evaluation DataFrame with features and target.
        config: Project configuration.

    Returns:
        Evaluation results including overall and subgroup metrics.
    """
    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})
    eval_cfg = config.get("evaluation", {})

    feature_cols = feat_cfg.get("numeric", []) + feat_cfg.get("categorical", [])
    target_col = data_cfg.get("target_column")

    X = df[feature_cols]
    y = df[target_col].values if target_col in df.columns else None
    if y is None:
        raise ValueError("Target column required for evaluation")

    y_proba = pipeline.predict_proba(X)[:, 1]
    threshold = config.get("inference", {}).get("probability_threshold", 0.5)
    y_pred = (y_proba >= threshold).astype(int)

    results: dict[str, Any] = {
        "overall": compute_classification_metrics(y, y_pred, y_proba),
        "n_samples": len(df),
    }

    subgroup_cols = eval_cfg.get("subgroup_columns", [])
    for col in subgroup_cols:
        if col in df.columns:
            results[f"subgroup_{col}"] = compute_subgroup_metrics(y, y_pred, df[col].values)

    logger.info("Evaluation complete | ROC-AUC=%s", results["overall"].get("roc_auc"))
    return results
