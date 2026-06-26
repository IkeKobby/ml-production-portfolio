"""Model performance monitoring module."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.metrics import compute_classification_metrics
from src.utils.logging import get_logger

logger = get_logger(__name__)


def monitor_performance(
    y_true: np.ndarray | list[Any],
    y_pred: np.ndarray | list[Any],
    y_proba: np.ndarray | list[float] | None = None,
    baseline_metrics: dict[str, float] | None = None,
    degradation_threshold: float = 0.05,
) -> dict[str, Any]:
    """Track current performance vs baseline and flag degradation.

    Args:
        y_true: Ground truth labels (when available).
        y_pred: Model predictions.
        y_proba: Predicted probabilities.
        baseline_metrics: Reference metrics from validation set.
        degradation_threshold: Alert if metric drops by this amount.

    Returns:
        Performance summary with degradation flags.
    """
    current = compute_classification_metrics(y_true, y_pred, y_proba)
    float_metrics = {k: v for k, v in current.items() if isinstance(v, float)}

    alerts: list[str] = []
    if baseline_metrics:
        for metric, baseline_val in baseline_metrics.items():
            current_val = float_metrics.get(metric)
            if current_val is not None and baseline_val - current_val > degradation_threshold:
                alerts.append(f"{metric} degraded: {baseline_val:.4f} -> {current_val:.4f}")

    logger.info("Performance monitoring | alerts=%d", len(alerts))
    return {
        "current_metrics": float_metrics,
        "baseline_metrics": baseline_metrics,
        "alerts": alerts,
        "degradation_detected": len(alerts) > 0,
    }
