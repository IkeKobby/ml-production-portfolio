"""Evaluation metrics module."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[Any],
    y_pred: np.ndarray | list[Any],
    y_proba: np.ndarray | list[float] | None = None,
) -> dict[str, float | list[list[int]]]:
    """Compute standard binary classification metrics.

    Returns:
        Dictionary with accuracy, precision, recall, f1, roc_auc, confusion_matrix.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    metrics: dict[str, float | list[list[int]]] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr).tolist(),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_proba))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return metrics


def compute_calibration_error(
    y_true: np.ndarray | list[Any],
    y_proba: np.ndarray | list[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute expected calibration error (ECE) placeholder.

    TODO: Implement full calibration curve and ECE calculation.
    """
    return {
        "ece": None,
        "n_bins": n_bins,
        "status": "placeholder",
    }


def compute_subgroup_metrics(
    y_true: np.ndarray | list[Any],
    y_pred: np.ndarray | list[Any],
    groups: np.ndarray | list[Any],
) -> dict[str, dict[str, float]]:
    """Compute metrics per subgroup (e.g. contract_type)."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(groups)
    results: dict[str, dict[str, float]] = {}
    for group_value in np.unique(groups_arr):
        mask = groups_arr == group_value
        if mask.sum() == 0:
            continue
        metrics = compute_classification_metrics(y_true_arr[mask], y_pred_arr[mask])
        results[str(group_value)] = {k: v for k, v in metrics.items() if isinstance(v, float)}
    return results
