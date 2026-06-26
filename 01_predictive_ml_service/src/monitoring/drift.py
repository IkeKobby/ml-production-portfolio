"""Data drift detection module."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def detect_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Compare feature distributions between reference and current data.

    TODO: Integrate Evidently Report for production-grade drift detection.

    Args:
        reference: Baseline/reference dataset.
        current: Current production or batch data.
        threshold: Drift alert threshold (placeholder heuristic).

    Returns:
        Drift summary with per-column statistics.
    """
    common_cols = list(set(reference.columns) & set(current.columns))
    drift_results: dict[str, Any] = {}

    for col in common_cols:
        if pd.api.types.is_numeric_dtype(reference[col]):
            ref_mean = reference[col].mean()
            cur_mean = current[col].mean()
            ref_std = reference[col].std() or 1.0
            z_shift = abs(cur_mean - ref_mean) / ref_std
            drift_results[col] = {
                "type": "numeric",
                "reference_mean": float(ref_mean),
                "current_mean": float(cur_mean),
                "z_shift": float(z_shift),
                "drift_detected": z_shift > threshold * 10,
            }
        else:
            ref_dist = reference[col].value_counts(normalize=True)
            cur_dist = current[col].value_counts(normalize=True)
            drift_results[col] = {
                "type": "categorical",
                "reference_top": ref_dist.head(3).to_dict(),
                "current_top": cur_dist.head(3).to_dict(),
                "drift_detected": False,  # TODO: PSI or chi-square test
            }

    any_drift = any(v.get("drift_detected", False) for v in drift_results.values())
    logger.info("Drift check complete | drift_detected=%s", any_drift)
    return {"drift_detected": any_drift, "columns": drift_results}
