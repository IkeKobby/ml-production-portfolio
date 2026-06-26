"""Data drift detection module."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _missingness_summary(df: pd.DataFrame) -> dict[str, float]:
    return {col: float(df[col].isna().mean()) for col in df.columns}


def detect_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Compare reference and current datasets with lightweight drift heuristics.

    TODO: Integrate Evidently Report for production-grade drift detection.

    Args:
        reference: Baseline/reference dataset.
        current: Current production or batch data.
        threshold: Z-shift alert threshold multiplier for numeric features.

    Returns:
        Drift summary with row counts, missingness, and per-column stats.
    """
    common_cols = list(set(reference.columns) & set(current.columns))
    drift_results: dict[str, Any] = {}

    ref_missing = _missingness_summary(reference)
    cur_missing = _missingness_summary(current)

    for col in common_cols:
        missing_shift = abs(cur_missing.get(col, 0.0) - ref_missing.get(col, 0.0))
        if pd.api.types.is_numeric_dtype(reference[col]):
            ref_mean = float(reference[col].mean())
            cur_mean = float(current[col].mean())
            ref_std = float(reference[col].std()) or 1.0
            z_shift = abs(cur_mean - ref_mean) / ref_std
            drift_results[col] = {
                "type": "numeric",
                "reference_mean": ref_mean,
                "current_mean": cur_mean,
                "mean_shift": cur_mean - ref_mean,
                "z_shift": float(z_shift),
                "missingness_reference": ref_missing.get(col, 0.0),
                "missingness_current": cur_missing.get(col, 0.0),
                "missingness_shift": missing_shift,
                "drift_detected": z_shift > threshold * 10 or missing_shift > threshold,
            }
        else:
            ref_dist = reference[col].value_counts(normalize=True)
            cur_dist = current[col].value_counts(normalize=True)
            drift_results[col] = {
                "type": "categorical",
                "reference_top": ref_dist.head(3).to_dict(),
                "current_top": cur_dist.head(3).to_dict(),
                "missingness_reference": ref_missing.get(col, 0.0),
                "missingness_current": cur_missing.get(col, 0.0),
                "missingness_shift": missing_shift,
                "drift_detected": missing_shift > threshold,
                "distribution_shift_note": "placeholder — add PSI or chi-square test",
            }

    any_drift = any(v.get("drift_detected", False) for v in drift_results.values())
    logger.info("Drift check complete | drift_detected=%s", any_drift)
    return {
        "drift_detected": any_drift,
        "reference_row_count": len(reference),
        "current_row_count": len(current),
        "row_count_delta": len(current) - len(reference),
        "columns": drift_results,
    }
