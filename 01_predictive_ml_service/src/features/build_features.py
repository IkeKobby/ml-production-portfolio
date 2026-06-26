"""Feature engineering module."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_features(df: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Apply feature engineering transformations.

    Args:
        df: Input DataFrame with raw or preprocessed columns.
        config: Optional feature config from default.yaml.

    Returns:
        DataFrame with engineered features added.

    TODO:
        - Add tenure bins, charge ratios, interaction terms
        - Support pluggable feature registry
    """
    config = config or {}
    result = df.copy()

    if "tenure" in result.columns and "monthly_charges" in result.columns:
        result["charges_per_tenure"] = result["monthly_charges"] / (result["tenure"] + 1)

    if "total_charges" in result.columns and "tenure" in result.columns:
        result["avg_monthly_spend"] = result["total_charges"] / (result["tenure"] + 1)

    logger.info("Built features: %d -> %d columns", len(df.columns), len(result.columns))
    return result
