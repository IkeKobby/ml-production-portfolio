"""Feature engineering module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureMetadata:
    """Metadata describing the feature matrix used for training or inference."""

    numeric_columns: list[str]
    categorical_columns: list[str]
    target_column: str | None
    id_column: str | None
    all_feature_columns: list[str]

    @property
    def feature_count(self) -> int:
        return len(self.all_feature_columns)


def _engineer_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived numeric features without using the target."""
    result = df.copy()
    if "tenure" in result.columns and "monthly_charges" in result.columns:
        result["charges_per_tenure"] = result["monthly_charges"] / (result["tenure"] + 1)
    if "total_charges" in result.columns and "tenure" in result.columns:
        result["avg_monthly_spend"] = result["total_charges"] / (result["tenure"] + 1)
    return result


def build_features(df: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Apply feature engineering transformations.

    Args:
        df: Input DataFrame with raw or preprocessed columns.
        config: Optional feature config from default.yaml.

    Returns:
        DataFrame with engineered features added.
    """
    config = config or {}
    result = _engineer_columns(df)
    logger.debug(
        "Built features: %d -> %d columns",
        len(df.columns),
        len(result.columns),
    )
    return result


def resolve_feature_columns(config: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Resolve numeric and categorical column lists from config."""
    feat_cfg = config.get("features", {})
    numeric = list(feat_cfg.get("numeric", []))
    categorical = list(feat_cfg.get("categorical", []))

    engineered = feat_cfg.get("engineered_numeric", ["charges_per_tenure", "avg_monthly_spend"])
    for col in engineered:
        if col not in numeric:
            numeric.append(col)

    return numeric, categorical


def prepare_feature_matrix(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series | None, FeatureMetadata]:
    """Build features, separate X/y, and return feature metadata.

    Args:
        df: Raw or processed dataset including target when supervised.
        config: Project configuration dictionary.

    Returns:
        Tuple of (feature DataFrame, target Series or None, FeatureMetadata).
    """
    data_cfg = config.get("data", {})
    target_col = data_cfg.get("target_column")
    id_col = data_cfg.get("id_column")

    engineered = build_features(df, config.get("features"))
    numeric_cols, categorical_cols = resolve_feature_columns(config)
    feature_cols = numeric_cols + categorical_cols

    missing = [c for c in feature_cols if c not in engineered.columns]
    if missing:
        raise ValueError(f"Feature columns not in DataFrame: {missing}")

    X = engineered[feature_cols].copy()
    y: pd.Series | None = None
    if target_col and target_col in engineered.columns:
        y = engineered[target_col].copy()

    metadata = FeatureMetadata(
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        target_column=target_col,
        id_column=id_col,
        all_feature_columns=feature_cols,
    )
    logger.info(
        "Prepared feature matrix: %d rows, %d features, target=%s",
        len(X),
        metadata.feature_count,
        target_col,
    )
    return X, y, metadata
