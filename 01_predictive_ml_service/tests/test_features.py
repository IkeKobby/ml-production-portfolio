"""Tests for feature engineering."""

from __future__ import annotations

import pandas as pd

from src.features.build_features import build_features, prepare_feature_matrix
from src.utils.config import load_config


def test_build_features_adds_derived_columns() -> None:
    df = pd.DataFrame(
        {
            "tenure": [12, 24],
            "monthly_charges": [80.0, 55.0],
            "total_charges": [960.0, 1320.0],
        }
    )
    result = build_features(df)
    assert "charges_per_tenure" in result.columns
    assert "avg_monthly_spend" in result.columns


def test_prepare_feature_matrix_excludes_target_from_features() -> None:
    config = load_config("configs/default.yaml")
    df = pd.DataFrame(
        {
            "customer_id": ["C1"],
            "tenure": [12],
            "monthly_charges": [80.0],
            "total_charges": [960.0],
            "contract_type": ["Month-to-month"],
            "internet_service": ["Fiber optic"],
            "payment_method": ["Electronic check"],
            "churn": [1],
        }
    )
    X, y, meta = prepare_feature_matrix(df, config)
    assert "churn" not in X.columns
    assert meta.target_column == "churn"
    assert y is not None
