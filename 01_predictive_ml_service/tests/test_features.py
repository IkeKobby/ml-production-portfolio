"""Tests for feature engineering."""

import pandas as pd

from src.features.build_features import build_features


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
