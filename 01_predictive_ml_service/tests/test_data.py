"""Tests for data pipeline modules."""

import pandas as pd
import pytest

from src.data.ingest import load_raw_data
from src.data.validate import validate_dataset


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return load_raw_data("data/sample/sample_churn.csv")


def test_load_sample_data(sample_df: pd.DataFrame) -> None:
    assert len(sample_df) >= 5
    assert "churn" in sample_df.columns


def test_validate_dataset_passes(sample_df: pd.DataFrame) -> None:
    result = validate_dataset(
        sample_df,
        required_columns=["tenure", "monthly_charges", "churn"],
        target_column="churn",
    )
    assert result.is_valid
    assert result.stats["n_rows"] == len(sample_df)


def test_validate_empty_dataset_fails() -> None:
    result = validate_dataset(pd.DataFrame())
    assert not result.is_valid
