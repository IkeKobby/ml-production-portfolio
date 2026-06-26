"""Tests for data pipeline modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.ingest import generate_sample_churn_dataset, load_dataset, save_processed_data
from src.data.preprocess import encode_target, preprocess_dataframe
from src.data.validate import validate_dataset
from src.features.build_features import prepare_feature_matrix, resolve_feature_columns
from src.utils.config import load_config


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return generate_sample_churn_dataset(n_rows=200, random_seed=1)


@pytest.fixture
def config() -> dict:
    return load_config("configs/default.yaml")


def test_generate_sample_dataset(sample_df: pd.DataFrame) -> None:
    assert len(sample_df) == 200
    assert "churn" in sample_df.columns
    assert sample_df["churn"].isin([0, 1]).all()


def test_load_dataset_generates_when_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    df = load_dataset(missing, generate_if_missing=True, n_rows=100, random_seed=1)
    assert len(df) == 100


def test_save_processed_data(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    path = save_processed_data(sample_df, tmp_path / "out.parquet")
    assert path.exists()


def test_validate_dataset_passes(sample_df: pd.DataFrame, config: dict) -> None:
    data_cfg = config["data"]
    numeric, categorical = resolve_feature_columns(config)
    result = validate_dataset(
        sample_df,
        required_columns=data_cfg["validation"]["required_columns"],
        target_column=data_cfg["target_column"],
        min_rows=50,
        feature_columns=numeric + categorical,
    )
    assert result.is_valid


def test_validate_empty_dataset_fails() -> None:
    result = validate_dataset(pd.DataFrame())
    assert not result.is_valid


def test_validate_detects_target_leakage(sample_df: pd.DataFrame, config: dict) -> None:
    numeric, categorical = resolve_feature_columns(config)
    leaked_features = numeric + categorical + ["churn"]
    result = validate_dataset(
        sample_df,
        target_column="churn",
        feature_columns=leaked_features,
    )
    assert not result.is_valid


def test_preprocess_dataframe(sample_df: pd.DataFrame, config: dict) -> None:
    from src.features.build_features import build_features

    engineered = build_features(sample_df)
    numeric, categorical = resolve_feature_columns(config)
    X, y = preprocess_dataframe(
        engineered,
        numeric,
        categorical,
        config["data"]["target_column"],
    )
    assert len(X) == len(sample_df)
    assert y is not None
    assert len(encode_target(y).unique()) == 2


def test_prepare_feature_matrix(sample_df: pd.DataFrame, config: dict) -> None:
    X, y, meta = prepare_feature_matrix(sample_df, config)
    assert meta.feature_count >= 7
    assert "charges_per_tenure" in X.columns
    assert y is not None
