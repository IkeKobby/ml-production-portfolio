"""Tests for training pipeline."""

from src.data.ingest import load_raw_data
from src.training.train import train_model
from src.utils.config import load_config


def test_train_model_runs() -> None:
    config = load_config("configs/default.yaml")
    df = load_raw_data("data/sample/sample_churn.csv")
    pipeline, metadata = train_model(df, config)
    assert pipeline is not None
    assert "test_score" in metadata
    assert metadata["n_train"] > 0
