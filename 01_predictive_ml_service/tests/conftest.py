"""Shared pytest fixtures for predictive ML service."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.ingest import generate_sample_churn_dataset
from src.training.registry import save_model_metadata
from src.training.train import save_model, train_and_select_best
from src.utils.config import load_config


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a champion model in a temp directory (never depends on committed artifacts)."""
    model_dir = tmp_path_factory.mktemp("champion")
    model_path = model_dir / "model.joblib"

    config = load_config("configs/default.yaml")
    df = generate_sample_churn_dataset(n_rows=500, random_seed=42)
    pipeline, metadata = train_and_select_best(df, config)
    save_model(pipeline, str(model_path))
    save_model_metadata(metadata, model_dir)
    return model_path


@pytest.fixture
def with_trained_model(
    monkeypatch: pytest.MonkeyPatch,
    trained_model_path: Path,
) -> Path:
    """Point MODEL_PATH at the session temp artifact for service/API tests."""
    monkeypatch.setenv("MODEL_PATH", str(trained_model_path))
    return trained_model_path


@pytest.fixture
def sample_features() -> dict[str, object]:
    return {
        "tenure": 12,
        "monthly_charges": 79.5,
        "total_charges": 950.0,
        "contract_type": "Month-to-month",
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
    }
