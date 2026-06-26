"""Tests for PredictionService business logic."""

from __future__ import annotations

import pytest

from app.services.prediction_service import PredictionService
from src.inference.predict import ModelNotFoundError


def test_predict_returns_required_keys(
    with_trained_model,
    sample_features: dict[str, object],
) -> None:
    service = PredictionService(config_path="configs/default.yaml")
    result = service.predict(sample_features)
    assert "prediction" in result
    assert "probability" in result
    assert "label" in result
    assert "model_name" in result
    assert 0.0 <= result["probability"] <= 1.0
    assert result["mock"] is False


def test_get_model_info_returns_feature_schema(with_trained_model) -> None:
    service = PredictionService(config_path="configs/default.yaml")
    info = service.get_model_info()
    assert info["model_loaded"] is True
    assert isinstance(info["feature_schema"], list)
    assert len(info["feature_schema"]) > 0
    assert "metrics" in info


def test_batch_predict_rejects_oversized_batch(with_trained_model) -> None:
    service = PredictionService(config_path="configs/default.yaml")
    records = [
        {
            "tenure": 1,
            "monthly_charges": 50,
            "total_charges": 50,
            "contract_type": "Month-to-month",
            "internet_service": "DSL",
            "payment_method": "Electronic check",
        }
    ] * 1001
    with pytest.raises(ValueError, match="Batch size"):
        service.batch_predict(records)


def test_predict_without_model_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", "models/does_not_exist.joblib")
    service = PredictionService(config_path="configs/default.yaml")
    with pytest.raises(ModelNotFoundError):
        service.predict(
            {
                "tenure": 1,
                "monthly_charges": 50,
                "total_charges": 50,
                "contract_type": "Month-to-month",
                "internet_service": "DSL",
                "payment_method": "Electronic check",
            }
        )
