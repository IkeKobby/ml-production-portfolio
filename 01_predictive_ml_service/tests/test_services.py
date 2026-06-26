"""Tests for PredictionService business logic."""

from __future__ import annotations

import pytest

from app.services.prediction_service import PredictionService


@pytest.fixture
def service() -> PredictionService:
    return PredictionService(config_path="configs/default.yaml")


def test_predict_returns_required_keys(service: PredictionService) -> None:
    result = service.predict(
        {
            "tenure": 12,
            "monthly_charges": 79.5,
            "total_charges": 950.0,
            "contract_type": "Month-to-month",
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
        }
    )
    assert "prediction" in result
    assert "probability" in result
    assert "label" in result
    assert 0.0 <= result["probability"] <= 1.0


def test_get_model_info_returns_feature_schema(service: PredictionService) -> None:
    info = service.get_model_info()
    assert info["model_name"] == "churn_predictor"
    assert isinstance(info["feature_schema"], list)
    assert len(info["feature_schema"]) > 0


def test_batch_predict_rejects_oversized_batch(service: PredictionService) -> None:
    records = [{"tenure": 1}] * 1001
    with pytest.raises(ValueError, match="Batch size"):
        service.batch_predict(records)
