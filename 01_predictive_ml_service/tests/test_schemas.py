"""Tests for Pydantic request/response schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.request import BatchPredictionRequest, PredictionRequest
from app.schemas.response import PredictionResponse


def test_prediction_request_accepts_valid_features() -> None:
    req = PredictionRequest(features={"tenure": 12, "monthly_charges": 79.5})
    assert req.features["tenure"] == 12


def test_prediction_request_rejects_missing_features() -> None:
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate({})


def test_batch_prediction_request_rejects_empty_records() -> None:
    with pytest.raises(ValidationError):
        BatchPredictionRequest(records=[])


def test_prediction_response_validates_probability_bounds() -> None:
    with pytest.raises(ValidationError):
        PredictionResponse(
            prediction=1,
            probability=1.5,
            label="churn",
            model_name="test",
            model_version="0.2",
        )
