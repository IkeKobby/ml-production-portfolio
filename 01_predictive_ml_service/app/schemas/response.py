"""Pydantic schemas for prediction API responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Single prediction response."""

    prediction: int = Field(..., description="Predicted class (0=no churn, 1=churn)")
    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Predicted probability of positive class"
    )
    label: str = Field(..., description="Human-readable prediction label")
    model_name: str = Field(default="churn_predictor")
    model_version: str = Field(default="unknown")
    explanation: str = Field(default="placeholder")
    mock: bool = Field(default=False, description="True if using placeholder model")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    predictions: list[PredictionResponse]
    count: int


class ModelInfoResponse(BaseModel):
    """Model metadata response."""

    model_name: str
    model_path: str
    model_loaded: bool
    feature_schema: list[str]
    threshold: float
    version: str = "0.2-predictive-baseline"
    training_timestamp: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
