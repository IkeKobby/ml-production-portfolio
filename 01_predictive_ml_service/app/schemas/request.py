"""Pydantic schemas for prediction API requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Single-record prediction request."""

    features: dict[str, Any] = Field(
        ...,
        description="Feature name-value pairs for one record",
        examples=[
            {
                "tenure": 12,
                "monthly_charges": 79.5,
                "total_charges": 950.0,
                "contract_type": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
            }
        ],
    )


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of feature dictionaries",
    )
