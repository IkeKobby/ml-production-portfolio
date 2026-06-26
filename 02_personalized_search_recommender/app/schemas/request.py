"""API request schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["transformer architecture papers"])
    top_k: int = Field(default=10, ge=1, le=100)
    user_id: str | None = None


class RecommendRequest(BaseModel):
    user_id: str
    top_k: int = Field(default=10, ge=1, le=100)


class FeedbackRequest(BaseModel):
    user_id: str
    item_id: str
    event_type: str = Field(..., examples=["click", "save", "apply", "read"])
    metadata: dict[str, Any] = Field(default_factory=dict)
