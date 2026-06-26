"""API response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ItemResult(BaseModel):
    item_id: str
    title: str | None = None
    item_type: str | None = None
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[ItemResult]
    count: int


class RecommendResponse(BaseModel):
    user_id: str
    recommendations: list[ItemResult]
    count: int


class FeedbackResponse(BaseModel):
    status: str = "recorded"
    user_id: str
    item_id: str
    event_type: str


class UserProfileResponse(BaseModel):
    user_id: str
    interests: list[str] = Field(default_factory=list)
    preferred_item_types: list[str] = Field(default_factory=list)
    feedback_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ItemDetailResponse(BaseModel):
    item_id: str
    title: str
    item_type: str
    description: str
    tags: list[str] = Field(default_factory=list)
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
