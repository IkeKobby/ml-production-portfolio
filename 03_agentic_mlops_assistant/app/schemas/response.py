"""API response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnalysisResponse(BaseModel):
    analysis_id: str | None = None
    summary: str
    recommendation: str
    rationale: str | None = None
    requires_human_approval: bool = True
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RecommendActionResponse(BaseModel):
    action: str
    rationale: str
    requires_human_approval: bool
    confidence: float
    production_risk_summary: str
    model_decision: str | None = None
    drift_decision: str | None = None


class ReleaseNoteResponse(BaseModel):
    model_name: str
    version: str
    release_note: str
