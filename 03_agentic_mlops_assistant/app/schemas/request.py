"""API request schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnalyzeModelReportRequest(BaseModel):
    report_path: str | None = None
    report_data: dict[str, Any] | None = None


class AnalyzeDriftReportRequest(BaseModel):
    report_path: str | None = None
    report_data: dict[str, Any] | None = None


class RecommendActionRequest(BaseModel):
    model_metrics: dict[str, Any] = Field(default_factory=dict)
    drift_report: dict[str, Any] = Field(default_factory=dict)


class GenerateReleaseNoteRequest(BaseModel):
    model_name: str
    version: str = "1.0.0"
    metrics: dict[str, Any] = Field(default_factory=dict)
    changes: list[str] = Field(default_factory=list)
