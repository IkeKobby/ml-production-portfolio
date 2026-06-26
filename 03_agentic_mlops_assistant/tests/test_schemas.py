"""Tests for Pydantic request/response schema validation."""

from __future__ import annotations

from app.schemas.request import AnalyzeModelReportRequest, RecommendActionRequest


def test_analyze_model_report_accepts_report_data() -> None:
    req = AnalyzeModelReportRequest(report_data={"roc_auc": 0.82})
    assert req.report_data is not None


def test_recommend_action_defaults_to_empty_dicts() -> None:
    req = RecommendActionRequest()
    assert req.model_metrics == {}
    assert req.drift_report == {}
