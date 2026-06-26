"""Tests for AgentService business logic."""

from __future__ import annotations

from app.services.agent_service import AgentService


def test_recommend_action_promote_when_metrics_good() -> None:
    service = AgentService(config_path="configs/default.yaml")
    result = service.recommend_action(
        model_metrics={"roc_auc": 0.82},
        drift_report={"drift_detected": False},
    )
    assert result["action"] == "promote"
    assert result["requires_human_approval"] is True


def test_recommend_action_investigate_when_drift_detected() -> None:
    service = AgentService(config_path="configs/default.yaml")
    result = service.recommend_action(
        model_metrics={"roc_auc": 0.82},
        drift_report={"drift_detected": True},
    )
    assert result["action"] == "investigate"


def test_analyze_model_report_with_inline_data() -> None:
    service = AgentService(config_path="configs/default.yaml")
    result = service.analyze_model_report(
        report_data={"roc_auc": 0.80, "f1": 0.70},
    )
    assert "recommendation" in result
    assert "summary" in result
