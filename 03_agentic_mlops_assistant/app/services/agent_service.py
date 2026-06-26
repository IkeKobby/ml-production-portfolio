"""Agent service layer."""

from __future__ import annotations

from typing import Any

from src.agents.mlops_agent import MLOpsAgent
from src.utils.config import load_config


class AgentService:
    """Wraps MLOpsAgent for API use."""

    def __init__(self, config_path: str = "configs/default.yaml") -> None:
        self.config = load_config(config_path)
        # TODO: initialize LLM client when agent.mode is llm_tool_calling
        self.agent = MLOpsAgent(config_path=config_path)

    def analyze_model_report(
        self, report_path: str | None = None, report_data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        source: str | dict[str, Any] = report_path or report_data or {}
        return self.agent.analyze_model_report(source)

    def analyze_drift_report(
        self, report_path: str | None = None, report_data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        source: str | dict[str, Any] = report_path or report_data or {}
        return self.agent.analyze_drift_report(source)

    def recommend_action(
        self, model_metrics: dict[str, Any], drift_report: dict[str, Any]
    ) -> dict[str, Any]:
        return self.agent.recommend_action(model_metrics, drift_report)

    def generate_release_note(
        self, model_name: str, version: str, metrics: dict[str, Any], changes: list[str]
    ) -> dict[str, Any]:
        return self.agent.generate_release_note(model_name, version, metrics, changes)
