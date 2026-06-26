"""MLOps agent orchestration."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agents.policies import (
    MLOpsAction,
    PolicyDecision,
    evaluate_drift_policy,
    evaluate_model_policy,
)
from src.agents.prompts import (
    DRIFT_ANALYSIS_PROMPT,
    MODEL_REPORT_ANALYSIS_PROMPT,
    RELEASE_NOTE_PROMPT,
)
from src.agents.tools import ToolRegistry
from src.artifacts.parsers import parse_drift_report, parse_evaluation_report
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


class MLOpsAgent:
    """Orchestrates artifact inspection and MLOps recommendations."""

    def __init__(self, config_path: str = "configs/default.yaml") -> None:
        self.config = load_config(config_path)
        self.tools = ToolRegistry()
        self.decision_log_dir = Path(
            self.config.get("logging", {}).get(
                "decision_log_dir", "reports/monitoring_reports/decisions"
            )
        )
        self.decision_log_dir.mkdir(parents=True, exist_ok=True)

    def analyze_model_report(self, report_path: str | dict[str, Any]) -> dict[str, Any]:
        """Analyze model evaluation report and return summary + recommendation."""
        if isinstance(report_path, str):
            parsed = parse_evaluation_report(report_path)
        else:
            parsed = {
                "overall_metrics": report_path.get("overall", report_path),
                "raw": report_path,
            }

        metrics = parsed.get("overall_metrics", {})
        decision = evaluate_model_policy(metrics, self.config)
        summary = self._rule_based_summary(metrics, decision)
        # TODO: replace rule-based summary with LLM tool-calling when agent.mode is llm

        result = {
            "analysis_id": str(uuid.uuid4()),
            "summary": summary,
            "metrics": metrics,
            "recommendation": decision.action.value,
            "rationale": decision.rationale,
            "requires_human_approval": decision.requires_human_approval,
            "confidence": decision.confidence,
            "prompt_template": MODEL_REPORT_ANALYSIS_PROMPT.format(
                metrics=json.dumps(metrics, default=str)
            ),
        }
        self._log_decision("analyze_model_report", result)
        return result

    def analyze_drift_report(self, report_path: str | dict[str, Any]) -> dict[str, Any]:
        """Analyze drift report and return summary."""
        if isinstance(report_path, str):
            drift = parse_drift_report(report_path)
        else:
            drift = report_path.get("drift", report_path)

        decision = evaluate_drift_policy(drift, self.config)
        result = {
            "analysis_id": str(uuid.uuid4()),
            "drift_detected": drift.get("drift_detected", False),
            "summary": decision.rationale,
            "recommendation": decision.action.value,
            "requires_human_approval": decision.requires_human_approval,
            "prompt_template": DRIFT_ANALYSIS_PROMPT.format(
                drift_report=json.dumps(drift, default=str)
            ),
        }
        self._log_decision("analyze_drift_report", result)
        return result

    def recommend_action(
        self,
        model_metrics: dict[str, Any] | None = None,
        drift_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Combine model and drift signals into a single recommendation."""
        model_metrics = model_metrics or {}
        drift_report = drift_report or {}

        model_decision = evaluate_model_policy(model_metrics, self.config)
        drift_decision = evaluate_drift_policy(drift_report, self.config)

        # Drift takes precedence over promotion
        if drift_decision.action in {MLOpsAction.INVESTIGATE, MLOpsAction.ROLLBACK}:
            final = drift_decision
        else:
            final = model_decision

        result = {
            "action": final.action.value,
            "rationale": final.rationale,
            "requires_human_approval": final.requires_human_approval
            or self.config.get("agent", {}).get("require_human_approval", True),
            "confidence": final.confidence,
            "model_decision": model_decision.action.value,
            "drift_decision": drift_decision.action.value,
            "production_risk_summary": self._risk_summary(model_metrics, drift_report),
        }
        self._log_decision("recommend_action", result)
        return result

    def generate_release_note(
        self,
        model_name: str,
        version: str,
        metrics: dict[str, Any],
        changes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate human-readable release note."""
        changes = changes or ["Initial production release"]
        note = (
            f"## Model Release: {model_name} v{version}\n\n"
            f"**Key metrics:** ROC-AUC={metrics.get('roc_auc', 'N/A')}, "
            f"F1={metrics.get('f1', 'N/A')}\n\n"
            f"**Changes:**\n" + "\n".join(f"- {c}" for c in changes) + "\n\n"
            "*Requires human approval before deployment.*"
        )
        return {
            "model_name": model_name,
            "version": version,
            "release_note": note,
            "prompt_template": RELEASE_NOTE_PROMPT.format(
                model_name=model_name,
                version=version,
                metrics=json.dumps(metrics),
                changes=", ".join(changes),
            ),
        }

    def _log_decision(self, event_type: str, payload: dict[str, Any]) -> None:
        """Persist agent decision for audit trail."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "payload": payload,
        }
        log_path = (
            self.decision_log_dir
            / f"decision_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
        )
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        logger.info("Logged decision: %s", event_type)

    @staticmethod
    def _rule_based_summary(metrics: dict[str, Any], decision: PolicyDecision) -> str:
        roc = metrics.get("roc_auc", "N/A")
        f1 = metrics.get("f1", "N/A")
        return f"Model ROC-AUC={roc}, F1={f1}. Recommendation: {decision.action.value}. {decision.rationale}"

    @staticmethod
    def _risk_summary(metrics: dict[str, Any], drift: dict[str, Any]) -> str:
        risks = []
        if drift.get("drift_detected"):
            risks.append("Data drift detected")
        roc = metrics.get("roc_auc")
        if roc is not None and roc < 0.75:
            risks.append("Model performance below threshold")
        return "; ".join(risks) if risks else "No critical risks identified"
