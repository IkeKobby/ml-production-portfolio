"""Recommendation policies for MLOps decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class MLOpsAction(str, Enum):
    PROMOTE = "promote"
    RETRAIN = "retrain"
    ROLLBACK = "rollback"
    INVESTIGATE = "investigate"
    NO_ACTION = "no_action"


@dataclass
class PolicyDecision:
    action: MLOpsAction
    rationale: str
    confidence: float
    requires_human_approval: bool
    metadata: dict[str, Any]


def evaluate_model_policy(
    metrics: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> PolicyDecision:
    """Rule-based policy for model promotion decisions."""
    config = config or {}
    policies = config.get("policies", {})
    min_auc = policies.get("min_roc_auc", 0.75)
    roc_auc = metrics.get("roc_auc")

    if roc_auc is None:
        return PolicyDecision(
            action=MLOpsAction.INVESTIGATE,
            rationale="ROC-AUC not available in evaluation report",
            confidence=0.5,
            requires_human_approval=True,
            metadata={"metrics": metrics},
        )

    if roc_auc >= min_auc:
        return PolicyDecision(
            action=MLOpsAction.PROMOTE,
            rationale=f"ROC-AUC {roc_auc:.4f} meets threshold {min_auc}",
            confidence=0.8,
            requires_human_approval=policies.get("auto_promote", False) is False,
            metadata={"roc_auc": roc_auc},
        )

    return PolicyDecision(
        action=MLOpsAction.RETRAIN,
        rationale=f"ROC-AUC {roc_auc:.4f} below threshold {min_auc}",
        confidence=0.75,
        requires_human_approval=True,
        metadata={"roc_auc": roc_auc},
    )


def evaluate_drift_policy(
    drift_report: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> PolicyDecision:
    """Rule-based policy for drift response."""
    config = config or {}
    max_drift = config.get("policies", {}).get("max_drift_score", 0.15)
    drift_detected = drift_report.get("drift_detected", False)

    if drift_detected:
        return PolicyDecision(
            action=MLOpsAction.INVESTIGATE,
            rationale="Data drift detected — investigate before promotion",
            confidence=0.85,
            requires_human_approval=True,
            metadata=drift_report,
        )

    return PolicyDecision(
        action=MLOpsAction.NO_ACTION,
        rationale="No significant drift detected",
        confidence=0.7,
        requires_human_approval=False,
        metadata={"threshold": max_drift},
    )
