"""Evaluate agent decisions against expert labels."""

from __future__ import annotations

from src.evaluation.metrics import decision_agreement_rate


def evaluate_agent(predictions: list[str], expert_labels: list[str]) -> dict[str, float]:
    return {"agreement_rate": decision_agreement_rate(predictions, expert_labels)}
