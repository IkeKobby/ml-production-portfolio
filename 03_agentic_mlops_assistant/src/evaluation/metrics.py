"""Agent decision evaluation metrics."""

from __future__ import annotations

from typing import Any


def decision_agreement_rate(predictions: list[str], labels: list[str]) -> float:
    """Compute agreement between agent and expert labels."""
    if not predictions:
        return 0.0
    matches = sum(p == l for p, l in zip(predictions, labels, strict=True))
    return matches / len(predictions)


def compute_agent_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate agent evaluation metrics."""
    return {"n_decisions": float(len(results))}
