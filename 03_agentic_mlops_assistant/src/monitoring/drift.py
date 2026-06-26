"""Drift analysis for agent context."""

from __future__ import annotations

from typing import Any


def summarize_drift(drift_report: dict[str, Any]) -> str:
    if drift_report.get("drift_detected"):
        return "Drift detected in production data"
    return "No significant drift"
