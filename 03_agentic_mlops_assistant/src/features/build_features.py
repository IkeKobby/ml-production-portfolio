"""Feature extraction from artifacts (placeholder)."""

from __future__ import annotations

from typing import Any


def extract_report_features(report: dict[str, Any]) -> dict[str, Any]:
    """Extract structured features from parsed report."""
    return {"n_metrics": len(report.get("overall_metrics", report))}
