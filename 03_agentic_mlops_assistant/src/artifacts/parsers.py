"""Artifact parsers for ML reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def parse_evaluation_report(path: str | Path) -> dict[str, Any]:
    """Parse JSON model evaluation report."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", data)
    overall = results.get("overall", results)
    logger.info("Parsed evaluation report from %s", path)
    return {"overall_metrics": overall, "raw": results}


def parse_drift_report(path: str | Path) -> dict[str, Any]:
    """Parse drift monitoring report (JSON placeholder)."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    drift = data.get("drift", data)
    logger.info("Parsed drift report from %s", path)
    return drift
