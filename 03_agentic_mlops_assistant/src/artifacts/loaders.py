"""Artifact loaders from MLflow, filesystem, etc."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_latest_evaluation_report(reports_dir: str | Path) -> dict[str, Any] | None:
    """Load most recent evaluation report from directory."""
    reports_dir = Path(reports_dir)
    if not reports_dir.exists():
        return None
    reports = sorted(reports_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not reports:
        return None
    from src.artifacts.parsers import parse_evaluation_report

    return parse_evaluation_report(reports[0])


def load_mlflow_run_metrics(run_id: str) -> dict[str, Any]:
    """Load metrics from MLflow run (placeholder).

    TODO: mlflow.tracking.MlflowClient().get_run(run_id)
    """
    logger.info("MLflow run loader placeholder for run_id=%s", run_id)
    return {"run_id": run_id, "metrics": {}, "status": "placeholder"}
