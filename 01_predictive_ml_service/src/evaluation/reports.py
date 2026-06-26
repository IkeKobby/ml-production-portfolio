"""Evaluation report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_evaluation_report(
    results: dict[str, Any],
    output_dir: str | Path = "reports/model_reports",
    report_name: str | None = None,
) -> Path:
    """Write evaluation results to JSON report file.

    TODO: Add HTML/PDF report with plots (confusion matrix, calibration curve).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = report_name or f"eval_report_{timestamp}.json"
    report_path = output_dir / filename

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Wrote evaluation report to %s", report_path)
    return report_path
