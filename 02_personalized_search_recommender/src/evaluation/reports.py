"""Evaluation report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_evaluation_report(
    results: dict[str, Any], output_dir: str = "reports/model_reports"
) -> Path:
    """Write recommender evaluation report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"recommender_eval_{ts}.json"
    with path.open("w") as f:
        json.dump(
            {"generated_at": datetime.now(timezone.utc).isoformat(), "results": results},
            f,
            indent=2,
        )
    logger.info("Wrote report to %s", path)
    return path
