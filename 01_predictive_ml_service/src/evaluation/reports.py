"""Evaluation report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_report_payload(
    results: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized evaluation report dictionary."""
    overall = results.get("overall", {})
    metadata = metadata or {}
    validation_metrics = metadata.get("metrics", {}).get("validation", {})

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": metadata.get("model_name") or results.get("model_name", "unknown"),
        "training_timestamp": metadata.get("training_timestamp"),
        "roc_auc": overall.get("roc_auc", validation_metrics.get("roc_auc")),
        "f1": overall.get("f1", validation_metrics.get("f1")),
        "precision": overall.get("precision", validation_metrics.get("precision")),
        "recall": overall.get("recall", validation_metrics.get("recall")),
        "accuracy": overall.get("accuracy", validation_metrics.get("accuracy")),
        "confusion_matrix": overall.get("confusion_matrix"),
        "threshold": results.get("threshold", metadata.get("threshold", 0.5)),
        "dataset_row_count": results.get("n_samples"),
        "feature_count": results.get("feature_count"),
        "target_column": metadata.get("target_column"),
        "feature_columns": metadata.get("feature_columns", []),
        "model_comparison": metadata.get("comparison", []),
        "subgroups": {
            k: v for k, v in results.items() if k.startswith("subgroup_")
        },
    }


def generate_evaluation_report(
    results: dict[str, Any],
    output_dir: str | Path = "reports/model_reports",
    report_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write evaluation results to a JSON report file.

    TODO: Add HTML/PDF report with plots (confusion matrix, calibration curve).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = report_name or f"eval_report_{timestamp}.json"
    report_path = output_dir / filename

    report = build_report_payload(results, metadata)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Wrote evaluation report to %s", report_path)
    return report_path
