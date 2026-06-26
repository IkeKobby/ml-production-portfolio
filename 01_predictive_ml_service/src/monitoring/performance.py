"""Model performance monitoring module."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_classification_metrics
from src.monitoring.drift import detect_data_drift
from src.utils.logging import get_logger

logger = get_logger(__name__)


def monitor_performance(
    y_true: np.ndarray | list[Any],
    y_pred: np.ndarray | list[Any],
    y_proba: np.ndarray | list[float] | None = None,
    baseline_metrics: dict[str, float] | None = None,
    degradation_threshold: float = 0.05,
) -> dict[str, Any]:
    """Track current performance vs baseline and flag degradation.

    TODO: Wire to scheduled jobs and alerting (Slack/email).
    """
    current = compute_classification_metrics(y_true, y_pred, y_proba)
    float_metrics = {k: v for k, v in current.items() if isinstance(v, float)}

    alerts: list[str] = []
    if baseline_metrics:
        for metric, baseline_val in baseline_metrics.items():
            current_val = float_metrics.get(metric)
            if (
                current_val is not None
                and isinstance(baseline_val, (int, float))
                and baseline_val - current_val > degradation_threshold
            ):
                alerts.append(f"{metric} degraded: {baseline_val:.4f} -> {current_val:.4f}")

    logger.info("Performance monitoring | alerts=%d", len(alerts))
    return {
        "current_metrics": float_metrics,
        "baseline_metrics": baseline_metrics,
        "alerts": alerts,
        "degradation_detected": len(alerts) > 0,
    }


def generate_monitoring_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    drift_threshold: float = 0.1,
    output_dir: str | Path = "reports/monitoring_reports",
) -> Path:
    """Generate a combined monitoring JSON report for drift checks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    drift = detect_data_drift(reference, current, threshold=drift_threshold)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "drift": drift,
        "summary": {
            "drift_detected": drift["drift_detected"],
            "reference_rows": drift["reference_row_count"],
            "current_rows": drift["current_row_count"],
        },
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"monitoring_{timestamp}.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Wrote monitoring report to %s", report_path)
    return report_path
