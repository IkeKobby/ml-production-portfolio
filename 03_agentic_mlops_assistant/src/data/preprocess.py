"""Preprocess reports for agent consumption."""

from __future__ import annotations

from typing import Any


def normalize_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Extract float metrics from nested report structure."""
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
