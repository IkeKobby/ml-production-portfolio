"""Experiment registry for ranking models."""

from __future__ import annotations

from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def register_ranking_experiment(metrics: dict[str, Any], experiment_name: str = "ranking") -> str:
    """Log ranking experiment to MLflow (placeholder)."""
    logger.info("Registered ranking experiment: %s", experiment_name)
    return f"mlflow://experiments/{experiment_name}"
