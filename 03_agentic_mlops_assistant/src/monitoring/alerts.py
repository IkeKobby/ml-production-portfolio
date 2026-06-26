"""Alerts for critical agent recommendations."""

from __future__ import annotations

from src.utils.logging import get_logger

logger = get_logger(__name__)


def alert_critical_recommendation(action: str, rationale: str) -> None:
    logger.warning("CRITICAL MLOps recommendation: %s — %s", action, rationale)
