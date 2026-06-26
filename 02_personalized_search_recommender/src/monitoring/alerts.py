"""Monitoring alerts for recommender service."""

from __future__ import annotations

from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def send_alert(subject: str, message: str, severity: str = "warning") -> dict[str, Any]:
    """Log monitoring alert (extend to Slack/email)."""
    logger.warning("[%s] %s: %s", severity.upper(), subject, message)
    return {"subject": subject, "severity": severity, "status": "logged"}
