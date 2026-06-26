"""Monitoring alert utilities."""

from __future__ import annotations

from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def send_alert(
    subject: str,
    message: str,
    severity: str = "warning",
    channels: list[str] | None = None,
) -> dict[str, Any]:
    """Send monitoring alert to configured channels.

    TODO: Integrate email, Slack, PagerDuty webhooks.

    Args:
        subject: Alert subject line.
        message: Alert body.
        severity: info | warning | critical
        channels: Notification channels to use.

    Returns:
        Alert delivery status.
    """
    channels = channels or ["log"]
    logger.warning("[%s] %s: %s", severity.upper(), subject, message)
    return {
        "subject": subject,
        "severity": severity,
        "channels": channels,
        "status": "logged",
    }
