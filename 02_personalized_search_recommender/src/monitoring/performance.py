"""Search and recommendation performance monitoring."""

from __future__ import annotations

from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def monitor_search_latency(
    latencies_ms: list[float], p95_threshold: float = 100.0
) -> dict[str, Any]:
    """Track search latency percentiles."""
    if not latencies_ms:
        return {"p95_ms": 0.0, "alert": False}
    sorted_lat = sorted(latencies_ms)
    p95_idx = int(0.95 * len(sorted_lat))
    p95 = sorted_lat[min(p95_idx, len(sorted_lat) - 1)]
    alert = p95 > p95_threshold
    logger.info("Search latency p95=%.1fms alert=%s", p95, alert)
    return {"p95_ms": p95, "threshold_ms": p95_threshold, "alert": alert}


def monitor_engagement(feedback_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute CTR and feedback rates (placeholder)."""
    clicks = sum(1 for e in feedback_events if e.get("event_type") == "click")
    impressions = sum(1 for e in feedback_events if e.get("event_type") == "impression")
    ctr = clicks / impressions if impressions else 0.0
    return {"ctr": ctr, "clicks": clicks, "impressions": impressions}
