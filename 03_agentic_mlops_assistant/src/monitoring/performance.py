"""Agent performance monitoring."""

from __future__ import annotations

from typing import Any


def monitor_decision_latency(latencies_ms: list[float]) -> dict[str, Any]:
    if not latencies_ms:
        return {"mean_ms": 0.0}
    return {"mean_ms": sum(latencies_ms) / len(latencies_ms), "count": len(latencies_ms)}
