"""Health check endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Liveness/readiness health check."""
    return {
        "status": "healthy",
        "service": "agentic-mlops-assistant",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
