"""Data ingestion for MLOps artifacts (placeholder)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def ingest_artifact(path: str | Path) -> dict[str, Any]:
    """Load artifact metadata from filesystem."""
    path = Path(path)
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }
