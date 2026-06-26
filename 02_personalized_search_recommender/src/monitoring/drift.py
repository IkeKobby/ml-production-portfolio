"""Embedding drift monitoring."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


def detect_embedding_drift(
    reference_embeddings: np.ndarray,
    current_embeddings: np.ndarray,
    threshold: float = 0.15,
) -> dict[str, Any]:
    """Detect shift in embedding centroid (placeholder)."""
    ref_centroid = reference_embeddings.mean(axis=0)
    cur_centroid = current_embeddings.mean(axis=0)
    shift = float(np.linalg.norm(ref_centroid - cur_centroid))
    drift_detected = shift > threshold
    logger.info("Embedding drift check | shift=%.4f drift=%s", shift, drift_detected)
    return {"centroid_shift": shift, "drift_detected": drift_detected, "threshold": threshold}
