"""Offline recommender evaluation."""

from __future__ import annotations

from typing import Any

from src.evaluation.metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_recommender(
    queries: list[dict[str, Any]],
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate retrieval/recommendation quality offline.

    Each query dict should have:
        - relevant_items: set or list of relevant item IDs
        - retrieved_items: ranked list of item IDs
    """
    k_values = k_values or [5, 10]
    results: dict[str, Any] = {"by_k": {}}

    for k in k_values:
        precisions, recalls, ndcgs, aps = [], [], [], []
        for q in queries:
            relevant = set(q.get("relevant_items", []))
            retrieved = q.get("retrieved_items", [])
            precisions.append(precision_at_k(relevant, retrieved, k))
            recalls.append(recall_at_k(relevant, retrieved, k))
            ndcgs.append(ndcg_at_k(relevant, retrieved, k))
            aps.append(average_precision(relevant, retrieved))

        results["by_k"][k] = {
            "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
            "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
            "ndcg_at_k": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
            "map": sum(aps) / len(aps) if aps else 0.0,
        }

    logger.info("Offline evaluation complete for %d queries", len(queries))
    return results
