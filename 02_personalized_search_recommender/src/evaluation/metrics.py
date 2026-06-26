"""Recommender evaluation metrics."""

from __future__ import annotations

import numpy as np


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """Compute Precision@K."""
    if k == 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """Compute Recall@K."""
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def average_precision(relevant: set[str], retrieved: list[str]) -> float:
    """Compute Average Precision for one query."""
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, item in enumerate(retrieved, start=1):
        if item in relevant:
            hits += 1
            score += hits / i
    return score / len(relevant)


def mrr(relevant_sets: list[set[str]], retrieved_lists: list[list[str]]) -> float:
    """Mean Reciprocal Rank across queries."""
    rr_scores = []
    for relevant, retrieved in zip(relevant_sets, retrieved_lists, strict=True):
        rr = 0.0
        for i, item in enumerate(retrieved, start=1):
            if item in relevant:
                rr = 1.0 / i
                break
        rr_scores.append(rr)
    return float(np.mean(rr_scores)) if rr_scores else 0.0


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """Compute NDCG@K (binary relevance placeholder)."""
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(retrieved[:k]) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def coverage(all_items: set[str], recommended: list[list[str]]) -> float:
    """Fraction of catalog items recommended at least once."""
    if not all_items:
        return 0.0
    seen = set()
    for recs in recommended:
        seen.update(recs)
    return len(seen) / len(all_items)
