"""Search, retrieval, and recommendation inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocess import clean_text
from src.features.build_features import generate_embeddings
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class VectorIndex:
    """Placeholder vector index (FAISS/Qdrant integration TODO)."""

    embeddings: np.ndarray | None = None
    item_ids: list[str] = field(default_factory=list)

    def build(self, item_ids: list[str], embeddings: np.ndarray) -> None:
        self.item_ids = item_ids
        self.embeddings = embeddings
        logger.info("Built vector index with %d items", len(item_ids))

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        if self.embeddings is None:
            return []
        query = query_embedding / (np.linalg.norm(query_embedding) + 1e-9)
        matrix = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9)
        scores = matrix @ query
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.item_ids[i], float(scores[i])) for i in top_indices]


def keyword_search(items: pd.DataFrame, query: str, top_k: int = 10) -> list[tuple[str, float]]:
    """Simple keyword matching baseline (TF-style)."""
    query_tokens = set(clean_text(query).split())
    results: list[tuple[str, float]] = []
    for _, row in items.iterrows():
        text = row.get("search_text", row.get("title", ""))
        doc_tokens = set(str(text).split())
        overlap = len(query_tokens & doc_tokens)
        if overlap > 0:
            results.append((row["item_id"], overlap / max(len(query_tokens), 1)))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def vector_search(index: VectorIndex, query: str, top_k: int = 10) -> list[tuple[str, float]]:
    """Dense vector retrieval."""
    query_emb = generate_embeddings([query])[0]
    return index.search(query_emb, top_k=top_k)


def hybrid_search(
    items: pd.DataFrame,
    index: VectorIndex,
    query: str,
    top_k: int = 10,
    keyword_weight: float = 0.4,
    vector_weight: float = 0.6,
) -> list[tuple[str, float]]:
    """Combine keyword and vector scores."""
    kw_results = dict(keyword_search(items, query, top_k=top_k * 2))
    vec_results = dict(vector_search(index, query, top_k=top_k * 2))
    all_ids = set(kw_results) | set(vec_results)
    combined = [
        (
            item_id,
            keyword_weight * kw_results.get(item_id, 0)
            + vector_weight * vec_results.get(item_id, 0),
        )
        for item_id in all_ids
    ]
    combined.sort(key=lambda x: x[1], reverse=True)
    return combined[:top_k]


def rank_results(
    items: pd.DataFrame,
    candidates: list[tuple[str, float]],
    user_profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Re-rank candidates with heuristic personalization."""
    user_profile = user_profile or {}
    preferred_types = set(user_profile.get("preferred_item_types", []))
    ranked: list[dict[str, Any]] = []

    for item_id, score in candidates:
        item_row = items[items["item_id"] == item_id]
        if item_row.empty:
            continue
        item = item_row.iloc[0]
        boost = 0.1 if item.get("item_type") in preferred_types else 0.0
        ranked.append(
            {
                "item_id": item_id,
                "title": item.get("title"),
                "item_type": item.get("item_type"),
                "score": score + boost,
            }
        )
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked


def generate_recommendations(
    items: pd.DataFrame,
    index: VectorIndex,
    user_profile: dict[str, Any],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Generate personalized recommendations for a user."""
    interests = " ".join(user_profile.get("interests", ["machine learning"]))
    candidates = hybrid_search(items, index, interests, top_k=top_k * 2)
    return rank_results(items, candidates, user_profile)[:top_k]
