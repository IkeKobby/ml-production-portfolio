"""Recommendation and search service layer."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.ingest import load_items
from src.data.preprocess import preprocess_items
from src.features.build_features import build_item_features
from src.inference.predict import VectorIndex, generate_recommendations, hybrid_search, rank_results
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RecommendationService:
    """Orchestrates catalog loading, retrieval, ranking, and feedback."""

    def __init__(self, config_path: str = "configs/default.yaml") -> None:
        self.config = load_config(config_path)
        self.feedback_store: list[dict[str, Any]] = []
        self.user_profiles: dict[str, dict[str, Any]] = {}
        self._load_catalog()

    def _load_catalog(self) -> None:
        catalog_path = self.config.get("data", {}).get(
            "item_catalog_path", "data/sample/items.json"
        )
        self.items = preprocess_items(load_items(catalog_path))
        self.items = build_item_features(self.items, self.config)
        embeddings = np.stack(self.items["embedding"].tolist())
        # TODO: persist index to FAISS/Qdrant and reload on startup for production
        self.index = VectorIndex()
        self.index.build(self.items["item_id"].tolist(), embeddings)

    def search(
        self, query: str, top_k: int = 10, user_id: str | None = None
    ) -> list[dict[str, Any]]:
        retrieval_cfg = self.config.get("retrieval", {})
        candidates = hybrid_search(
            self.items,
            self.index,
            query,
            top_k=top_k,
            keyword_weight=retrieval_cfg.get("keyword_weight", 0.4),
            vector_weight=retrieval_cfg.get("vector_weight", 0.6),
        )
        profile = self.user_profiles.get(user_id) if user_id else None
        return rank_results(self.items, candidates, profile)[:top_k]

    def recommend(self, user_id: str, top_k: int = 10) -> list[dict[str, Any]]:
        profile = self._get_or_create_profile(user_id)
        return generate_recommendations(self.items, self.index, profile, top_k=top_k)

    def record_feedback(
        self, user_id: str, item_id: str, event_type: str, metadata: dict[str, Any] | None = None
    ) -> None:
        event = {
            "user_id": user_id,
            "item_id": item_id,
            "event_type": event_type,
            "metadata": metadata or {},
        }
        self.feedback_store.append(event)
        profile = self._get_or_create_profile(user_id)
        profile["feedback_count"] = profile.get("feedback_count", 0) + 1
        item = self.items[self.items["item_id"] == item_id]
        if not item.empty:
            item_type = item.iloc[0].get("item_type")
            types = set(profile.get("preferred_item_types", []))
            if item_type:
                types.add(item_type)
            profile["preferred_item_types"] = list(types)

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        return self._get_or_create_profile(user_id)

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        row = self.items[self.items["item_id"] == item_id]
        if row.empty:
            return None
        item = row.iloc[0]
        tags = item.get("tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",")]
        return {
            "item_id": item["item_id"],
            "title": item.get("title", ""),
            "item_type": item.get("item_type", ""),
            "description": item.get("description", ""),
            "tags": tags if isinstance(tags, list) else [],
            "url": item.get("url"),
            "metadata": {},
        }

    def _get_or_create_profile(self, user_id: str) -> dict[str, Any]:
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = {
                "user_id": user_id,
                "interests": ["machine learning", "deep learning"],
                "preferred_item_types": [],
                "feedback_count": 0,
            }
        return self.user_profiles[user_id]
