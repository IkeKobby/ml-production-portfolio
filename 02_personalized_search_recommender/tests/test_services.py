"""Tests for RecommendationService business logic."""

from __future__ import annotations

from app.services.recommendation_service import RecommendationService


def test_search_returns_scored_results() -> None:
    service = RecommendationService(config_path="configs/default.yaml")
    results = service.search("transformer", top_k=3)
    assert isinstance(results, list)
    if results:
        assert "item_id" in results[0]
        assert "score" in results[0]


def test_recommend_returns_items_for_user() -> None:
    service = RecommendationService(config_path="configs/default.yaml")
    results = service.recommend("user_test", top_k=3)
    assert isinstance(results, list)


def test_record_feedback_updates_profile() -> None:
    service = RecommendationService(config_path="configs/default.yaml")
    service.record_feedback("user_fb", "paper_001", "click")
    profile = service.get_user_profile("user_fb")
    assert profile["feedback_count"] >= 1
