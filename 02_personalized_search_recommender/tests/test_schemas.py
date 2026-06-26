"""Tests for Pydantic request/response schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.request import FeedbackRequest, RecommendRequest, SearchRequest


def test_search_request_requires_non_empty_query() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="")


def test_search_request_top_k_bounds() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="ml papers", top_k=0)


def test_recommend_request_requires_user_id() -> None:
    with pytest.raises(ValidationError):
        RecommendRequest.model_validate({"top_k": 5})


def test_feedback_request_accepts_valid_payload() -> None:
    req = FeedbackRequest(user_id="u1", item_id="paper_001", event_type="click")
    assert req.event_type == "click"
