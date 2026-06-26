"""Tests for recommender API."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_search(client: TestClient) -> None:
    resp = client.post("/search", json={"query": "transformer papers", "top_k": 5})
    assert resp.status_code == 200
    assert resp.json()["count"] >= 0


def test_recommend(client: TestClient) -> None:
    resp = client.post("/recommend", json={"user_id": "user_001", "top_k": 3})
    assert resp.status_code == 200


def test_get_item(client: TestClient) -> None:
    resp = client.get("/item/paper_001")
    assert resp.status_code == 200
    assert resp.json()["item_id"] == "paper_001"


def test_feedback(client: TestClient) -> None:
    resp = client.post(
        "/feedback",
        json={"user_id": "user_001", "item_id": "paper_001", "event_type": "click"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "recorded"


def test_search_rejects_empty_query(client: TestClient) -> None:
    resp = client.post("/search", json={"query": ""})
    assert resp.status_code == 422
