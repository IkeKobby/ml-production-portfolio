"""Tests for FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(with_trained_model) -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint(client: TestClient, sample_features: dict[str, object]) -> None:
    response = client.post("/predict", json={"features": sample_features})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "probability" in data
    assert data["mock"] is False


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model_info")
    assert response.status_code == 200
    body = response.json()
    assert "feature_schema" in body
    assert body["model_loaded"] is True
    assert "metrics" in body


def test_predict_rejects_empty_body(client: TestClient) -> None:
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_without_model_returns_503(
    monkeypatch: pytest.MonkeyPatch,
    sample_features: dict[str, object],
) -> None:
    monkeypatch.setenv("MODEL_PATH", "models/does_not_exist.joblib")
    with TestClient(app) as test_client:
        response = test_client.post("/predict", json={"features": sample_features})
    assert response.status_code == 503
    assert (
        "run_training" in response.json()["detail"].lower()
        or "not found" in response.json()["detail"].lower()
    )
