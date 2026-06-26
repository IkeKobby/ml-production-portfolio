"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint(client: TestClient) -> None:
    payload = {
        "features": {
            "tenure": 12,
            "monthly_charges": 79.5,
            "total_charges": 950.0,
            "contract_type": "Month-to-month",
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
        }
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "probability" in data


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model_info")
    assert response.status_code == 200
    assert "feature_schema" in response.json()


def test_predict_rejects_empty_body(client: TestClient) -> None:
    response = client.post("/predict", json={})
    assert response.status_code == 422
