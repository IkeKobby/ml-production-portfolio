"""Tests for MLOps agent API."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_recommend_action(client: TestClient) -> None:
    resp = client.post(
        "/recommend_action",
        json={
            "model_metrics": {"roc_auc": 0.82},
            "drift_report": {"drift_detected": False},
        },
    )
    assert resp.status_code == 200
    assert resp.json()["action"] in {"promote", "retrain", "investigate", "rollback", "no_action"}


def test_generate_release_note(client: TestClient) -> None:
    resp = client.post(
        "/generate_model_release_note",
        json={
            "model_name": "churn_predictor",
            "version": "1.0.0",
            "metrics": {"roc_auc": 0.85, "f1": 0.72},
            "changes": ["Initial release"],
        },
    )
    assert resp.status_code == 200
    assert "churn_predictor" in resp.json()["release_note"]


def test_analyze_model_report(client: TestClient) -> None:
    resp = client.post(
        "/analyze_model_report",
        json={"report_data": {"roc_auc": 0.82, "f1": 0.71}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["recommendation"] in {"promote", "retrain", "investigate", "rollback", "no_action"}
    assert data["requires_human_approval"] is True


def test_analyze_model_report_requires_input(client: TestClient) -> None:
    resp = client.post("/analyze_model_report", json={})
    assert resp.status_code == 400
