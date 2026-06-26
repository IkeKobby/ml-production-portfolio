"""Tests for training pipeline."""

from __future__ import annotations

from src.data.ingest import generate_sample_churn_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.inference.predict import Predictor
from src.training.registry import load_model_metadata, save_model_metadata
from src.training.train import train_and_select_best, train_single_model
from src.utils.config import load_config


def test_train_single_model_runs() -> None:
    config = load_config("configs/default.yaml")
    df = generate_sample_churn_dataset(n_rows=300, random_seed=1)
    pipeline, metadata = train_single_model(df, config, "logistic_regression")
    assert pipeline is not None
    assert metadata["n_train"] > 0
    assert "roc_auc" in metadata["metrics"]["validation"]


def test_train_and_select_best_compares_models() -> None:
    config = load_config("configs/default.yaml")
    df = generate_sample_churn_dataset(n_rows=400, random_seed=2)
    pipeline, metadata = train_and_select_best(df, config)
    assert pipeline is not None
    assert len(metadata.get("comparison", [])) == 2
    assert metadata["model_name"] in {"logistic_regression", "random_forest"}


def test_compute_classification_metrics() -> None:
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    y_proba = [0.1, 0.9, 0.4, 0.2]
    metrics = compute_classification_metrics(y_true, y_pred, y_proba)
    assert "roc_auc" in metrics
    assert "confusion_matrix" in metrics


def test_predictor_with_trained_model(trained_model_path) -> None:
    predictor = Predictor(trained_model_path)
    predictor.load()
    result = predictor.predict_one(
        {
            "tenure": 12,
            "monthly_charges": 79.5,
            "total_charges": 950.0,
            "contract_type": "Month-to-month",
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
        }
    )
    assert result["mock"] is False
    assert "model_name" in result


def test_model_metadata_roundtrip(tmp_path) -> None:
    meta = {"model_name": "test", "roc_auc": 0.9}
    path = save_model_metadata(meta, tmp_path)
    loaded = load_model_metadata(tmp_path)
    assert loaded is not None
    assert loaded["model_name"] == "test"
    assert path.exists()
