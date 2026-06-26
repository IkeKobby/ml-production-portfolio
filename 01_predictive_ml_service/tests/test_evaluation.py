"""Tests for evaluation and report generation."""

from __future__ import annotations

import joblib

from src.data.ingest import generate_sample_churn_dataset
from src.evaluation.evaluate import evaluate_model
from src.evaluation.reports import build_report_payload, generate_evaluation_report
from src.training.train import train_and_select_best
from src.utils.config import load_config


def test_evaluate_model_returns_metrics(tmp_path) -> None:
    config = load_config("configs/default.yaml")
    df = generate_sample_churn_dataset(n_rows=300, random_seed=3)
    pipeline, metadata = train_and_select_best(df, config)
    results = evaluate_model(pipeline, df, config)
    assert "overall" in results
    assert results["overall"]["roc_auc"] is not None


def test_generate_evaluation_report(tmp_path) -> None:
    config = load_config("configs/default.yaml")
    df = generate_sample_churn_dataset(n_rows=200, random_seed=4)
    pipeline, metadata = train_and_select_best(df, config)
    results = evaluate_model(pipeline, df, config)
    report_path = generate_evaluation_report(results, output_dir=tmp_path, metadata=metadata)
    assert report_path.exists()
    payload = build_report_payload(results, metadata)
    assert "roc_auc" in payload
    assert "confusion_matrix" in payload
