"""Tests for report feature extraction."""

from src.features.build_features import extract_report_features


def test_extract_report_features() -> None:
    result = extract_report_features({"overall_metrics": {"roc_auc": 0.9}})
    assert result["n_metrics"] == 1
