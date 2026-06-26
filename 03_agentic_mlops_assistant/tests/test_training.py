"""Tests for MLOps policies."""

from src.agents.policies import MLOpsAction, evaluate_model_policy


def test_promote_when_auc_high() -> None:
    decision = evaluate_model_policy({"roc_auc": 0.85}, {"policies": {"min_roc_auc": 0.75}})
    assert decision.action == MLOpsAction.PROMOTE


def test_retrain_when_auc_low() -> None:
    decision = evaluate_model_policy({"roc_auc": 0.65}, {"policies": {"min_roc_auc": 0.75}})
    assert decision.action == MLOpsAction.RETRAIN
