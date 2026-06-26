"""Inference entry point — delegates to MLOpsAgent."""

from __future__ import annotations

from src.agents.mlops_agent import MLOpsAgent


def create_agent(config_path: str = "configs/default.yaml") -> MLOpsAgent:
    return MLOpsAgent(config_path=config_path)
