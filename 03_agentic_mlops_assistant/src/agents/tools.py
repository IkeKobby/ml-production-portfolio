"""Agent tool registry and implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.artifacts.loaders import load_mlflow_run_metrics
from src.artifacts.parsers import parse_drift_report, parse_evaluation_report
from src.utils.logging import get_logger

logger = get_logger(__name__)


ToolFn = Callable[..., dict[str, Any]]


class ToolRegistry:
    """Registry of tools the MLOps agent can invoke."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolFn] = {}
        self.register("read_evaluation_report", self._read_evaluation_report)
        self.register("read_drift_report", self._read_drift_report)
        self.register("read_mlflow_run", self._read_mlflow_run)

    def register(self, name: str, fn: ToolFn) -> None:
        self._tools[name] = fn

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        logger.info("Tool call: %s", name)
        return self._tools[name](**kwargs)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    @staticmethod
    def _read_evaluation_report(path: str) -> dict[str, Any]:
        return parse_evaluation_report(path)

    @staticmethod
    def _read_drift_report(path: str) -> dict[str, Any]:
        return parse_drift_report(path)

    @staticmethod
    def _read_mlflow_run(run_id: str) -> dict[str, Any]:
        return load_mlflow_run_metrics(run_id)
