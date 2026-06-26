"""Import sanity checks — verify core modules load without side-effect errors."""

from __future__ import annotations

import importlib

MODULES = [
    "src.agents.mlops_agent",
    "src.agents.policies",
    "src.agents.tools",
    "src.artifacts.parsers",
    "src.artifacts.loaders",
    "src.evaluation.metrics",
    "src.utils.config",
    "app.main",
    "app.services.agent_service",
]


def test_core_modules_import() -> None:
    """Every listed module should import cleanly."""
    for module in MODULES:
        importlib.import_module(module)
