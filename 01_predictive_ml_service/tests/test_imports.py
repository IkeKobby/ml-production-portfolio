"""Import sanity checks — verify core modules load without side-effect errors."""

from __future__ import annotations

import importlib

MODULES = [
    "src.data.ingest",
    "src.data.validate",
    "src.data.preprocess",
    "src.features.build_features",
    "src.training.train",
    "src.training.registry",
    "src.evaluation.metrics",
    "src.evaluation.evaluate",
    "src.inference.predict",
    "src.monitoring.drift",
    "src.monitoring.performance",
    "src.utils.config",
    "app.main",
    "app.services.prediction_service",
]


def test_core_modules_import() -> None:
    """Every listed module should import cleanly."""
    for module in MODULES:
        importlib.import_module(module)
