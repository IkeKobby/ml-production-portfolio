"""Inference module for single and batch predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.build_features import build_features, resolve_feature_columns
from src.training.registry import load_model_metadata
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the model artifact is missing."""


class Predictor:
    """Wrapper for loading and running model inference."""

    def __init__(
        self,
        model_path: str | Path,
        threshold: float = 0.5,
        metadata_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> None:
        """Load serialized model and optional metadata from disk."""
        # TODO: support MLflow pyfunc loader for production deployments
        if not self.model_path.exists():
            raise ModelNotFoundError(
                f"Model artifact not found at {self.model_path}. "
                "Run `python scripts/run_training.py` first."
            )
        self.pipeline = joblib.load(self.model_path)
        self.metadata = load_model_metadata(self.model_path.parent) or {}
        if self.metadata_path and self.metadata_path.exists():
            import json

            with self.metadata_path.open(encoding="utf-8") as f:
                self.metadata = json.load(f)
        logger.info("Loaded model from %s", self.model_path)

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "churn_predictor"))

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("version", self.model_path.name))

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run inference for a single record."""
        return self._predict_dataframe(pd.DataFrame([features]))[0]

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run inference for a batch of records."""
        return self._predict_dataframe(pd.DataFrame(records))

    def _predict_dataframe(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        if self.pipeline is None:
            raise RuntimeError("Model not loaded. Call load() before predicting.")

        engineered = build_features(df)
        if self.metadata.get("feature_columns"):
            feature_cols = list(self.metadata["feature_columns"])
        else:
            numeric_cols, categorical_cols = resolve_feature_columns({})
            feature_cols = numeric_cols + categorical_cols

        missing = [c for c in feature_cols if c not in engineered.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        X = engineered[feature_cols]
        proba = self.pipeline.predict_proba(X)[:, 1]
        preds = (proba >= self.threshold).astype(int)
        return [
            {
                "prediction": int(pred),
                "probability": float(p),
                "label": "churn" if pred == 1 else "no_churn",
                "model_name": self.model_name,
                "model_version": self.model_version,
                "explanation": "placeholder — integrate SHAP or feature attributions later",
                "mock": False,
            }
            for pred, p in zip(preds, proba, strict=True)
        ]
