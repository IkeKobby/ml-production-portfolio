"""Inference module for single and batch predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.build_features import build_features
from src.utils.logging import get_logger

logger = get_logger(__name__)


class Predictor:
    """Wrapper for loading and running model inference."""

    def __init__(self, model_path: str | Path, threshold: float = 0.5) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.pipeline: Pipeline | None = None

    def load(self) -> None:
        """Load serialized model from disk."""
        # TODO: support MLflow pyfunc or custom model loader for production deployments
        if not self.model_path.exists():
            logger.warning("Model not found at %s — using mock predictions", self.model_path)
            self.pipeline = None
            return
        self.pipeline = joblib.load(self.model_path)
        logger.info("Loaded model from %s", self.model_path)

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run inference for a single record."""
        df = pd.DataFrame([features])
        return self._predict_dataframe(df)[0]

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run inference for a batch of records."""
        df = pd.DataFrame(records)
        return self._predict_dataframe(df)

    def _predict_dataframe(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        df = build_features(df)
        if self.pipeline is None:
            return [self._mock_prediction(i) for i in range(len(df))]

        proba = self.pipeline.predict_proba(df)[:, 1]
        preds = (proba >= self.threshold).astype(int)
        return [
            {
                "prediction": int(pred),
                "probability": float(p),
                "label": "churn" if pred == 1 else "no_churn",
            }
            for pred, p in zip(preds, proba, strict=True)
        ]

    @staticmethod
    def _mock_prediction(index: int) -> dict[str, Any]:
        """Return placeholder prediction when no model is loaded."""
        prob = 0.35 + (index % 3) * 0.1
        pred = int(prob >= 0.5)
        return {
            "prediction": pred,
            "probability": prob,
            "label": "churn" if pred == 1 else "no_churn",
            "mock": True,
        }
