"""Prediction service layer."""

from __future__ import annotations

import os
from typing import Any

from src.inference.predict import Predictor
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


class PredictionService:
    """Orchestrates model loading and inference for the API."""

    def __init__(self, config_path: str = "configs/default.yaml") -> None:
        self.config = load_config(config_path)
        inference_cfg = self.config.get("inference", {})
        default_path = inference_cfg.get("model_path", "models/champion/model.joblib")
        self.model_path = os.getenv("MODEL_PATH", default_path)
        self.threshold = float(inference_cfg.get("probability_threshold", 0.5))
        # TODO: load champion model from MLflow registry when registry.backend is mlflow
        self.predictor = Predictor(self.model_path, threshold=self.threshold)
        self.predictor.load()

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run single-record prediction."""
        return self.predictor.predict_one(features)

    def batch_predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run batch prediction."""
        max_batch = self.config.get("api", {}).get("max_batch_size", 1000)
        if len(records) > max_batch:
            raise ValueError(f"Batch size {len(records)} exceeds max {max_batch}")
        return self.predictor.predict_batch(records)

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata for /model_info endpoint."""
        feat_cfg = self.config.get("features", {})
        feature_schema = feat_cfg.get("numeric", []) + feat_cfg.get("categorical", [])
        return {
            "model_name": self.config.get("registry", {}).get("model_name", "churn_predictor"),
            "model_path": str(self.model_path),
            "model_loaded": self.predictor.pipeline is not None,
            "feature_schema": feature_schema,
            "threshold": self.threshold,
            "metadata": {
                "domain": self.config.get("project", {}).get("domain"),
                "target": self.config.get("data", {}).get("target_column"),
            },
        }
