"""Prediction service layer."""

from __future__ import annotations

import os
from typing import Any

from src.inference.predict import ModelNotFoundError, Predictor
from src.training.registry import load_model_metadata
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
        self.metadata = load_model_metadata() or {}
        self.predictor = Predictor(
            self.model_path,
            threshold=self.threshold,
            metadata_path=inference_cfg.get("metadata_path"),
        )
        self.model_loaded = False
        try:
            self.predictor.load()
            self.metadata = self.predictor.metadata or self.metadata
            self.model_loaded = True
        except ModelNotFoundError as exc:
            logger.warning("%s", exc)

    def _ensure_model(self) -> None:
        if not self.model_loaded:
            raise ModelNotFoundError(
                f"Model artifact not found at {self.model_path}. "
                "Run `python scripts/run_training.py` first."
            )

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run single-record prediction."""
        self._ensure_model()
        return self.predictor.predict_one(features)

    def batch_predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run batch prediction."""
        self._ensure_model()
        max_batch = self.config.get("api", {}).get("max_batch_size", 1000)
        if len(records) > max_batch:
            raise ValueError(f"Batch size {len(records)} exceeds max {max_batch}")
        return self.predictor.predict_batch(records)

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata for /model_info endpoint."""
        feat_cfg = self.config.get("features", {})
        feature_schema = self.metadata.get("feature_columns") or (
            feat_cfg.get("numeric", []) + feat_cfg.get("categorical", [])
        )
        val_metrics = self.metadata.get("metrics", {}).get("validation", {})
        return {
            "model_name": self.metadata.get("model_name")
            or self.config.get("registry", {}).get("model_name", "churn_predictor"),
            "model_path": str(self.model_path),
            "model_loaded": self.model_loaded,
            "feature_schema": feature_schema,
            "threshold": self.threshold,
            "version": self.metadata.get(
                "version", self.config.get("project", {}).get("version", "0.2")
            ),
            "training_timestamp": self.metadata.get("training_timestamp"),
            "metrics": val_metrics,
            "metadata": {
                "domain": self.config.get("project", {}).get("domain"),
                "target": self.config.get("data", {}).get("target_column"),
                "model_comparison": self.metadata.get("comparison", []),
            },
        }
