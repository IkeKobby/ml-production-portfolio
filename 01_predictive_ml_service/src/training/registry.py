"""Model registry integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def register_model(
    model_path: str | Path,
    model_name: str,
    metadata: dict[str, Any] | None = None,
    backend: str = "local",
) -> str:
    """Register a trained model in MLflow or local registry.

    Args:
        model_path: Path to serialized model artifact.
        model_name: Registered model name.
        metadata: Additional tags/metrics to log.
        backend: 'mlflow' or 'local'.

    Returns:
        Registry URI or local artifact path.

    TODO: Implement MLflow log_model and register_model.
    """
    metadata = metadata or {}
    if backend == "mlflow":
        logger.info("MLflow registration placeholder for %s", model_name)
        # TODO: mlflow.sklearn.log_model(...)
        return f"mlflow://models/{model_name}"
    champion_dir = Path("models/champion")
    champion_dir.mkdir(parents=True, exist_ok=True)
    dest = champion_dir / "model.joblib"
    source = Path(model_path)
    if source.exists():
        import shutil

        shutil.copy2(source, dest)
    logger.info("Registered model locally at %s", dest)
    return str(dest)


def promote_model(model_name: str, stage: str = "Production") -> None:
    """Promote model to target stage in registry.

    TODO: Implement MLflow transition_model_version_stage.
    """
    logger.info("Promote %s to %s (placeholder)", model_name, stage)
