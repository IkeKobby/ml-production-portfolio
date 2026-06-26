"""Model registry integration."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)

CHAMPION_DIR = Path("models/champion")
METADATA_FILENAME = "metadata.json"


def save_model_metadata(metadata: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist model metadata JSON alongside the champion artifact.

    Args:
        metadata: Training metadata including metrics and feature schema.
        output_dir: Directory for metadata file (defaults to models/champion).

    Returns:
        Path to written metadata.json.
    """
    output_dir = Path(output_dir or CHAMPION_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / METADATA_FILENAME
    payload = {
        **metadata,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "version": metadata.get("version", "0.2-predictive-baseline"),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Saved model metadata to %s", path)
    return path


def load_model_metadata(model_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Load champion model metadata if available."""
    model_dir = Path(model_dir or CHAMPION_DIR)
    path = model_dir / METADATA_FILENAME
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def register_model(
    model_path: str | Path,
    model_name: str,
    metadata: dict[str, Any] | None = None,
    backend: str = "local",
) -> str:
    """Register a trained model in MLflow or the local champion directory.

    Args:
        model_path: Path to serialized model artifact.
        model_name: Registered model name.
        metadata: Training metrics, feature schema, and timestamps.
        backend: ``mlflow`` or ``local``.

    Returns:
        Registry URI or local champion model path.
    """
    metadata = metadata or {}
    metadata.setdefault("model_name", model_name)

    if backend == "mlflow":
        logger.info("MLflow registration placeholder for %s", model_name)
        # TODO: mlflow.sklearn.log_model(...) and register_model(...)
        save_model_metadata(metadata)
        return f"mlflow://models/{model_name}"

    CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    dest = CHAMPION_DIR / "model.joblib"
    source = Path(model_path)
    if source.exists() and source.resolve() != dest.resolve():
        shutil.copy2(source, dest)
    metadata["model_path"] = str(dest)
    save_model_metadata(metadata)
    logger.info("Registered model locally at %s", dest)
    return str(dest)


def promote_model(model_name: str, stage: str = "Production") -> None:
    """Promote model to target stage in registry.

    TODO: Implement MLflow transition_model_version_stage.
    """
    logger.info("Promote %s to %s (placeholder)", model_name, stage)
