"""FastAPI application entry point for predictive ML service."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.routes import router as prediction_router
from app.services.prediction_service import PredictionService
from src.utils.logging import setup_logging

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize services on startup."""
    setup_logging(os.getenv("LOG_CONFIG", "configs/logging.yaml"))
    config_path = os.getenv("CONFIG_PATH", "configs/default.yaml")
    app.state.prediction_service = PredictionService(config_path=config_path)
    yield


app = FastAPI(
    title="Predictive ML Service",
    description="Production-style tabular ML prediction API",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(prediction_router)
