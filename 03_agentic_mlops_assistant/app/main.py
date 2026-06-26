"""FastAPI entry point for agentic MLOps assistant."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.routes import router as agent_router
from app.services.agent_service import AgentService
from src.utils.logging import setup_logging

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging(os.getenv("LOG_CONFIG", "configs/logging.yaml"))
    config_path = os.getenv("CONFIG_PATH", "configs/default.yaml")
    app.state.agent_service = AgentService(config_path=config_path)
    yield


app = FastAPI(
    title="Agentic MLOps Assistant",
    description="AI assistant for ML operations artifact inspection and recommendations",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(agent_router)
