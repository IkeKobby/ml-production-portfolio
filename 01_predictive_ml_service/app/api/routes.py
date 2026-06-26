"""Prediction API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas.request import BatchPredictionRequest, PredictionRequest
from app.schemas.response import BatchPredictionResponse, ModelInfoResponse, PredictionResponse
from src.inference.predict import ModelNotFoundError

router = APIRouter(prefix="", tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, body: PredictionRequest) -> PredictionResponse:
    """Score a single record."""
    service = request.app.state.prediction_service
    try:
        result = service.predict(body.features)
        return PredictionResponse(**result)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict(request: Request, body: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score multiple records in one request."""
    service = request.app.state.prediction_service
    try:
        results = service.batch_predict(body.records)
        predictions = [PredictionResponse(**r) for r in results]
        return BatchPredictionResponse(predictions=predictions, count=len(predictions))
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/model_info", response_model=ModelInfoResponse)
async def model_info(request: Request) -> ModelInfoResponse:
    """Return loaded model metadata and feature schema."""
    service = request.app.state.prediction_service
    info = service.get_model_info()
    return ModelInfoResponse(**info)
