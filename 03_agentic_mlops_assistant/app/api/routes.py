"""MLOps agent API routes."""

from fastapi import APIRouter, HTTPException, Request

from app.schemas.request import (
    AnalyzeDriftReportRequest,
    AnalyzeModelReportRequest,
    GenerateReleaseNoteRequest,
    RecommendActionRequest,
)
from app.schemas.response import AnalysisResponse, RecommendActionResponse, ReleaseNoteResponse

router = APIRouter(tags=["mlops-agent"])


@router.post("/analyze_model_report", response_model=AnalysisResponse)
async def analyze_model_report(
    request: Request, body: AnalyzeModelReportRequest
) -> AnalysisResponse:
    if not body.report_path and not body.report_data:
        raise HTTPException(status_code=400, detail="Provide report_path or report_data")
    service = request.app.state.agent_service
    result = service.analyze_model_report(body.report_path, body.report_data)
    return AnalysisResponse(
        analysis_id=result.get("analysis_id"),
        summary=result.get("summary", ""),
        recommendation=result.get("recommendation", "investigate"),
        rationale=result.get("rationale"),
        requires_human_approval=result.get("requires_human_approval", True),
        confidence=result.get("confidence", 0.0),
        metadata={"metrics": result.get("metrics", {})},
    )


@router.post("/analyze_drift_report", response_model=AnalysisResponse)
async def analyze_drift_report(
    request: Request, body: AnalyzeDriftReportRequest
) -> AnalysisResponse:
    if not body.report_path and not body.report_data:
        raise HTTPException(status_code=400, detail="Provide report_path or report_data")
    service = request.app.state.agent_service
    result = service.analyze_drift_report(body.report_path, body.report_data)
    return AnalysisResponse(
        analysis_id=result.get("analysis_id"),
        summary=result.get("summary", ""),
        recommendation=result.get("recommendation", "investigate"),
        requires_human_approval=result.get("requires_human_approval", True),
        confidence=result.get("confidence", 0.0),
        metadata={"drift_detected": result.get("drift_detected", False)},
    )


@router.post("/recommend_action", response_model=RecommendActionResponse)
async def recommend_action(
    request: Request, body: RecommendActionRequest
) -> RecommendActionResponse:
    service = request.app.state.agent_service
    result = service.recommend_action(body.model_metrics, body.drift_report)
    return RecommendActionResponse(**result)


@router.post("/generate_model_release_note", response_model=ReleaseNoteResponse)
async def generate_release_note(
    request: Request, body: GenerateReleaseNoteRequest
) -> ReleaseNoteResponse:
    service = request.app.state.agent_service
    result = service.generate_release_note(
        body.model_name, body.version, body.metrics, body.changes
    )
    return ReleaseNoteResponse(**result)
