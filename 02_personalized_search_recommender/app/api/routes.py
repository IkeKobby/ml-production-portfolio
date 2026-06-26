"""Search and recommendation API routes."""

from fastapi import APIRouter, HTTPException, Request

from app.schemas.request import FeedbackRequest, RecommendRequest, SearchRequest
from app.schemas.response import (
    FeedbackResponse,
    ItemDetailResponse,
    ItemResult,
    RecommendResponse,
    SearchResponse,
    UserProfileResponse,
)

router = APIRouter(tags=["recommender"])


@router.post("/search", response_model=SearchResponse)
async def search(request: Request, body: SearchRequest) -> SearchResponse:
    service = request.app.state.recommendation_service
    results = service.search(body.query, top_k=body.top_k, user_id=body.user_id)
    items = [ItemResult(**r) for r in results]
    return SearchResponse(query=body.query, results=items, count=len(items))


@router.post("/recommend", response_model=RecommendResponse)
async def recommend(request: Request, body: RecommendRequest) -> RecommendResponse:
    service = request.app.state.recommendation_service
    results = service.recommend(body.user_id, top_k=body.top_k)
    items = [ItemResult(**r) for r in results]
    return RecommendResponse(user_id=body.user_id, recommendations=items, count=len(items))


@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(request: Request, body: FeedbackRequest) -> FeedbackResponse:
    service = request.app.state.recommendation_service
    service.record_feedback(body.user_id, body.item_id, body.event_type, body.metadata)
    return FeedbackResponse(user_id=body.user_id, item_id=body.item_id, event_type=body.event_type)


@router.get("/user_profile/{user_id}", response_model=UserProfileResponse)
async def user_profile(request: Request, user_id: str) -> UserProfileResponse:
    service = request.app.state.recommendation_service
    profile = service.get_user_profile(user_id)
    return UserProfileResponse(**profile)


@router.get("/item/{item_id}", response_model=ItemDetailResponse)
async def get_item(request: Request, item_id: str) -> ItemDetailResponse:
    service = request.app.state.recommendation_service
    item = service.get_item(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
    return ItemDetailResponse(**item)
