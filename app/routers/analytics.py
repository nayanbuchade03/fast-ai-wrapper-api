from fastapi import APIRouter, Depends, Query, Request

from app.config import get_settings
from app.schemas.analytics import (
    AnalyticsSummaryResponse,
    PipelineRunRecord,
    QuarantineRecord,
)
from app.services.analytics_service import AnalyticsService

router = APIRouter(prefix="/api/v1/analytics", tags=["Analytics"])


def get_analytics_service(request: Request) -> AnalyticsService:
    service = getattr(request.app.state, "analytics_service", None)
    if service is None:
        service = AnalyticsService(settings=get_settings())
        request.app.state.analytics_service = service
    return service


@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    summary="Gold-layer sentiment KPIs, window-function trends, and model eval",
)
async def analytics_summary(
    service: AnalyticsService = Depends(get_analytics_service),
) -> dict:
    return service.get_summary()


@router.get(
    "/runs",
    response_model=list[PipelineRunRecord],
    summary="Recent batch pipeline run metadata",
)
async def pipeline_runs(
    limit: int = Query(default=20, ge=1, le=200),
    service: AnalyticsService = Depends(get_analytics_service),
) -> list[dict]:
    return service.get_runs(limit=limit)


@router.get(
    "/quarantine",
    response_model=list[QuarantineRecord],
    summary="Inspect rejected rows captured by data-quality validation",
)
async def quarantine_records(
    run_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    service: AnalyticsService = Depends(get_analytics_service),
) -> list[dict]:
    return service.get_quarantine(run_id=run_id, limit=limit)