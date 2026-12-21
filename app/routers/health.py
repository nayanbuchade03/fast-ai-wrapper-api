from fastapi import APIRouter, Request
from app.config import get_settings

router = APIRouter(tags=["Operations"])


@router.get("/health", summary="Liveness, model, and warehouse readiness probe")
async def health_check(request: Request) -> dict:
    settings = get_settings()
    model_ready = getattr(request.app.state, "inference_service", None) is not None
    return {
        "status": "healthy",
        "version": settings.app_version,
        "local_nlp_loaded": model_ready,
        "llm_configured": bool(settings.llm_api_key),
        "warehouse_ready": settings.warehouse_path.exists(),
    }