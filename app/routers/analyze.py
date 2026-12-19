from fastapi import APIRouter, Depends, HTTPException, Request, status
from app.config import get_settings
from app.schemas.analyze import AnalysisResponse, TextRequest
from app.services.inference_service import InferenceService, UpstreamLLMError
from app.services.local_nlp import LocalNLPService

router = APIRouter(prefix="/api/v1", tags=["Analysis"])


def get_inference_service(request: Request) -> InferenceService:
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        service = InferenceService(local_nlp=LocalNLPService(), settings=get_settings())
        request.app.state.inference_service = service
    return service


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze sentiment and extract keywords from text",
)
async def analyze_text(
    payload: TextRequest,
    service: InferenceService = Depends(get_inference_service),
) -> AnalysisResponse:
    try:
        return await service.analyze(
            text=payload.text,
            include_keywords=payload.include_keywords,
            top_k_keywords=payload.top_k_keywords,
            provider=payload.provider,
        )
    except UpstreamLLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc