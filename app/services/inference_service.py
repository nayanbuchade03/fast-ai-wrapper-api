import json
import logging
import time
import httpx
from pydantic import BaseModel, Field
from app.config import Settings
from app.schemas.analyze import AnalysisResponse, ModelProvider
from app.services.local_nlp import LocalNLPService

logger = logging.getLogger(__name__)


class UpstreamLLMError(Exception):
    """Raised when an explicit LLM request fails upstream."""


class _LLMStructuredOutput(BaseModel):
    sentiment: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    keywords: list[str] = Field(default_factory=list)


class InferenceService:
    """Coordinates external LLM inference with automatic fallback to LocalNLPService."""

    def __init__(
        self,
        local_nlp: LocalNLPService,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.local_nlp = local_nlp
        self.settings = settings
        self._external_client = http_client

    async def analyze(
        self,
        text: str,
        include_keywords: bool = False,
        top_k_keywords: int = 5,
        provider: ModelProvider = ModelProvider.AUTO,
    ) -> AnalysisResponse:
        start = time.perf_counter()

        if provider == ModelProvider.LOCAL:
            result = self.local_nlp.predict(text, include_keywords, top_k_keywords)
            return self._build_response(result, "local", False, start)

        if provider == ModelProvider.LLM:
            if not self.settings.llm_api_key:
                raise UpstreamLLMError("LLM provider requested, but LLM_API_KEY is not configured.")
            result = await self._call_llm(text, include_keywords, top_k_keywords)
            return self._build_response(result, "llm", False, start)

        if self.settings.llm_api_key:
            try:
                result = await self._call_llm(text, include_keywords, top_k_keywords)
                return self._build_response(result, "llm", False, start)
            except Exception as exc:
                logger.warning("LLM inference failed (%s); falling back to local NLP.", exc)
                result = self.local_nlp.predict(text, include_keywords, top_k_keywords)
                return self._build_response(result, "local", True, start)

        result = self.local_nlp.predict(text, include_keywords, top_k_keywords)
        return self._build_response(result, "local", False, start)

    async def _call_llm(
        self,
        text: str,
        include_keywords: bool,
        top_k_keywords: int,
    ) -> dict:
        system_prompt = (
            "You are a text analytics engine. Respond ONLY with valid JSON containing keys: "
            "'sentiment' (one of 'Positive', 'Neutral', 'Negative'), "
            "'confidence_score' (float between 0.0 and 1.0), and "
            f"'keywords' (list of up to {top_k_keywords} salient strings, or empty list if not requested)."
        )
        user_prompt = (
            f"Include keywords: {include_keywords}.\n"
            f"Analyze the following text:\n{text}"
        )
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"

        try:
            if self._external_client is not None:
                response = await self._external_client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                    response = await client.post(url, json=payload, headers=headers)

            response.raise_for_status()
            data = response.json()
            raw_content = data["choices"][0]["message"]["content"]
            parsed = _LLMStructuredOutput.model_validate(json.loads(raw_content))
        except Exception as exc:
            raise UpstreamLLMError(f"Upstream LLM call failed: {exc}") from exc

        normalized_sentiment = parsed.sentiment.strip().capitalize()
        if normalized_sentiment not in {"Positive", "Neutral", "Negative"}:
            normalized_sentiment = "Neutral"

        return {
            "sentiment": normalized_sentiment,
            "confidence_score": round(parsed.confidence_score, 4),
            "keywords": parsed.keywords[:top_k_keywords] if include_keywords else None,
        }

    @staticmethod
    def _build_response(
        result: dict,
        provider_used: str,
        fallback_triggered: bool,
        start_time: float,
    ) -> AnalysisResponse:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return AnalysisResponse(
            sentiment=result["sentiment"],
            confidence_score=result["confidence_score"],
            keywords=result["keywords"],
            provider_used=provider_used,
            fallback_triggered=fallback_triggered,
            latency_ms=elapsed_ms,
        )