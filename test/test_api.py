import json
import httpx
import pytest
from app.config import Settings
from app.main import create_app
from app.services.inference_service import InferenceService
from app.services.local_nlp import LocalNLPService


@pytest.mark.asyncio
async def test_health_endpoint():
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        res = await client.get("/health")

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert "version" in body


@pytest.mark.asyncio
async def test_analyze_local_provider_success():
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        res = await client.post(
            "/api/v1/analyze",
            json={
                "text": "The new caching strategy drastically reduced latency.",
                "include_keywords": True,
                "top_k_keywords": 3,
                "provider": "local",
            },
        )

    assert res.status_code == 200
    data = res.json()
    assert data["sentiment"] == "Positive"
    assert data["provider_used"] == "local"
    assert data["fallback_triggered"] is False
    assert isinstance(data["keywords"], list)
    assert len(data["keywords"]) <= 3
    assert data["latency_ms"] >= 0.0


@pytest.mark.asyncio
async def test_analyze_rejects_blank_text():
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        res = await client.post("/api/v1/analyze", json={"text": "    "})

    assert res.status_code == 422


@pytest.mark.asyncio
async def test_analyze_auto_uses_llm_when_available():
    app = create_app()

    def mock_llm_handler(request: httpx.Request) -> httpx.Response:
        llm_json = json.dumps(
            {
                "sentiment": "Positive",
                "confidence_score": 0.96,
                "keywords": ["deployment", "latency"],
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": llm_json}}]},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_llm_handler))
    settings = Settings(llm_api_key="sk-test-key", llm_model="gpt-4o-mini")
    app.state.inference_service = InferenceService(
        local_nlp=LocalNLPService(),
        settings=settings,
        http_client=mock_client,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        res = await client.post(
            "/api/v1/analyze",
            json={
                "text": "Deployment reduced latency.",
                "include_keywords": True,
                "provider": "auto",
            },
        )

    await mock_client.aclose()
    assert res.status_code == 200
    data = res.json()
    assert data["provider_used"] == "llm"
    assert data["fallback_triggered"] is False
    assert data["confidence_score"] == 0.96
    assert data["keywords"] == ["deployment", "latency"]


@pytest.mark.asyncio
async def test_analyze_auto_falls_back_to_local_on_llm_failure():
    app = create_app()

    def failing_llm_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "Upstream unavailable"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_llm_handler))
    settings = Settings(llm_api_key="sk-test-key")
    app.state.inference_service = InferenceService(
        local_nlp=LocalNLPService(),
        settings=settings,
        http_client=mock_client,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        res = await client.post(
            "/api/v1/analyze",
            json={
                "text": "Frequent database timeouts caused severe service degradation.",
                "provider": "auto",
            },
        )

    await mock_client.aclose()
    assert res.status_code == 200
    data = res.json()
    assert data["sentiment"] == "Negative"
    assert data["provider_used"] == "local"
    assert data["fallback_triggered"] is True


@pytest.mark.asyncio
async def test_analyze_strict_llm_returns_502_when_upstream_fails():
    app = create_app()

    def failing_llm_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "Internal error"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_llm_handler))
    settings = Settings(llm_api_key="sk-test-key")
    app.state.inference_service = InferenceService(
        local_nlp=LocalNLPService(),
        settings=settings,
        http_client=mock_client,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        res = await client.post(
            "/api/v1/analyze",
            json={"text": "Test strict LLM mode.", "provider": "llm"},
        )

    await mock_client.aclose()
    assert res.status_code == 502