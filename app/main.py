from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import get_settings
from app.routers import analyze, analytics, health
from app.services.analytics_service import AnalyticsService
from app.services.inference_service import InferenceService
from app.services.local_nlp import LocalNLPService


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    local_nlp = LocalNLPService()
    app.state.inference_service = InferenceService(local_nlp=local_nlp, settings=settings)
    app.state.analytics_service = AnalyticsService(settings=settings)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description=(
            "Medallion NLP data pipeline (Bronze/Silver/Gold Parquet + DuckDB SQL analytics) "
            "paired with FastAPI live inference and reporting endpoints."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(analyze.router)
    app.include_router(analytics.router)
    return app


app = create_app()