import csv
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.schemas.analyze import ModelProvider
from app.services.analytics_service import AnalyticsService
from pipeline.run_pipeline import run_pipeline


@pytest.mark.asyncio
async def test_analytics_summary_when_warehouse_missing(tmp_path: Path):
    app = create_app()
    empty_settings = Settings(data_dir=tmp_path / "empty_data", sql_dir=Path("sql"))
    app.state.analytics_service = AnalyticsService(settings=empty_settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        summary_res = await client.get("/api/v1/analytics/summary")
        runs_res = await client.get("/api/v1/analytics/runs")
        quarantine_res = await client.get("/api/v1/analytics/quarantine")

    assert summary_res.status_code == 200
    body = summary_res.json()
    assert body["warehouse_ready"] is False
    assert body["total_texts"] == 0
    assert body["daily_metrics"] == []
    assert runs_res.status_code == 200 and runs_res.json() == []
    assert quarantine_res.status_code == 200 and quarantine_res.json() == []


@pytest.mark.asyncio
async def test_analytics_endpoints_after_pipeline_run(tmp_path: Path):
    csv_path = tmp_path / "tickets.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["event_id", "source", "event_ts", "text", "true_sentiment"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "event_id": "T1",
                "source": "zendesk",
                "event_ts": "2026-12-15T10:00:00Z",
                "text": "Great customer support resolved the issue immediately.",
                "true_sentiment": "Positive",
            }
        )
        writer.writerow(
            {
                "event_id": "T2",
                "source": "slack_ops",
                "event_ts": "2026-12-16T11:00:00Z",
                "text": "   ",
                "true_sentiment": "Negative",
            }
        )

    settings = Settings(data_dir=tmp_path / "data", sql_dir=Path("sql"))
    await run_pipeline(csv_path, settings=settings, provider=ModelProvider.LOCAL)

    app = create_app()
    app.state.analytics_service = AnalyticsService(settings=settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        summary_res = await client.get("/api/v1/analytics/summary")
        runs_res = await client.get("/api/v1/analytics/runs")
        quarantine_res = await client.get("/api/v1/analytics/quarantine")
        bad_limit_res = await client.get("/api/v1/analytics/runs?limit=0")

    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert summary["warehouse_ready"] is True
    assert summary["total_texts"] == 1
    assert summary["labeled_count"] == 1
    assert len(summary["daily_metrics"]) == 1

    assert runs_res.status_code == 200
    runs = runs_res.json()
    assert len(runs) == 1
    assert runs[0]["status"] == "SUCCEEDED"
    assert "+00:00" in runs[0]["started_at"]

    assert quarantine_res.status_code == 200
    q_rows = quarantine_res.json()
    assert len(q_rows) == 1
    assert q_rows[0]["error_code"] == "BLANK_OR_NULL_TEXT"
    assert "+00:00" in q_rows[0]["quarantined_at"]
    assert "text_raw" not in q_rows[0]

    assert bad_limit_res.status_code == 422