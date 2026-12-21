import csv
from pathlib import Path

import duckdb
import pytest

from app.config import Settings
from app.schemas.analyze import ModelProvider
from pipeline.ingest import ingest_to_bronze
from pipeline.run_pipeline import run_pipeline
from pipeline.validate import validate_bronze_rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["event_id", "source", "event_ts", "text", "true_sentiment"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_validate_routes_bad_and_duplicate_rows_to_quarantine(tmp_path: Path):
    csv_path = _write_csv(
        tmp_path / "dirty.csv",
        [
            {"event_id": "E1", "source": "zendesk", "event_ts": "2026-12-10T10:00:00Z", "text": "Great caching cut latency.", "true_sentiment": "Positive"},
            {"event_id": "E2", "source": "zendesk", "event_ts": "2026-12-10T11:00:00Z", "text": "  great  caching cut latency. ", "true_sentiment": "Positive"},
            {"event_id": "", "source": "zendesk", "event_ts": "2026-12-10T12:00:00Z", "text": "No id row.", "true_sentiment": "Neutral"},
            {"event_id": "E3", "source": "", "event_ts": "2026-12-10T12:00:00Z", "text": "No source row.", "true_sentiment": "Neutral"},
            {"event_id": "E4", "source": "app_store", "event_ts": "2026-12-10T12:00:00Z", "text": "   ", "true_sentiment": "Negative"},
            {"event_id": "E5", "source": "app_store", "event_ts": "bad-date", "text": "Bad timestamp.", "true_sentiment": "Negative"},
            {"event_id": "E6", "source": "app_store", "event_ts": "2026-12-10T12:00:00Z", "text": "x" * 60, "true_sentiment": "Negative"},
        ],
    )

    bronze_path, bronze_rows = ingest_to_bronze(csv_path, tmp_path / "data" / "bronze", "r1")
    assert bronze_path.exists()
    assert len(bronze_rows) == 7

    valid, quarantined = validate_bronze_rows(bronze_rows, run_id="r1", max_text_length=50)
    assert len(valid) == 1
    codes = {q["error_code"] for q in quarantined}
    assert codes == {
        "DUPLICATE_CONTENT_IN_BATCH",
        "MISSING_EVENT_ID",
        "MISSING_SOURCE",
        "BLANK_OR_NULL_TEXT",
        "INVALID_TIMESTAMP",
        "TEXT_TOO_LONG",
    }


def test_ingest_captures_malformed_jsonl_line(tmp_path: Path):
    jsonl = tmp_path / "events.jsonl"
    jsonl.write_text(
        '{"event_id":"J1","source":"slack_ops","event_ts":"2026-12-10T10:00:00Z","text":"Timeouts degraded service."}\n'
        '{broken json line\n',
        encoding="utf-8",
    )
    _, bronze_rows = ingest_to_bronze(jsonl, tmp_path / "bronze", "rj")
    valid, quarantined = validate_bronze_rows(bronze_rows, run_id="rj")
    assert len(valid) == 1
    assert len(quarantined) == 1
    assert quarantined[0]["error_code"] == "MALFORMED_JSON"


@pytest.mark.asyncio
async def test_full_pipeline_idempotency_and_gold_window_metrics(tmp_path: Path):
    csv_path = _write_csv(
        tmp_path / "batch.csv",
        [
            {"event_id": "1", "source": "zendesk", "event_ts": "2026-12-10T09:00:00Z", "text": "Caching reduced latency to milliseconds.", "true_sentiment": "Positive"},
            {"event_id": "2", "source": "zendesk", "event_ts": "2026-12-11T09:00:00Z", "text": "Batch job runs every night at midnight UTC.", "true_sentiment": "Neutral"},
            {"event_id": "3", "source": "app_store", "event_ts": "2026-12-11T14:00:00Z", "text": "Database timeouts caused severe service degradation.", "true_sentiment": "Negative"},
            {"event_id": "4", "source": "github_issues", "event_ts": "2026-12-12T08:00:00Z", "text": "API documentation made onboarding effortless.", "true_sentiment": "Positive"},
            {"event_id": "BAD", "source": "zendesk", "event_ts": "2026-12-12T08:00:00Z", "text": "  ", "true_sentiment": "Negative"},
        ],
    )
    settings = Settings(data_dir=tmp_path / "data", sql_dir=Path("sql"))

    run1 = await run_pipeline(csv_path, settings=settings, provider=ModelProvider.LOCAL)
    assert run1["status"] == "SUCCEEDED"
    assert run1["raw_rows"] == 5
    assert run1["valid_rows"] == 4
    assert run1["quarantined_rows"] == 1
    assert run1["enriched_rows"] == 4
    assert run1["skipped_existing_rows"] == 0

    run2 = await run_pipeline(csv_path, settings=settings, provider=ModelProvider.LOCAL)
    assert run2["status"] == "SUCCEEDED"
    assert run2["quarantined_rows"] == 1
    assert run2["skipped_existing_rows"] == 4
    assert run2["enriched_rows"] == 0

    with duckdb.connect(str(settings.warehouse_path), read_only=True) as con:
        fact_count = con.execute("SELECT COUNT(*) FROM fact_enriched_texts").fetchone()[0]
        daily = con.execute(
            "SELECT cumulative_texts, dod_volume_delta FROM v_daily_sentiment_metrics ORDER BY event_date"
        ).fetchall()
        eval_rows = con.execute(
            "SELECT label, precision, recall, f1_score FROM v_model_eval_metrics"
        ).fetchall()

    assert fact_count == 4
    assert [row[0] for row in daily] == [1, 3, 4]
    assert daily[0][1] is None  
    assert len(eval_rows) == 3
    assert all(0.0 <= row[1] <= 1.0 and 0.0 <= row[2] <= 1.0 and 0.0 <= row[3] <= 1.0 for row in eval_rows)
    for filename in (
        "daily_sentiment_metrics.parquet",
        "source_breakdown.parquet",
        "model_eval_metrics.parquet",
        "quarantine_summary.parquet",
    ):
        assert (settings.gold_dir / filename).exists()