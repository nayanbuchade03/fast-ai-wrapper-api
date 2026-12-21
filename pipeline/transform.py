"""Stage 3 (Silver): Skip already-ingested hashes and enrich new rows via InferenceService."""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from app.schemas.analyze import ModelProvider
from app.services.inference_service import InferenceService

ENRICHED_SCHEMA = pa.schema(
    [
        ("content_hash", pa.string()),
        ("event_id", pa.string()),
        ("source", pa.string()),
        ("event_ts", pa.timestamp("us", tz="UTC")),
        ("event_date", pa.date32()),
        ("text", pa.string()),
        ("true_sentiment", pa.string()),
        ("sentiment", pa.string()),
        ("confidence_score", pa.float64()),
        ("keywords_json", pa.string()),
        ("provider_used", pa.string()),
        ("fallback_triggered", pa.bool_()),
        ("latency_ms", pa.float64()),
        ("is_correct", pa.bool_()),
        ("run_id", pa.string()),
        ("ingest_date", pa.date32()),
        ("processed_at", pa.timestamp("us", tz="UTC")),
    ]
)


def load_existing_hashes(warehouse_path: Path) -> set[str]:
    if not warehouse_path.exists():
        return set()
    with duckdb.connect(str(warehouse_path), read_only=True) as con:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "fact_enriched_texts" not in tables:
            return set()
        rows = con.execute("SELECT content_hash FROM fact_enriched_texts").fetchall()
        return {row[0] for row in rows}


async def enrich_to_silver(
    valid_rows: list[dict],
    existing_hashes: set[str],
    inference_service: InferenceService,
    enriched_dir: Path,
    run_id: str,
    provider: ModelProvider = ModelProvider.LOCAL,
    max_concurrency: int = 4,
    top_k_keywords: int = 5,
) -> tuple[Path | None, list[dict], int]:
    new_rows = [row for row in valid_rows if row["content_hash"] not in existing_hashes]
    skipped_count = len(valid_rows) - len(new_rows)

    if not new_rows:
        return None, [], skipped_count

    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _process(row: dict) -> dict:
        async with semaphore:
            analysis = await inference_service.analyze(
                text=row["text"],
                include_keywords=True,
                top_k_keywords=top_k_keywords,
                provider=provider,
            )
        is_correct = (
            (analysis.sentiment == row["true_sentiment"])
            if row["true_sentiment"] is not None
            else None
        )
        return {
            "content_hash": row["content_hash"],
            "event_id": row["event_id"],
            "source": row["source"],
            "event_ts": row["event_ts"],
            "event_date": row["event_date"],
            "text": row["text"],
            "true_sentiment": row["true_sentiment"],
            "sentiment": analysis.sentiment,
            "confidence_score": analysis.confidence_score,
            "keywords_json": json.dumps(analysis.keywords or []),
            "provider_used": analysis.provider_used,
            "fallback_triggered": analysis.fallback_triggered,
            "latency_ms": analysis.latency_ms,
            "is_correct": is_correct,
            "run_id": run_id,
            "ingest_date": row["ingest_date"],
            "processed_at": datetime.now(timezone.utc),
        }

    enriched_rows = await asyncio.gather(*(_process(row) for row in new_rows))

    enriched_dir.mkdir(parents=True, exist_ok=True)
    output_path = enriched_dir / f"run_{run_id}.parquet"
    table = pa.Table.from_pylist(enriched_rows, schema=ENRICHED_SCHEMA)
    pq.write_table(table, output_path)
    return output_path, enriched_rows, skipped_count