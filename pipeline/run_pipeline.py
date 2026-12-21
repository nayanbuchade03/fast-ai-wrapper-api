"""CLI orchestrator running Bronze -> Validate/Quarantine -> Silver -> Gold DuckDB."""

import argparse
import asyncio
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings, get_settings
from app.schemas.analyze import ModelProvider
from app.services.inference_service import InferenceService
from app.services.local_nlp import LocalNLPService
from pipeline.aggregate import (
    build_gold_outputs,
    load_silver_and_quarantine,
    record_pipeline_run,
)
from pipeline.ingest import ingest_to_bronze
from pipeline.transform import enrich_to_silver, load_existing_hashes
from pipeline.validate import validate_bronze_rows, write_quarantine_parquet


async def run_pipeline(
    input_path: Path,
    settings: Settings | None = None,
    provider: ModelProvider = ModelProvider.LOCAL,
    inference_service: InferenceService | None = None,
) -> dict:
    cfg = settings or get_settings()
    service = inference_service or InferenceService(local_nlp=LocalNLPService(), settings=cfg)

    run_id = uuid.uuid4().hex[:12]
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    meta = {
        "run_id": run_id,
        "source_file": input_path.name,
        "provider_mode": provider.value,
        "status": "FAILED",
        "started_at": started_at,
        "finished_at": None,
        "duration_ms": 0.0,
        "raw_rows": 0,
        "valid_rows": 0,
        "quarantined_rows": 0,
        "skipped_existing_rows": 0,
        "enriched_rows": 0,
        "error_message": None,
    }

    try:
        # 1. Bronze
        _, bronze_rows = ingest_to_bronze(input_path, cfg.bronze_dir, run_id)
        meta["raw_rows"] = len(bronze_rows)

        # 2. Validate & Quarantine
        valid_rows, quarantine_rows = validate_bronze_rows(
            bronze_rows,
            run_id=run_id,
            max_text_length=cfg.max_text_length,
        )
        meta["valid_rows"] = len(valid_rows)
        meta["quarantined_rows"] = len(quarantine_rows)
        quarantine_parquet = write_quarantine_parquet(
            quarantine_rows, cfg.silver_quarantine_dir, run_id
        )

        # 3. Silver (idempotent enrichment via PR 1 InferenceService)
        existing_hashes = load_existing_hashes(cfg.warehouse_path)
        enriched_parquet, enriched_rows, skipped_count = await enrich_to_silver(
            valid_rows=valid_rows,
            existing_hashes=existing_hashes,
            inference_service=service,
            enriched_dir=cfg.silver_enriched_dir,
            run_id=run_id,
            provider=provider,
            max_concurrency=cfg.pipeline_max_concurrency,
        )
        meta["skipped_existing_rows"] = skipped_count
        meta["enriched_rows"] = len(enriched_rows)

        # 4. Gold DuckDB warehouse + Parquet exports
        load_silver_and_quarantine(
            warehouse_path=cfg.warehouse_path,
            schema_sql_path=cfg.schema_sql_path,
            enriched_parquet=enriched_parquet,
            quarantine_parquet=quarantine_parquet,
        )
        build_gold_outputs(
            warehouse_path=cfg.warehouse_path,
            analytics_sql_path=cfg.analytics_sql_path,
            gold_dir=cfg.gold_dir,
        )

        meta["status"] = "SUCCEEDED"
    except Exception as exc:
        meta["error_message"] = str(exc)
        raise
    finally:
        meta["finished_at"] = datetime.now(timezone.utc)
        meta["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        record_pipeline_run(cfg.warehouse_path, cfg.schema_sql_path, meta)

    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bronze -> Silver -> Gold NLP analytics pipeline.")
    parser.add_argument("--input", type=Path, required=True, help="Path to source CSV or JSONL file.")
    parser.add_argument(
        "--provider",
        type=ModelProvider,
        choices=list(ModelProvider),
        default=ModelProvider.LOCAL,
        help="Inference mode (default: local for offline batch runs).",
    )
    args = parser.parse_args()

    result = asyncio.run(run_pipeline(input_path=args.input, provider=args.provider))
    print(
        f"Run {result['run_id']} [{result['status']}] in {result['duration_ms']} ms | "
        f"raw={result['raw_rows']} valid={result['valid_rows']} "
        f"quarantined={result['quarantined_rows']} skipped={result['skipped_existing_rows']} "
        f"enriched={result['enriched_rows']}"
    )


if __name__ == "__main__":
    main()