"""Stage 4 (Gold): Load Silver/Quarantine Parquet into DuckDB and export analytics views."""

from pathlib import Path

import duckdb


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def init_warehouse(warehouse_path: Path, schema_sql_path: Path) -> None:
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = schema_sql_path.read_text(encoding="utf-8")
    with duckdb.connect(str(warehouse_path)) as con:
        con.execute(schema_sql)


def load_silver_and_quarantine(
    warehouse_path: Path,
    schema_sql_path: Path,
    enriched_parquet: Path | None,
    quarantine_parquet: Path | None,
) -> None:
    init_warehouse(warehouse_path, schema_sql_path)

    with duckdb.connect(str(warehouse_path)) as con:
        if enriched_parquet is not None and enriched_parquet.exists():
            src = _sql_path(enriched_parquet)
            con.execute(
                f"""
                INSERT INTO fact_enriched_texts
                SELECT s.*
                FROM read_parquet('{src}') AS s
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM fact_enriched_texts f
                    WHERE f.content_hash = s.content_hash
                );
                """
            )

        if quarantine_parquet is not None and quarantine_parquet.exists():
            qsrc = _sql_path(quarantine_parquet)
            con.execute(
                f"""
                INSERT INTO quarantine_records
                SELECT q.*
                FROM read_parquet('{qsrc}') AS q
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM quarantine_records qr
                    WHERE qr.quarantine_id = q.quarantine_id
                );
                """
            )

        # Refresh dimension table from fact table
        con.execute("DELETE FROM dim_source;")
        con.execute(
            """
            INSERT INTO dim_source (source, first_seen_date, total_records)
            SELECT source, MIN(event_date), COUNT(*)
            FROM fact_enriched_texts
            GROUP BY source;
            """
        )


def build_gold_outputs(
    warehouse_path: Path,
    analytics_sql_path: Path,
    gold_dir: Path,
) -> dict[str, Path]:
    gold_dir.mkdir(parents=True, exist_ok=True)
    analytics_sql = analytics_sql_path.read_text(encoding="utf-8")

    exports = {
        "v_daily_sentiment_metrics": gold_dir / "daily_sentiment_metrics.parquet",
        "v_source_breakdown": gold_dir / "source_breakdown.parquet",
        "v_model_eval_metrics": gold_dir / "model_eval_metrics.parquet",
        "v_quarantine_summary": gold_dir / "quarantine_summary.parquet",
    }

    with duckdb.connect(str(warehouse_path)) as con:
        con.execute(analytics_sql)
        for view_name, out_path in exports.items():
            dest = _sql_path(out_path)
            con.execute(f"COPY {view_name} TO '{dest}' (FORMAT PARQUET);")

    return exports


def record_pipeline_run(
    warehouse_path: Path,
    schema_sql_path: Path,
    run_meta: dict,
) -> None:
    init_warehouse(warehouse_path, schema_sql_path)
    with duckdb.connect(str(warehouse_path)) as con:
        con.execute(
            """
            INSERT INTO pipeline_runs (
                run_id, source_file, provider_mode, status,
                started_at, finished_at, duration_ms,
                raw_rows, valid_rows, quarantined_rows,
                skipped_existing_rows, enriched_rows, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_meta["run_id"],
                run_meta["source_file"],
                run_meta["provider_mode"],
                run_meta["status"],
                run_meta["started_at"],
                run_meta["finished_at"],
                run_meta["duration_ms"],
                run_meta["raw_rows"],
                run_meta["valid_rows"],
                run_meta["quarantined_rows"],
                run_meta["skipped_existing_rows"],
                run_meta["enriched_rows"],
                run_meta["error_message"],
            ],
        )