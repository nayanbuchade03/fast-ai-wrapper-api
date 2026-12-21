CREATE TABLE IF NOT EXISTS dim_source (
    source VARCHAR PRIMARY KEY,
    first_seen_date DATE,
    total_records BIGINT
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id VARCHAR PRIMARY KEY,
    source_file VARCHAR NOT NULL,
    provider_mode VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    duration_ms DOUBLE,
    raw_rows BIGINT DEFAULT 0,
    valid_rows BIGINT DEFAULT 0,
    quarantined_rows BIGINT DEFAULT 0,
    skipped_existing_rows BIGINT DEFAULT 0,
    enriched_rows BIGINT DEFAULT 0,
    error_message VARCHAR
);

CREATE TABLE IF NOT EXISTS fact_enriched_texts (
    content_hash VARCHAR PRIMARY KEY,
    event_id VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    event_ts TIMESTAMPTZ NOT NULL,
    event_date DATE NOT NULL,
    text VARCHAR NOT NULL,
    true_sentiment VARCHAR,
    sentiment VARCHAR NOT NULL,
    confidence_score DOUBLE NOT NULL,
    keywords_json VARCHAR,
    provider_used VARCHAR NOT NULL,
    fallback_triggered BOOLEAN NOT NULL,
    latency_ms DOUBLE NOT NULL,
    is_correct BOOLEAN,
    run_id VARCHAR NOT NULL,
    ingest_date DATE NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS quarantine_records (
    quarantine_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    row_number BIGINT,
    event_id VARCHAR,
    source VARCHAR,
    event_ts_raw VARCHAR,
    text_raw VARCHAR,
    error_code VARCHAR NOT NULL,
    error_detail VARCHAR NOT NULL,
    quarantined_at TIMESTAMPTZ NOT NULL
);