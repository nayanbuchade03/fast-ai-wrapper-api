# NLP Text Analytics Pipeline

A containerized text-analytics project combining a **live FastAPI inference service** with a **Medallion batch ETL pipeline (`Bronze → Silver → Gold` Parquet + DuckDB)**. Both paths share a single `InferenceService` engine supporting optional OpenAI-compatible LLM inference with automatic fallback to a local `scikit-learn` TF-IDF + Logistic Regression classifier.

## Architecture

```mermaid
flowchart LR
    subgraph Batch["Batch Medallion ETL (pipeline/)"]
        RAW["CSV / JSONL Source"] --> BRONZE["Bronze Parquet\n(all-string, Hive-partitioned)"]
        BRONZE --> VAL["Validate & Dedupe\n(sha256 + 7 rules)"]
        VAL -->|"bad / dup rows"| QUAR["Quarantine Parquet"]
        VAL -->|"valid rows"| SILVER["Silver Enrich\n(skip existing hashes)"]
    end

    subgraph Shared["Shared Engine (app/services/)"]
        INF["InferenceService\n(auto / llm / local)"]
        LOCAL["LocalNLPService\n(TF-IDF + LogReg)"]
        LLM["External LLM API\n(optional JSON mode)"]
        INF --> LOCAL
        INF -.->|"if LLM_API_KEY set"| LLM
    end

    subgraph Serving["Live API & Warehouse"]
        CLIENT["HTTP Client"] --> API_A["POST /api/v1/analyze"]
        API_A --> INF
        SILVER --> INF
        SILVER --> DUCK["DuckDB Warehouse\n(star schema + views)"]
        QUAR --> DUCK
        DUCK --> GOLD["Gold Parquet Exports\n(4 analytics tables)"]
        DUCK -.->|"read_only=True"| API_R["GET /api/v1/analytics/*"]
    end
```

### Key Features
- **Shared inference engine:** Live API requests and batch ETL runs call the exact same `InferenceService`, preventing drift between real-time and batch predictions.
- **LLM with automatic fallback:** In `auto` mode, if `LLM_API_KEY` is configured and the upstream call fails or times out, traffic falls back to the offline `LocalNLPService` and records `fallback_triggered: true`.
- **Medallion Parquet storage:** Immutable raw Bronze snapshots (including malformed JSON lines), cleaned/enriched Silver records, and Gold analytical exports.
- **Quality gate & quarantine:** Rejects invalid rows without aborting the batch using 7 error codes (`MALFORMED_JSON`, `MISSING_EVENT_ID`, `MISSING_SOURCE`, `BLANK_OR_NULL_TEXT`, `TEXT_TOO_LONG`, `INVALID_TIMESTAMP`, `DUPLICATE_CONTENT_IN_BATCH`).
- **Two-layer idempotency:** Computes `sha256(normalized_source | normalized_text)` to skip already-ingested rows *before* running inference, plus a SQL `WHERE NOT EXISTS` guard during DuckDB loads.
- **Analytical SQL:** DuckDB star schema (`fact_enriched_texts`, `dim_source`, `pipeline_runs`, `quarantine_records`) and 4 views computing `SUM OVER`, 3-row rolling `AVG`, `LAG` deltas, `ROW_NUMBER` tie-breaking, exact `QUANTILE_CONT` p95 latency, and per-class precision/recall/F1.
- **UTC consistency:** Forces `SET TimeZone = 'UTC';` on DuckDB read connections so timestamps match across Windows and Linux Docker.

---

## Project Layout

```text
nlp-text-analytics-pipeline/
├── app/
│   ├── config.py                # Pydantic Settings + computed data/SQL paths
│   ├── main.py                  # App factory, lifespan init, router wiring
│   ├── routers/                 # /health, /api/v1/analyze, /api/v1/analytics/*
│   ├── schemas/                 # Request/response contracts
│   └── services/                # LocalNLPService, InferenceService, AnalyticsService
├── pipeline/
│   ├── sample_data.py           # Deterministic synthetic CSV generator (seed=42)
│   ├── ingest.py                # Stage 1: CSV/JSONL -> Bronze Parquet
│   ├── validate.py              # Stage 2: Quality rules, sha256 hash, Quarantine
│   ├── transform.py             # Stage 3: Idempotent Silver enrichment
│   ├── aggregate.py             # Stage 4: DuckDB loader, Gold Parquet, run log
│   └── run_pipeline.py          # CLI orchestrator
├── sql/
│   ├── schema.sql               # Star schema & audit DDL
│   └── analytics.sql            # 4 DuckDB analytical views
├── test/                        # Offline pytest suite (14 tests using tmp_path)
├── data/                        # Gitignored local Bronze/Silver/Gold + DuckDB
├── Dockerfile                   # Non-root python:3.11-slim runtime image
├── .dockerignore
├── .env.example
├── requirements.txt             # Runtime dependencies
└── requirements-dev.txt         # Runtime + pytest dependencies
```

---

## Quick Start (Windows PowerShell)

*Requirements: Python 3.11+ (containerized on `python:3.11-slim`; also verified locally on Python 3.14 on Windows) and optionally Docker Desktop.*

1. **Clone and create an isolated virtual environment:**
   ```powershell
   git clone [https://github.com/nayanbuchade03/nlp-text-analytics-pipeline.git](https://github.com/nayanbuchade03/nlp-text-analytics-pipeline.git)
   cd nlp-text-analytics-pipeline
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements-dev.txt
   ```
   *(Mac/Linux: `source .venv/bin/activate`)*

2. **Optional — configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Leave `LLM_API_KEY` blank to run fully offline using `LocalNLPService`. Never commit `.env`.

3. **Generate sample data and run the pipeline twice (verifies idempotency):**
   ```powershell
   python -m pipeline.sample_data
   python -m pipeline.run_pipeline --input data\raw\support_tickets_sample.csv --provider local
   python -m pipeline.run_pipeline --input data\raw\support_tickets_sample.csv --provider local
   ```
   Run 1 ingests 168 raw rows (`160` valid enriched, `8` quarantined). Run 2 skips all `160` valid rows (`enriched=0`, `skipped=160`).

4. **Start the API and open Swagger UI:**
   ```powershell
   python -m uvicorn app.main:app --reload
   ```
   Visit `http://127.0.0.1:8000/docs`.

5. **Run the automated test suite:**
   ```powershell
   python -m pytest -v
   ```

---

## Using Your Own Real Dataset

Pass any `.csv` or `.jsonl` file with `--input`:

```powershell
python -m pipeline.run_pipeline --input path\to\your_file.csv --provider local
```

| Column | Required | Expected Format |
| :--- | :--- | :--- |
| `event_id` | Yes | Non-empty string identifier |
| `source` | Yes | Non-empty channel name (lowercased internally) |
| `event_ts` | Yes | ISO 8601 timestamp (naive defaults to UTC; offsets converted to UTC) |
| `text` | Yes | Non-blank string up to `MAX_TEXT_LENGTH` (default `10000`) |
| `true_sentiment` | No | `Positive`, `Neutral`, or `Negative` (case-insensitive); invalid/missing values are treated as unlabeled and excluded from accuracy metrics |

Use `--provider auto` to call your configured LLM with local fallback, or `--provider llm` for strict LLM-only mode.

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness flags (`local_nlp_loaded`, `llm_configured`, `warehouse_ready`) |
| `POST` | `/api/v1/analyze` | Single-text sentiment + keyword analysis (`auto` / `llm` / `local`) |
| `GET` | `/api/v1/analytics/summary` | KPIs, daily window metrics, source breakdown, model eval, quarantine counts |
| `GET` | `/api/v1/analytics/runs` | Recent batch run audit records (`limit` 1–200, default 20) |
| `GET` | `/api/v1/analytics/quarantine` | Rejected rows (`run_id` filter, `limit` 1–500, default 50; omits `text_raw`) |

---

## Run with Docker

```powershell
docker build -t nlp-text-analytics:latest .
docker run -d -p 8000:8000 -v "${PWD}\data:/app/data" --name nlp-pipeline nlp-text-analytics:latest
```

Run a batch job inside the container against the mounted `data\` volume:

```powershell
docker exec nlp-pipeline python -m pipeline.run_pipeline --input /app/data/raw/support_tickets_sample.csv --provider local
```

Stop and remove the container when finished (preserves host `data\`):

```powershell
docker stop nlp-pipeline
docker rm nlp-pipeline
```

---

## Honest Scope & Known Limitations

- **Synthetic data & seed corpus:** `pipeline/sample_data.py` generates synthetic support-ticket text with intentional quality defects to verify quarantine, idempotency, and SQL metrics. `LocalNLPService` is trained on a 36-sentence tech/ops seed corpus; high accuracy on the synthetic sample (e.g., ~98.75% on seed=42) reflects template overlap, not real-world generalization.
- **Quarantine grows on re-runs:** Valid facts are strictly idempotent, while rejected rows generate new `quarantine_id` UUIDs per run to preserve a per-run audit trail.
- **Row-based rolling average:** `rolling_3d_avg_texts` uses `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` (previous 2 present dates), not a calendar date spine.
- **Single-writer DuckDB lock:** DuckDB supports concurrent readers or one writer at a time. Avoid launching `run_pipeline` while another process holds a write lock or open long-lived connection.
- **Readiness nuance:** `warehouse_ready` checks whether `warehouse.duckdb` exists on disk. If an initial run fails before Gold views are created, `warehouse.duckdb` exists (created for `pipeline_runs`) without views until a run succeeds.