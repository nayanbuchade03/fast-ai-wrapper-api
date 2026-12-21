"""Stage 1 (Bronze): Ingest raw CSV/JSONL verbatim as typed string Parquet."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

BRONZE_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("source_file", pa.string()),
        ("row_number", pa.int64()),
        ("event_id", pa.string()),
        ("source", pa.string()),
        ("event_ts", pa.string()),
        ("text", pa.string()),
        ("true_sentiment", pa.string()),
        ("raw_parse_error", pa.string()),
        ("ingest_ts", pa.timestamp("us", tz="UTC")),
        ("ingest_date", pa.date32()),
    ]
)


def _as_str(val: object) -> str | None:
    if val is None:
        return None
    return str(val)


def ingest_to_bronze(
    input_path: Path,
    bronze_dir: Path,
    run_id: str,
) -> tuple[Path, list[dict]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ingest_ts = datetime.now(timezone.utc)
    ingest_date = ingest_ts.date()
    records: list[dict] = []

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                records.append(
                    {
                        "run_id": run_id,
                        "source_file": input_path.name,
                        "row_number": idx,
                        "event_id": _as_str(row.get("event_id")),
                        "source": _as_str(row.get("source")),
                        "event_ts": _as_str(row.get("event_ts")),
                        "text": _as_str(row.get("text")),
                        "true_sentiment": _as_str(row.get("true_sentiment")),
                        "raw_parse_error": None,
                        "ingest_ts": ingest_ts,
                        "ingest_date": ingest_date,
                    }
                )
    elif suffix in {".jsonl", ".ndjson"}:
        with input_path.open("r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        raise ValueError("JSON line is not an object.")
                    records.append(
                        {
                            "run_id": run_id,
                            "source_file": input_path.name,
                            "row_number": idx,
                            "event_id": _as_str(obj.get("event_id")),
                            "source": _as_str(obj.get("source")),
                            "event_ts": _as_str(obj.get("event_ts")),
                            "text": _as_str(obj.get("text")),
                            "true_sentiment": _as_str(obj.get("true_sentiment")),
                            "raw_parse_error": None,
                            "ingest_ts": ingest_ts,
                            "ingest_date": ingest_date,
                        }
                    )
                except Exception as exc:
                    records.append(
                        {
                            "run_id": run_id,
                            "source_file": input_path.name,
                            "row_number": idx,
                            "event_id": None,
                            "source": None,
                            "event_ts": None,
                            "text": stripped,
                            "true_sentiment": None,
                            "raw_parse_error": str(exc),
                            "ingest_ts": ingest_ts,
                            "ingest_date": ingest_date,
                        }
                    )
    else:
        raise ValueError(f"Unsupported input format '{suffix}'. Use .csv or .jsonl.")

    partition_dir = bronze_dir / f"ingest_date={ingest_date.isoformat()}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    output_path = partition_dir / f"run_{run_id}.parquet"

    table = pa.Table.from_pylist(records, schema=BRONZE_SCHEMA)
    pq.write_table(table, output_path)
    return output_path, records