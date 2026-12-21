"""Stage 2 (Quality & Quarantine): Validate Bronze rows and compute idempotency hash."""

import hashlib
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

_VALID_LABELS = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}
_WHITESPACE_RE = re.compile(r"\s+")

QUARANTINE_SCHEMA = pa.schema(
    [
        ("quarantine_id", pa.string()),
        ("run_id", pa.string()),
        ("row_number", pa.int64()),
        ("event_id", pa.string()),
        ("source", pa.string()),
        ("event_ts_raw", pa.string()),
        ("text_raw", pa.string()),
        ("error_code", pa.string()),
        ("error_detail", pa.string()),
        ("quarantined_at", pa.timestamp("us", tz="UTC")),
    ]
)


def compute_content_hash(source: str, text: str) -> str:
    """Natural dedupe key scoped to (source, normalized text)."""
    norm_source = source.strip().lower()
    norm_text = _WHITESPACE_RE.sub(" ", text.strip()).lower()
    return hashlib.sha256(f"{norm_source}|{norm_text}".encode("utf-8")).hexdigest()


def _parse_event_ts(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _quarantine(row: dict, run_id: str, code: str, detail: str, ts: datetime) -> dict:
    return {
        "quarantine_id": uuid.uuid4().hex,
        "run_id": run_id,
        "row_number": row.get("row_number"),
        "event_id": row.get("event_id"),
        "source": row.get("source"),
        "event_ts_raw": row.get("event_ts"),
        "text_raw": row.get("text"),
        "error_code": code,
        "error_detail": detail,
        "quarantined_at": ts,
    }


def validate_bronze_rows(
    bronze_rows: list[dict],
    run_id: str,
    max_text_length: int = 10000,
) -> tuple[list[dict], list[dict]]:
    valid_rows: list[dict] = []
    quarantine_rows: list[dict] = []
    seen_hashes: set[str] = set()
    now_ts = datetime.now(timezone.utc)

    for row in bronze_rows:
        if row.get("raw_parse_error"):
            quarantine_rows.append(
                _quarantine(row, run_id, "MALFORMED_JSON", row["raw_parse_error"], now_ts)
            )
            continue

        event_id = (row.get("event_id") or "").strip()
        if not event_id:
            quarantine_rows.append(
                _quarantine(row, run_id, "MISSING_EVENT_ID", "event_id is null or blank.", now_ts)
            )
            continue

        source = (row.get("source") or "").strip().lower()
        if not source:
            quarantine_rows.append(
                _quarantine(row, run_id, "MISSING_SOURCE", "source is null or blank.", now_ts)
            )
            continue

        text = (row.get("text") or "").strip()
        if not text:
            quarantine_rows.append(
                _quarantine(row, run_id, "BLANK_OR_NULL_TEXT", "text is null or whitespace only.", now_ts)
            )
            continue

        if len(text) > max_text_length:
            quarantine_rows.append(
                _quarantine(
                    row,
                    run_id,
                    "TEXT_TOO_LONG",
                    f"text length {len(text)} exceeds limit {max_text_length}.",
                    now_ts,
                )
            )
            continue

        event_ts = _parse_event_ts(row.get("event_ts"))
        if event_ts is None:
            quarantine_rows.append(
                _quarantine(
                    row,
                    run_id,
                    "INVALID_TIMESTAMP",
                    f"Cannot parse ISO timestamp: {row.get('event_ts')!r}",
                    now_ts,
                )
            )
            continue

        content_hash = compute_content_hash(source, text)
        if content_hash in seen_hashes:
            quarantine_rows.append(
                _quarantine(
                    row,
                    run_id,
                    "DUPLICATE_CONTENT_IN_BATCH",
                    f"Duplicate content_hash {content_hash[:12]}... within same batch.",
                    now_ts,
                )
            )
            continue
        seen_hashes.add(content_hash)

        raw_label = (row.get("true_sentiment") or "").strip().lower()
        true_sentiment = _VALID_LABELS.get(raw_label)

        valid_rows.append(
            {
                "content_hash": content_hash,
                "event_id": event_id,
                "source": source,
                "event_ts": event_ts,
                "event_date": event_ts.date(),
                "text": text,
                "true_sentiment": true_sentiment,
                "run_id": run_id,
                "ingest_date": row["ingest_date"],
            }
        )

    return valid_rows, quarantine_rows


def write_quarantine_parquet(
    quarantine_rows: list[dict],
    quarantine_dir: Path,
    run_id: str,
) -> Path | None:
    if not quarantine_rows:
        return None
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    output_path = quarantine_dir / f"run_{run_id}.parquet"
    table = pa.Table.from_pylist(quarantine_rows, schema=QUARANTINE_SCHEMA)
    pq.write_table(table, output_path)
    return output_path