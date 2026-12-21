"""Generates a deterministic synthetic support-ticket CSV for pipeline testing.

Note: Data is synthetic and includes intentional quality defects (blank text,
missing IDs/sources, bad timestamps, oversized payload, duplicate rows) so
quarantine routing, idempotency, and evaluation metrics can be exercised locally.
Replace with any real CSV/JSONL via `python -m pipeline.run_pipeline --input <file>`.
"""

import argparse
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

_SOURCES = ["zendesk", "app_store", "github_issues", "slack_ops"]

_TEMPLATES: dict[str, list[str]] = {
    "Positive": [
        "Customers praised the responsive interface and faster search after the update.",
        "Indexing dropped query latency dramatically and raised throughput across nodes.",
        "Onboarding felt effortless thanks to clear API documentation and clean architecture.",
        "Zero downtime all week; automated deployments finished ahead of schedule.",
        "Caching reduced response times from seconds down to milliseconds for checkout.",
        "Support resolved the production ticket immediately and user retention improved.",
        "Feature engineering raised model accuracy and benchmarks exceeded targets.",
        "Smooth integration experience with reliable retry behavior in staging.",
    ],
    "Neutral": [
        "The scheduled batch job executes daily at midnight UTC across partitions.",
        "Endpoint v2 accepts JSON payloads over HTTPS and returns standard HTTP codes.",
        "Monthly active users are summarized across three cloud storage regions.",
        "Configuration values were moved into an environment file during maintenance.",
        "Review meeting is booked for Thursday afternoon in the engineering room.",
        "Records are archived in partitioned Parquet files totaling fifty thousand rows.",
        "The container listens on port eight thousand and documents setup steps.",
        "The pipeline extracts staging rows and updates the downstream summary table.",
    ],
    "Negative": [
        "Database timeouts triggered severe service degradation during peak traffic.",
        "Application crashed under moderate load after high memory restarts.",
        "Customers reported slow load times and broken checkout flows all morning.",
        "Missing input validation exposed unhandled server errors in production.",
        "Deployment failed because network permissions were misconfigured again.",
        "Latency spiked sharply following the latest release and debugging stalled.",
        "Concurrent writes collided and caused partial data corruption in staging.",
        "Outdated dependencies flagged critical vulnerabilities; upstream drops connections.",
    ],
}

_CONTEXT_TAGS = [
    "Observed in EU region.",
    "Reported by enterprise tier.",
    "Flagged during Monday audit.",
    "Linked to release v2.4.",
    "Verified by on-call engineer.",
    "Tracked under sprint review.",
    "Escalated from mobile clients.",
    "Confirmed on staging cluster.",
]


def generate_sample_csv(
    output_path: Path = Path("data/raw/support_tickets_sample.csv"),
    clean_rows: int = 160,
    days: int = 14,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    end_date = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)

    rows: list[dict[str, str]] = []
    sentiments = ["Positive", "Neutral", "Negative"]

    for i in range(1, clean_rows + 1):
        sentiment = rng.choices(sentiments, weights=[0.38, 0.28, 0.34], k=1)[0]
        base = rng.choice(_TEMPLATES[sentiment])
        tag = rng.choice(_CONTEXT_TAGS)
        day_offset = rng.randint(0, days - 1)
        ts = end_date - timedelta(days=day_offset, minutes=rng.randint(0, 700))

        rows.append(
            {
                "event_id": f"EVT-{i:04d}",
                "source": rng.choice(_SOURCES),
                "event_ts": ts.isoformat().replace("+00:00", "Z"),
                "text": f"{base} {tag} Ref #{i}.",
                "true_sentiment": sentiment,
            }
        )

    dirty_rows = [
        {"event_id": "", "source": "zendesk", "event_ts": "2026-12-16T10:00:00Z", "text": "Missing event identifier row.", "true_sentiment": "Neutral"},
        {"event_id": "EVT-BAD-01", "source": "app_store", "event_ts": "2026-12-16T10:05:00Z", "text": "   ", "true_sentiment": "Negative"},
        {"event_id": "EVT-BAD-02", "source": "github_issues", "event_ts": "2026-12-16T10:10:00Z", "text": "", "true_sentiment": "Positive"},
        {"event_id": "EVT-BAD-03", "source": "", "event_ts": "2026-12-16T10:15:00Z", "text": "Valid message but missing source channel.", "true_sentiment": "Neutral"},
        {"event_id": "EVT-BAD-04", "source": "slack_ops", "event_ts": "not-a-timestamp", "text": "Invalid date string from upstream webhook.", "true_sentiment": "Negative"},
        {"event_id": "EVT-BAD-05", "source": "zendesk", "event_ts": "2026-12-16T10:25:00Z", "text": "A" * 10050, "true_sentiment": "Negative"},
        {**rows[0], "event_id": "EVT-DUP-01"},
        {**rows[1], "event_id": "EVT-DUP-02"},
    ]
    rows.extend(dirty_rows)
    rng.shuffle(rows)

    fieldnames = ["event_id", "source", "event_ts", "text", "true_sentiment"]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic labeled support-ticket CSV.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/support_tickets_sample.csv"))
    parser.add_argument("--rows", type=int, default=160)
    args = parser.parse_args()
    out = generate_sample_csv(output_path=args.output, clean_rows=args.rows)
    print(f"Generated sample dataset at: {out}")


if __name__ == "__main__":
    main()