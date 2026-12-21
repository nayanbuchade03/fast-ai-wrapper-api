"""Read-only DuckDB service exposing Gold views, run metadata, and quarantine records."""

from datetime import date, datetime
from typing import Any

import duckdb

from app.config import Settings


def _rows_to_dicts(cursor: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    columns = [desc[0] for desc in cursor.description]
    out: list[dict[str, Any]] = []
    for raw in cursor.fetchall():
        item: dict[str, Any] = {}
        for col, val in zip(columns, raw):
            if isinstance(val, (datetime, date)):
                item[col] = val.isoformat()
            else:
                item[col] = val
        out.append(item)
    return out


class AnalyticsService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _ready(self) -> bool:
        return self.settings.warehouse_path.exists()

    def get_summary(self) -> dict[str, Any]:
        if not self._ready():
            return {
                "warehouse_ready": False,
                "total_texts": 0,
                "positive_count": 0,
                "neutral_count": 0,
                "negative_count": 0,
                "avg_confidence": 0.0,
                "fallback_rate_pct": 0.0,
                "labeled_count": 0,
                "overall_accuracy_pct": None,
                "daily_metrics": [],
                "source_breakdown": [],
                "model_eval": [],
                "quarantine_summary": [],
            }

        with duckdb.connect(str(self.settings.warehouse_path), read_only=True) as con:
            con.execute("SET TimeZone = 'UTC';")
            kpi_row = con.execute(
                """
                SELECT
                    COUNT(*) AS total_texts,
                    COALESCE(SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END), 0) AS positive_count,
                    COALESCE(SUM(CASE WHEN sentiment = 'Neutral' THEN 1 ELSE 0 END), 0) AS neutral_count,
                    COALESCE(SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END), 0) AS negative_count,
                    COALESCE(ROUND(AVG(confidence_score), 4), 0.0) AS avg_confidence,
                    COALESCE(ROUND(100.0 * SUM(CASE WHEN fallback_triggered THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2), 0.0) AS fallback_rate_pct,
                    COUNT(is_correct) AS labeled_count,
                    ROUND(100.0 * AVG(CASE WHEN is_correct THEN 1.0 ELSE 0.0 END), 2) AS overall_accuracy_pct
                FROM fact_enriched_texts
                """
            ).fetchone()

            daily = _rows_to_dicts(con.execute("SELECT * FROM v_daily_sentiment_metrics"))
            sources = _rows_to_dicts(con.execute("SELECT * FROM v_source_breakdown"))
            eval_rows = _rows_to_dicts(con.execute("SELECT * FROM v_model_eval_metrics"))
            q_summary = _rows_to_dicts(con.execute("SELECT * FROM v_quarantine_summary"))

        return {
            "warehouse_ready": True,
            "total_texts": int(kpi_row[0]),
            "positive_count": int(kpi_row[1]),
            "neutral_count": int(kpi_row[2]),
            "negative_count": int(kpi_row[3]),
            "avg_confidence": float(kpi_row[4]),
            "fallback_rate_pct": float(kpi_row[5]),
            "labeled_count": int(kpi_row[6]),
            "overall_accuracy_pct": float(kpi_row[7]) if kpi_row[7] is not None else None,
            "daily_metrics": daily,
            "source_breakdown": sources,
            "model_eval": eval_rows,
            "quarantine_summary": q_summary,
        }

    def get_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self._ready():
            return []
        with duckdb.connect(str(self.settings.warehouse_path), read_only=True) as con:
            con.execute("SET TimeZone = 'UTC';")
            cur = con.execute(
                "SELECT * FROM pipeline_runs ORDER BY started_at DESC LIMIT ?",
                [limit],
            )
            return _rows_to_dicts(cur)

    def get_quarantine(
        self,
        run_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if not self._ready():
            return []
        with duckdb.connect(str(self.settings.warehouse_path), read_only=True) as con:
            con.execute("SET TimeZone = 'UTC';")
            if run_id:
                cur = con.execute(
                    """
                    SELECT quarantine_id, run_id, row_number, event_id, source,
                           event_ts_raw, error_code, error_detail, quarantined_at
                    FROM quarantine_records
                    WHERE run_id = ?
                    ORDER BY quarantined_at DESC
                    LIMIT ?
                    """,
                    [run_id, limit],
                )
            else:
                cur = con.execute(
                    """
                    SELECT quarantine_id, run_id, row_number, event_id, source,
                           event_ts_raw, error_code, error_detail, quarantined_at
                    FROM quarantine_records
                    ORDER BY quarantined_at DESC
                    LIMIT ?
                    """,
                    [limit],
                )
            return _rows_to_dicts(cur)