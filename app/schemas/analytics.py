from pydantic import BaseModel


class DailyMetric(BaseModel):
    event_date: str
    total_texts: int
    positive_count: int
    neutral_count: int
    negative_count: int
    negative_share_pct: float
    avg_confidence: float
    fallback_rate_pct: float
    p95_latency_ms: float
    top_source: str | None = None
    cumulative_texts: int
    rolling_3d_avg_texts: float
    dod_volume_delta: int | None = None


class SourceBreakdown(BaseModel):
    source: str
    total_texts: int
    positive_pct: float
    negative_pct: float
    avg_confidence: float
    p95_latency_ms: float


class ModelEvalMetric(BaseModel):
    label: str
    support: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_score: float


class QuarantineCount(BaseModel):
    run_id: str
    error_code: str
    rejected_rows: int


class AnalyticsSummaryResponse(BaseModel):
    warehouse_ready: bool
    total_texts: int
    positive_count: int
    neutral_count: int
    negative_count: int
    avg_confidence: float
    fallback_rate_pct: float
    labeled_count: int
    overall_accuracy_pct: float | None = None
    daily_metrics: list[DailyMetric]
    source_breakdown: list[SourceBreakdown]
    model_eval: list[ModelEvalMetric]
    quarantine_summary: list[QuarantineCount]


class PipelineRunRecord(BaseModel):
    run_id: str
    source_file: str
    provider_mode: str
    status: str
    started_at: str
    finished_at: str | None = None
    duration_ms: float | None = None
    raw_rows: int
    valid_rows: int
    quarantined_rows: int
    skipped_existing_rows: int
    enriched_rows: int
    error_message: str | None = None


class QuarantineRecord(BaseModel):
    quarantine_id: str
    run_id: str
    row_number: int | None = None
    event_id: str | None = None
    source: str | None = None
    event_ts_raw: str | None = None
    error_code: str
    error_detail: str
    quarantined_at: str