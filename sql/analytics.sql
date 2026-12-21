CREATE OR REPLACE VIEW v_daily_sentiment_metrics AS
WITH daily AS (
    SELECT
        event_date,
        COUNT(*) AS total_texts,
        SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) AS positive_count,
        SUM(CASE WHEN sentiment = 'Neutral' THEN 1 ELSE 0 END) AS neutral_count,
        SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) AS negative_count,
        ROUND(AVG(confidence_score), 4) AS avg_confidence,
        ROUND(100.0 * SUM(CASE WHEN fallback_triggered THEN 1 ELSE 0 END) / COUNT(*), 2) AS fallback_rate_pct,
        ROUND(QUANTILE_CONT(latency_ms, 0.95), 2) AS p95_latency_ms
    FROM fact_enriched_texts
    GROUP BY event_date
),
top_source AS (
    SELECT event_date, source AS top_source
    FROM (
        SELECT
            event_date,
            source,
            COUNT(*) AS cnt,
            ROW_NUMBER() OVER (
                PARTITION BY event_date
                ORDER BY COUNT(*) DESC, source ASC
            ) AS rn
        FROM fact_enriched_texts
        GROUP BY event_date, source
    )
    WHERE rn = 1
)
SELECT
    d.event_date,
    d.total_texts,
    d.positive_count,
    d.neutral_count,
    d.negative_count,
    ROUND(100.0 * d.negative_count / d.total_texts, 2) AS negative_share_pct,
    d.avg_confidence,
    d.fallback_rate_pct,
    d.p95_latency_ms,
    ts.top_source,
    SUM(d.total_texts) OVER (
        ORDER BY d.event_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_texts,
    ROUND(AVG(d.total_texts) OVER (
        ORDER BY d.event_date
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 2) AS rolling_3d_avg_texts,
    d.total_texts - LAG(d.total_texts) OVER (ORDER BY d.event_date) AS dod_volume_delta
FROM daily d
LEFT JOIN top_source ts ON d.event_date = ts.event_date
ORDER BY d.event_date;

CREATE OR REPLACE VIEW v_source_breakdown AS
SELECT
    source,
    COUNT(*) AS total_texts,
    ROUND(100.0 * SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) / COUNT(*), 2) AS positive_pct,
    ROUND(100.0 * SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) / COUNT(*), 2) AS negative_pct,
    ROUND(AVG(confidence_score), 4) AS avg_confidence,
    ROUND(QUANTILE_CONT(latency_ms, 0.95), 2) AS p95_latency_ms
FROM fact_enriched_texts
GROUP BY source
ORDER BY total_texts DESC, source ASC;

CREATE OR REPLACE VIEW v_model_eval_metrics AS
WITH classes AS (
    SELECT unnest(['Positive', 'Neutral', 'Negative']) AS label
),
labeled AS (
    SELECT true_sentiment, sentiment
    FROM fact_enriched_texts
    WHERE true_sentiment IS NOT NULL
),
counts AS (
    SELECT
        c.label,
        SUM(CASE WHEN l.true_sentiment = c.label AND l.sentiment = c.label THEN 1 ELSE 0 END) AS tp,
        SUM(CASE WHEN l.true_sentiment != c.label AND l.sentiment = c.label THEN 1 ELSE 0 END) AS fp,
        SUM(CASE WHEN l.true_sentiment = c.label AND l.sentiment != c.label THEN 1 ELSE 0 END) AS fn,
        SUM(CASE WHEN l.true_sentiment = c.label THEN 1 ELSE 0 END) AS support
    FROM classes c
    LEFT JOIN labeled l ON 1 = 1
    GROUP BY c.label
)
SELECT
    label,
    support,
    tp,
    fp,
    fn,
    CASE WHEN (tp + fp) = 0 THEN 0.0 ELSE ROUND(tp * 1.0 / (tp + fp), 4) END AS precision,
    CASE WHEN (tp + fn) = 0 THEN 0.0 ELSE ROUND(tp * 1.0 / (tp + fn), 4) END AS recall,
    CASE
        WHEN (2 * tp + fp + fn) = 0 THEN 0.0
        ELSE ROUND((2.0 * tp) / (2 * tp + fp + fn), 4)
    END AS f1_score
FROM counts
ORDER BY label;

CREATE OR REPLACE VIEW v_quarantine_summary AS
SELECT
    run_id,
    error_code,
    COUNT(*) AS rejected_rows
FROM quarantine_records
GROUP BY run_id, error_code
ORDER BY run_id, rejected_rows DESC, error_code ASC;