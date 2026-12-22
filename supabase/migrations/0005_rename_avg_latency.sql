-- Task 5: eval_runs.avg_latency_ms stores the measured p50, not a mean.
-- Rename for accurate semantics (matches docs + result JSON keys).

ALTER TABLE eval_runs RENAME COLUMN avg_latency_ms TO p50_latency_ms;
