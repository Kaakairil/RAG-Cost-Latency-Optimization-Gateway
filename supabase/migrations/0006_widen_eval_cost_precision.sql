-- 0006: eval_runs.total_cost_usd was NUMERIC(10,4), which rounds the
-- notional per-run costs of local models (e.g. $0.00018 small-model spend)
-- to 0.0002 and anything under $0.00005 to 0.0000. NUMERIC(12,8) keeps
-- 8 decimals (sub-microdollar) with headroom up to $9,999.99999999.
-- Widening is lossless for existing rows; values already rounded stay rounded.

ALTER TABLE eval_runs
  ALTER COLUMN total_cost_usd TYPE NUMERIC(12, 8);
