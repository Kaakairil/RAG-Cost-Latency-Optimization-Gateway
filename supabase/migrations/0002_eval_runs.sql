-- Task 2: eval_runs table for evaluation harness
-- Tracks baseline (all large model) vs optimized (router) cost/latency

CREATE TABLE eval_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  run_name TEXT NOT NULL,
  model_strategy TEXT NOT NULL CHECK (model_strategy IN ('baseline', 'optimized')),
  total_queries INT NOT NULL DEFAULT 0,
  total_input_tokens BIGINT NOT NULL DEFAULT 0,
  total_output_tokens BIGINT NOT NULL DEFAULT 0,
  total_cost_usd NUMERIC(10, 4) NOT NULL DEFAULT 0,
  avg_latency_ms NUMERIC(8, 2) NOT NULL DEFAULT 0,
  router_decisions JSONB,
  fallback_applied_count INT DEFAULT 0,
  created_at TIMESTAMP DEFAULT now(),
  updated_at TIMESTAMP DEFAULT now()
);

-- Index for query strategy + ordering by cost
CREATE INDEX idx_eval_runs_strategy_cost ON eval_runs(model_strategy, total_cost_usd DESC);

-- Replace IVFFlat index on vectors table: lists=100 too coarse for small corpus
-- HNSW: M=5 (bidirectional links), ef_construction=20 (construction effort)
DROP INDEX IF EXISTS idx_vectors_embedding_ivf;
CREATE INDEX idx_vectors_embedding_hnsw
  ON vectors USING hnsw (embedding vector_cosine_ops)
  WITH (m=5, ef_construction=20);

-- Composite index for (kind, namespace) filtering + score ordering (pushed down to scan)
CREATE INDEX idx_vectors_kind_namespace ON vectors(kind, namespace);
