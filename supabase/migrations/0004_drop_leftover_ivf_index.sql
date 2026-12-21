-- 0004: drop the leftover IVFFlat index on `vectors.embedding`
--
-- 0001 created `idx_vectors_embedding` (ivfflat, lists=100). 0002 replaced
-- it with HNSW but its `DROP INDEX idx_vectors_embedding_ivf` named an index
-- that never existed, so the ivfflat index survived silently — leaving TWO
-- indexes on the same column (ivfflat + hnsw) doubling write cost and
-- confusing planner. HNSW is the intended index for a small corpus.
DROP INDEX IF EXISTS idx_vectors_embedding;
