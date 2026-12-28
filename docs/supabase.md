# Supabase backend

Supabase provides the Postgres + pgvector backend. It is **external** to the compose stack (see PRD §7, spec: "Supabase is a cloud project"; the API reaches it over the internet).

- Project: `tambobjvvmcgsxsujqtb` (Postgres 17, `vector` extension).
- Access: the API uses the **transaction pooler** (`SUPABASE_POOL_MODE=transaction`, port `6543`) with service-role credentials — no direct connection in production paths.
- Reproducibility: migrations in `supabase/migrations/` are the schema source of truth (apply via the Supabase SQL editor or `supabase db push`).

## Schema

Migrations: `0001_init.sql` (initial), `0002_eval_runs.sql` (eval + index swap), `0003_allow_error_route.sql` (route='error'), `0004_drop_leftover_ivf_index.sql` (index cleanup), `0005_rename_avg_latency.sql` (column rename), `0006_widen_eval_cost_precision.sql` (`total_cost_usd` → NUMERIC(12,8) so sub-cent local-model costs don't round to 0).

| Table | Purpose | Key columns |
|---|---|---|
| `requests` | one row per `/ask` | `route, fallback, cache_hit, cache_similarity, model, input/output_tokens, cost_usd, latency_ms, retrieval_ms, generation_ms, answer, user_id, namespace, created_at` |
| `cache_entries` | cached answers | `query, answer, namespace, created_at, expires_at (TTL), hit_count` |
| `vectors` | single vector store, `kind` discriminator | `kind ('corpus'\|'cache'), chunk_text, metadata (JSONB), embedding vector(384), entry_id FK→cache_entries, namespace` |
| `eval_runs` | eval harness summary rows | `run_name, model_strategy ('baseline'\|'optimized'), totals (total_cost_usd NUMERIC(12,8)), p50_latency_ms, router_decisions JSONB, fallback_applied_count` |

Key design decisions:

- **One `vectors` table, `kind` discriminator** — corpus and cache vectors share a table, discriminated by `kind`; cache rows FK to `cache_entries(id)` with `ON DELETE CASCADE`. This is the spec's "builder's kind-discriminator decision: default one table".
- **`requests.route` CHECK** — `('cache','small','large')`; failed eval queries are logged to the sweep's own JSON as `failed` and are *excluded from both arms* of the report, because `route` cannot hold `'failed'` and a failure is not a routing outcome.
- **Embeddings: `vector(384)`** — matches Ollama's `all-minilm` (MiniLM) embedder.

## Indexes

- `requests`: `created_at desc`, `route`, `(namespace, created_at desc)`.
- `cache_entries`: `(namespace, expires_at)` — TTL scans.
- `vectors`: **HNSW** `(embedding vector_cosine_ops)` with `m=5, ef_construction=20` (migration 0002 replaced the initial IVFFlat `lists=100`, which is too coarse for a small corpus), plus `(kind)`, `(kind, namespace)`.

## Access & security

- **RLS is intentionally off** (service-role access only; MVP — migration 0001 comment). The gateway does all DB work with the service-role key; there are no per-user policies.
- The two `vectors` indexes were hand-tuned (HNSW over IVFFlat) in migration 0002; this is a deliberate small-corpus optimization.
- The Supabase connection is a periodic source of transient drops ("server closed the connection unexpectedly") on this network; the eval runner and threshold sweep both retry with fresh-per-query sessions + backoff to ride these out.

## Connection notes

- **Pooler + SQLAlchemy:** `SUPABASE_POOL_MODE=transaction` and a `NullPool`/fresh-session-per-query pattern keeps long generation calls from holding pooled connections (Supabase's idle timeout would otherwise reap them mid-generate).
- **`sslmode=require`** is required by the pooler (per spec).
- **Eval isolation:** dev + eval share this one cloud project, separated by `namespace` (`default` vs `eval`). The eval runner resets only `kind='cache'` in its namespace at run start.
