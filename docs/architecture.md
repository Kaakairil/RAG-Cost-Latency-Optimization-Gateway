# Architecture

The RAG Cost & Latency Optimization Gateway is a thin FastAPI service in front of a RAG pipeline. It measures and cuts LLM cost and p95 latency by (1) serving near-duplicate questions from a semantic cache and (2) routing questions to a cheap small model with fallback to a large one. Every request is logged to Supabase and visualized in a Streamlit dashboard.

```
User ──> POST /ask ──> API (FastAPI)
                          │
                          │ 1. embed query (Ollama /api/embed, all-minilm)
                          ▼
                    ┌─> Semantic cache (pgvector)
                    │     hit  ────────────────> return cached answer ($0)
                    │     miss
                    ▼
              Retrieval (top-k corpus chunks, pgvector)
                    │
                    ▼
              Heuristic router ──→ small (qwen3:4b)  ─┐
                    │           └─→ large (qwen3:8b)  ├─> generate (grounded)
                    │                                  └─→ fallback: small ─→ large
                    ▼                                        (low confidence)
              Cache write (miss path)
                    │
                    ▼
              Log to Supabase `requests` ──> Streamlit dashboard
```

Components:

| Component | Location | Responsibility |
|---|---|---|
| API | `src/gateway/api/routes_ask.py` | `POST /ask` flow: embed → cache → retrieve → route → generate → fallback → cache write → log. Returns answer + `meta` (PRD §13.9). |
| Sematic cache | `src/gateway/cache/store_pgvector.py` | Nearest cached answer per namespace via pgvector, threshold + TTL gated. |
| Embedder | `src/gateway/cache/embedder.py` | `embed` / `embed_batch` → Ollama `/api/embed`. |
| Retriever | `src/gateway/rag/retriever.py` | Top-`k` corpus chunks (`kind='corpus'`) cosine nearest. |
| Router | `src/gateway/router/heuristic.py` | Complex-hint + retrieval-score + query-length → `small`/`large`. |
| Fallback | `src/gateway/router/fallback.py` | Confidence gate; re-runs `small` answers on `large`. |
| Generator | `src/gateway/rag/generator.py`, `llm/ollama_client.py` | Grounded generation, temp 0, fixed seed, `think:false`. |
| Observability | `src/gateway/observability/` | `requests` rows, cost model, metrics endpoints. |
| Dashboard | `dashboard/app.py` | Read-only Streamlit view of `requests`. |
| Eval | `eval/` | Golden-set runner (`run_eval.py`), judge, report, threshold sweep. |
| Ingest | `ingest/ingest.py` | Corpus → pgvector `kind='corpus'` (idempotent by chunk sha1). |

## Request flow (`POST /ask`)

1. `POST /ask {query, user_id?, namespace?}`; generate `request_id`; embed query.
2. **Cache lookup** — R1 nearest cache vector in namespace; if `similarity ≥ CACHE_SIM_THRESHOLD (0.92)` and `expires_at > now()` → log `route=cache, cost_usd=0`, return cached answer.
3. **Retrieval** — top-`k=5` corpus chunks (`retrieval_top_k`), `top_score` = cosine sim of best chunk.
4. **Route** — `decide(query, top_score, token_estimate)` → `small` (qwen3:4b-instruct) or `large` (qwen3:8b); threshold calibrated in `docs/routing.md`.
5. **Generate** — grounded at temp 0, seed 42, `top_p=0.9`, `top_k=40`, `think:false`.
6. **Fallback** — if routed `small` and `should_fallback(answer, top_score)` → regenerate with `large`, `fallback=true`.
7. **Cache write** — upsert new `cache_entries` row + `kind='cache'` vector.
8. **Log** — full row (tokens, cost from price table, latency split) to `requests`.

## Configuration

All knobs via env / `.env` — see `.env.example`. Defaults in `src/gateway/config.py`.

## Documented deviations from the design

Recorded in `docs/tradeoffs.md`:

- **Embeddings via Ollama**, not `sentence-transformers` (plan Task 0 ruling). `EMBED_MODEL=all-minilm` (Ollama's 384-dim MiniLM family) served from the local Ollama container — same model family the spec named, same stack as the LLMs, no extra Python dependency.
- **Vector store: one `vectors` table with a `kind` discriminator** (`corpus` / `cache`), not Qdrant + separate tables. Cache rows FK to `cache_entries(id)`.
- **HNSW index**, not IVFFlat — migration `0002` swaps the initial IVFFlat index for HNSW (`M=5, ef_construction=20`) on a small corpus.
- **Supabase is external** — compose runs Ollama + API + dashboard; the API reaches the cloud Postgres over the internet.
