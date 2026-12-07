# Design — RAG Cost & Latency Optimization Gateway (MVP)

## Intent

Portfolio project. A gateway in front of a RAG pipeline that measurably cuts LLM cost and p95 latency while holding answer quality. This design covers the **full MVP** of `docs/RAG Cost & Latency Optimization Gateway.md` (PRD draft v1.1): FastAPI service + semantic cache + cost-aware router with fallback + Supabase observability + Streamlit dashboard + golden eval harness, runnable end-to-end with real measured before/after numbers. Repo: `github.com/Kaakairil/RAG-Cost-Latency-Optimization-Gateway` (live, PRD committed `1ef9da7`).

Why full MVP: the owner chose it (2026-12-08) over a vertical slice B, to tell the complete cost/latency story — cache, routing, fallback, dashboard — which is the portfolio payoff.

## Goals / Non-goals

Goals (MVP, from PRD §2.1):
- G1 Reduce LLM cost vs baseline ≥ 40% on golden set.
- G2 Reduce p95 latency vs baseline ≥ 30%.
- G3 Hold answer quality ≥ 95% of baseline (LLM-as-judge 0–5).
- G4 100% of requests logged to Supabase.
- G5 `docker compose up` + `make eval` runs end-to-end, reproducible.

Non-goals (v1, from PRD §2.2): multi-tenant billing, trained router classifier (stretch only), fine-tuning, production auth/SSO, K8s/horizontal scaling, non-English eval set.

## Stack (decided with owner)

| Piece | Choice | Why |
|---|---|---|
| LLM | Ollama local — small `qwen3:4b`, large `qwen3:8b` | Free, offline, no API keys. 4b 2.5GB + 8b 5.2GB both fit owner's 16GB RAM |
| Embedding | sentence-transformers `all-MiniLM-L6-v2` (384-dim) | PRD-specified, lightweight, local. Doubles as cache query embedder |
| Vector store | pgvector in Supabase | Owner chose via MCP; Qdrant dropped (was only fallback). One `vectors` table, `kind` discriminator (`corpus`\|`cache`) |
| DB | Supabase cloud — project `tambobjvvmcgsxsujqtb` (ACTIVE_HEALTHY, Postgres 17) | Created by owner, MCP-connected, empty public schema ready for migrations |
| Cost model | LLM generation tokens × pinned published vendor prices (per-PRM §13.8) | Real methodology; execution itself free. Cache hits billed $0. Embedder = local infra, declared excluded in README |
| LLM client | raw httpx → Ollama `/api/chat` | `think:false`, `stream:false`; tokens from `prompt_eval_count`/`eval_count`; no tiktoken dep |
| Router | heuristic (PRD §13.6) + confidence fallback (PRD §13.7) | v1 scope; classifier is stretch |
| Dashboard | Streamlit reading Supabase | PRD §T4.4 |
| Orchestration | Docker Compose — api + ollama + dashboard; Supabase external | Supabase is a cloud project; api reaches it over internet |
| Judge | Ollama qwen3:8b, LLM-as-judge, fixed seed + top_p + top_k, temp 0 | Same free stack; determinism engineered (temp≠determinism on Ollama). Self-eval confound flagged in report |

Cloud-confirmed: `SUPABASE_DB_URL` uses `?sslmode=require` (pooler rejects non-TLS); dev + eval both run on this one cloud project with `namespace` separation (builder may split eval runs to a second project if free-tier row pressure — decision at build).

## Data Model (Supabase, via MCP migrations)

Per PRD §8 with builder-check adaptations:

- `public.requests` — PRD §8.1. Row per `/ask`.
- `public.cache_entries` — PRD §8.2, minus `embedding_ref` (single FK path instead).
- `public.cache_vectors` — PRD §8.4, `vector(384)`, one per cache entry via `entry_id → cache_entries(id)`, cascade delete.
- `public.corpus_vectors` — same shape holding ingested corpus chunks (builder's `kind`-discriminator decision: one `vectors` table with `kind`, or two tables — default one table).

Cache lookup (PRD §8.4 form): `cosine ≤>` with `CACHE_SIM_THRESHOLD` (default 0.92), TTL (`expires_at > now()`), namespace filter. IVFFlat index (PRD §8.4).

## Request flow

1. `POST /ask {query, user_id?, namespace?}`. uuid request_id; embed query.
2. Cache lookup (pgvector + threshold + TTL + namespace). Hit: log `route=cache`, `model=cache`, `cost_usd=0` → return cached answer.
3. Miss: retrieve top-k corpus chunks (pgvector cosine, `RETRIEVAL_TOP_K=5`).
4. Route: heuristic `decide(query, top_score, tokens)` → small (qwen3:4b) or large (qwen3:8b).
5. Generate (settings: `think:false`, temp 0, fixed seed+top_p+top_k).
6. Fallback: below `FALLBACK_CONFIDENCE_THRESHOLD` → regenerate with large; `fallback=true` logged.
7. Write cache entry (cache_entries row + vector; `hit_count++` on hit).
8. Log full row (tokens, cost from price table, latency split). Return answer + meta.

## Eval harness (PRD §9 / §5)

- `eval/golden_set.jsonl` — 50–100 Q&A pairs, references traceable to corpus chunks, difficulty labels, `paraphrase_of` links, **fixed documented order** (base before its paraphrases). ≥30% paraphrases, ≥30% complex.
- `make eval`: reset `kind='cache'` only (assert corpus count unchanged) → baseline (cache off, router forced large, no fallback) → write `eval_results/baseline.json` + `eval_runs` row → clear cache → optimized (cache+router+fallback) → write `optimized.json` + row → render `report.md` (PRD §16 template). No pre-warm; labeled "in-run population".
- Judge: qwen3:8b, strict one-line parseable 0–5, parse failures recorded not dropped; report snapshots judge prompt + model digest + raw outputs; judge timing excluded from p95.
- Timeouts: 120s/request, whole-run budget; rerun always re-resets.
- Baseline vs optimized use identical generation settings → delta not confounded.

## Repo layout

Existing: `docs/RAG Cost & Latency Optimization Gateway.md` (PRD). Planned (PRD §12, trimmed to MVP, Qdrant files removed):

```
docker-compose.yml, Makefile, pyproject.toml, .env.example, .mcp.json
.github/workflows/ci.yml
supabase/migrations/0001_init.sql
src/gateway/{main,config}.py
src/gateway/api/{routes_ask,routes_metrics,routes_admin}.py
src/gateway/cache/{embedder,store_pgvector,policy}.py
src/gateway/router/{heuristic,fallback}.py
src/gateway/rag/{retriever,generator,pipeline}.py
src/gateway/llm/{base,ollama_client,mock_client}.py
src/gateway/observability/{logger,cost,metrics}.py
src/gateway/db/{session,models}.py
dashboard/app.py
ingest/ingest.py
eval/{golden_set.jsonl,run_eval,judge,threshold_sweep,render_report}.py
data/chunks.jsonl
tests/{conftest,unit,integration}
docs/{architecture,cache,routing,supabase,tradeoffs}.md
eval_results/report.md
README.md
```

## Conventions

- Commits: single file per commit+push, identity `Wildan akmal <wildankhairillah1226@gmail.com>`, no Claude attribution (memory: [[rag-gateway-repo]], [[git-no-claude-attribution]]).
- Config via Pydantic settings; startup fails loudly on missing env (PRD §13.1).
- Unit tests never hit network (MockClient); integration gated on local Ollama + Supabase creds. CI hermetic = unit only.
- `make eval` is a local/dev op (30–90 min CPU), not a CI job.

## Builder-check resolutions

(2026-12-08, two fresh-reviewer passes; 1–11 builder-settled, 12 owner)

1. Sync SQLAlchemy (psycopg3, NullPool + `prepare_threshold=None`), FastAPI threadpool.
2. Raw httpx → Ollama `/api/chat`, `think:false`, `stream:false`, counts from `prompt_eval_count`/`eval_count`.
3. Supabase cloud confirmed (owner): URL `?sslmode=require`; dev + eval on `tambobjvvmcgsxsujqtb` with `namespace` separation.
4. Drop `embedding_ref`; `cache_vectors.entry_id → cache_entries(id)` (one vector per entry).
5. Cache reset deletes exactly `kind='cache'`; assert corpus rows unchanged after reset.
6. No pre-warm; report labels in-run population.
7. Determinism engineered (fixed seed + top_p + top_k + temp 0); judge snapshot; self-eval confound flagged.
8. `cost_usd` = LLM generation tokens only; price table pinned vendor price for qwen3 models, cited + timestamped (builder fetches, doesn't invent).
9. CI hermetic (unit only, MockClient); integration gated; `make eval` local.
10. Timings: 120s/request budget; judge excluded from reported p95.
11. Golden-set fixed order, base precedes paraphrase; references trace to chunks.
12. **Owner: corpus choice — COMBO A + D (approved 2026-12-08).** Main retrieval corpus = **FastAPI docs** (A, PRD default — real public corpus, MIT, dense reference+tutorial, credible "docs Q&A bot"). Plus **D: a small bespoke help-center subset (10–20 authored pages)** — golden set reference answers trace to these pages for a deterministic eval signal; A provides the realistic retrieval load. Golden set spans both, base-before-paraphrase order preserved.

## Sizing & scope note

Full MVP task breakdown lives in PRD §11 (~26.5 days estimate across 7 epics). This design covers all of it except the stretch items; build order follows PRD epics 0→6, with Router+Fallback included (they're MVP per §6.1).

## Approvals / status

- Owner approved: full MVP scope; stack (Ollama qwen3 4b/8b, pgvector-only, sentence-transformers, FastAPI, Streamlit, Docker Compose); Supabase cloud project `tambobjvvmcgsxsujqtb` via MCP; repo + identity; corpus combo A+D. PRD committed `1ef9da7`, design approved 2026-12-08.
- Builder-settled: 1–11 above; 12 also settled (combo A+D). All owner decisions now closed.
