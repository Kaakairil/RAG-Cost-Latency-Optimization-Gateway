# RAG Cost & Latency Optimization Gateway — MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the full-MVP gateway — FastAPI service with semantic cache, cost-aware router + fallback, Supabase logging/metrics, Streamlit dashboard, and a golden eval harness — over FastAPI docs + authored help-center corpus, using local free Ollama models, runnable via `docker compose up` + `make eval`.

**Architecture:** Sync FastAPI + SQLAlchemy (psycopg3) service in front of Ollama. Query embedding (Ollama `/api/embed`, `all-minilm-l6-v2`, 384-dim — no torch in the API) hits a pgvector semantic cache in Supabase; on miss it retrieves top-k corpus vectors (also pgvector), routes to small (qwen3:4b) / large (qwen3:8b) via heuristic, with confidence fallback to large. Every `/ask` writes a row to Supabase `requests`; cost = measured tokens × pinned vendor prices. Eval runs baseline vs optimized, judged by the same local LLM.

**Tech Stack:** Python 3.11, FastAPI, SQLAlchemy 2 sync, psycopg3, pydantic-settings, pgvector SQLAlchemy `Vector`, Ollama (qwen3:4b/8b + `all-minilm-l6-v2` embeddings via raw httpx), Streamlit, Docker Compose, pytest. **No torch / sentence-transformers dependency** — embeddings come from the Ollama container.

**Spec:** `docs/superpowers/specs/2026-12-08-option-b-design.md` (approved design; PRD `docs/RAG Cost & Latency Optimization Gateway.md` is source detail).

> **Deviation from design:** design's Embedder = sentence-transformers module (PRD §13.4). Plan moved embeddings to Ollama `/api/embed` (`all-minilm-l6-v2`) — owner approved ("ok do that"). Rationale: drops the ~2GB torch runtime from the API image, one less heavy dependency, same 384-dim model PRD named, runs in the same Ollama container. Record this in `docs/architecture.md` + `docs/tradeoffs.md` at Task 15.

## Global Constraints

- Sync SQLAlchemy + psycopg3. Supabase URLs get `?sslmode=require`. `SUPABASE_POOL_MODE=transaction` → `poolclass=NullPool` + `connect_args={"prepare_threshold": None}` + `pool_pre_ping=True`.
- Config via pydantic-settings from env; **startup fails loudly on missing `SUPABASE_DB_URL`**. `.env.example` ships.
- Ollama calls: raw httpx — `POST {OLLAMA_URL}/api/chat` (`stream:false`, `options: {temperature: 0, seed: 42, top_p: 0.9, top_k: 40}`, `think:false`) for generation; `POST {OLLAMA_URL}/api/embed` (`model: all-minilm-l6-v2`) for embeddings. Tokens from `prompt_eval_count`/`eval_count` (chat) / `prompt_eval_count`. Embedder sets `EMBED_MODEL=all-minilm-l6-v2`, 384-dim, normalized.
- `cost_usd` = (input×price_in + output×price_out)/1M for **generation** tokens only; cache hits = $0. Price table = pinned vendor prices for gpt-4o-mini, gpt-4o; **qwen3:8b / qwen3:4b prices TO BE FETCHED at build from a cited source (Alibaba DashScope)** — do not invent; record the source in `cost.py` comment + README.
- Determinism: judge + generator temp 0 + seed 42 + top_p/top_k fixed. Judge strict one-line 0–5, parse failures recorded not dropped.
- Cache reset deletes exactly `kind='cache'`; assert corpus count unchanged after reset.
- CI hermetic: unit tests only (MockClient). `make eval` local, not CI.
- Requests timeout: 120s. Judge refuses single-row reporting: cache hits $0, judge excluded from p95.

## Review Focus

1. Query shorter than any corpus chunk — retrieve still returns top-k and routes via `min(retrieval_top_k, len)` without crashing.
2. Duplicate exact query pattern — second identical query within TTL returns `cache_hit=True`, `cost_usd=0`, `latency_ms < 200ms`.
3. Paraphrase above threshold → hit; below threshold → miss → generate.
4. Expired cache entry (TTL passed) → miss, logged with `model=large` (not cache).
5. `namespace` isolation — questions in different namespaces never cross-hit even if semantically identical.
6. Low-confidence small answer (below `FALLBACK_CONFIDENCE_THRESHOLD`) → escalates to large, `fallback=true` logged.
7. Ollama down at runtime → `/ask` returns 503, request still logged (logger can't be skipped on failure).
8. Malformed judge output (unparseable) → recorded as parse failure, run continues, mean excludes it but count shown.
9. Baseline vs optimized identical generation settings — only cache/router/fallback differ (eval delta not confounded).

## Task 0: Repo bootstrap

**Files:**
- Create: `pyproject.toml`, `.env.example`, `.gitignore`, `Makefile`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`
- Modify: none

**Interfaces:**
- Consumes: nothing (existing empty repo + PRD committed).
- Produces: build/lint/test entrypoints (`make lint`, `make test`, `make eval`, `make up`); dependency set; Docker network `rag-gateway` with `api` / `dashboard` / `ollama`; CI gate (lint + unit).

- [ ] **Step 1: Write `pyproject.toml`** — `[project]` name `rag-opt-gateway`, requires-python `>=3.11`; deps: `fastapi`, `uvicorn[standard]`, `pydantic-settings`, `sqlalchemy>=2`, `psycopg[binary]`, `pgvector`, `httpx`, `streamlit`, `pandas`; dev: `pytest`, `pytest-cov`, `ruff`, `pytest` marker config `integration` (deselect by default). Ruff select line-length 100. **No sentence-transformers/torch** — embeddings via Ollama.
- [ ] **Step 2: Write `.env.example`** — keys: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_DB_URL` (transaction-pooler example), `SUPABASE_POOL_MODE=transaction`, `OLLAMA_URL=http://ollama:11434`, `EMBED_MODEL=all-minilm-l6-v2`, `LLM_SMALL_MODEL=qwen3:4b`, `LLM_LARGE_MODEL=qwen3:8b`, `CACHE_SIM_THRESHOLD=0.92`, `CACHE_TTL_SECONDS=86400`, `RETRIEVAL_TOP_K=5`, `ROUTER_MAX_TOKENS_SMALL=40`, `ROUTER_MIN_RETRIEVAL_SCORE=0.75`, `FALLBACK_CONFIDENCE_THRESHOLD=0.6`, `EVAL_JUDGE_MODEL=qwen3:8b`, `EVAL_NAMESPACE=eval`.
- [ ] **Step 3: Write `.gitignore`** — `.env`, `__pycache__/`, `.pytest_cache/`, `data/chunks.jsonl`, `eval_results/*.json`, `eval_results/report.md`.
- [ ] **Step 4: Write `Makefile`** — `up` (`docker compose up -d`), `down`, `logs`, `lint` (`ruff check src tests`), `test` (`pytest -m "not integration"`), `test-all` (`pytest`), `eval` (`python eval/run_eval.py`), `migrate` (`python -c` running `supabase/migrations/0001_init.sql` via psycopg — placeholder, wired in Task 2).
- [ ] **Step 5: Write `Dockerfile`** (single-stage python:3.11-slim, pip install ., CMD uvicorn) and `docker-compose.yml` — services `api` (build ., env_file .env, port 8000, depends_on ollama healthy), `ollama` (image ollama/ollama, volume for models, port 11434, **entrypoint pulls `qwen3:4b`, `qwen3:8b`, `all-minilm-l6-v2` on start**), `dashboard` (streamlit 8501, depends_on api). Supabase is external (no service).
- [ ] **Step 6: Write `.github/workflows/ci.yml`** — on push/PR: `make lint` + `make test`.
- [ ] **Step 7: Run `make lint`** — expected: ruff clean on the (empty) tree.
- [ ] **Step 8: Commit** (single file: `pyproject.toml`) — `git add pyproject.toml && git commit -m "build: add pyproject.toml with mvp dependencies"` — then same single-file commit+push pattern per subsequent file (Task steps cite the file name; executor commits each file/change individually per workflow).

## Task 1: Config loader

**Files:**
- Create: `src/gateway/__init__.py`, `src/gateway/config.py`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `gateway.config.settings` singleton (module import) with fields per `.env.example` + `EVAL_JUDGE_MODEL`, `EVAL_NAMESPACE`. Validation: `cache_sim_threshold` 0–1, `cache_ttl_seconds` > 0.

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_config.py
def test_defaults_when_env_partial(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    from gateway.config import settings
    assert settings.llm_small_model == "qwen3:4b"
    assert settings.cache_sim_threshold == 0.92

def test_invalid_threshold_fails(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")
    monkeypatch.setenv("CACHE_SIM_THRESHOLD", "1.5")
    import pytest; from gateway.config import Settings
    with pytest.raises(Exception):
        Settings()
```

- [ ] **Step 2: Run tests** — expect FAIL (`gateway` not importable).
- [ ] **Step 3: Implement `src/gateway/config.py`** — pydantic-settings `Settings`, `model_config = SettingsConfigDict(env_file=".env", extra="ignore")`, defaults per `.env.example`; `settings = Settings()` at module bottom; `@field_validator` clamps/validates threshold in [0,1]. `src/gateway/__init__.py` empty (package marker). Produce the three named fields.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** — single file `src/gateway/config.py`.

## Task 2: Supabase schema via MCP migrations

**Files:**
- Create: `supabase/migrations/0001_init.sql`
- Modify: none

**Interfaces:**
- Consumes: nothing.
- Produces: SQL DDL matching the ORM in Task 4: `public.requests`, `public.cache_entries`, `public.vectors` (single table, `kind` text `corpus`|`cache`), IVFFlat vector(384) index on `vectors.embedding`, FKs (`cache_entries`→`vectors`), indexes, RLS left off (service-role).

- [ ] **Step 1: Write `supabase/migrations/0001_init.sql`** — exact DDL from design §Data Model: `create extension if not exists vector;` then tables. `vectors(id uuid pk default gen_random_uuid(), kind text not null, chunk_text text not null, metadata jsonb not null default '{}', embedding vector(384) not null, entry_id uuid, namespace text not null default 'default', created_at timestamptz default now(), ...)` with `check (kind in ('corpus','cache'))`; `cache_entries(id, query, answer, namespace, created_at, expires_at, hit_count)`; `requests(...)` per PRD §8.1 (`route check in ('cache','small','large')`). IVFFlat `using ivfflat (embedding vector_cosine_ops) with (lists = 100)` on `vectors(kind)` partial? Use simple ivfflat + composite `(kind)` index separate. Keep it one file; executor applies via Supabase MCP SQL editor at build (tool) — migration file is the committed source of truth.
- [ ] **Step 2: Apply migration via Supabase MCP** — run the DDL against `tambobjvvmcgsxsujqtb`. Verify: `list_tables` shows `requests`, `cache_entries`, `vectors`, extension `vector` present.
- [ ] **Step 3: Commit** — single file `supabase/migrations/0001_init.sql`.

## Task 3: Embedder module (Ollama `/api/embed`)

**Files:**
- Create: `src/gateway/cache/embedder.py`
- Test: `tests/unit/test_embedder.py`

**Interfaces:**
- Consumes: `settings` (`OLLAMA_URL`, `EMBED_MODEL`).
- Produces: `embed(text: str) -> list[float]` (384 floats, L2-normalized), `embed_batch(texts: list[str]) -> list[list[float]]`. Implemented as httpx POST to `{OLLAMA_URL}/api/embed` `{"model": EMBED_MODEL, "input": texts}`; returns `response["embeddings"]`, normalized; raises `EmbedError` on non-200. **No torch/sentence-transformers.**

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_embedder.py
def test_embed_batch_normalized(monkeypatch):
    monkeypatch.setattr("gateway.cache.embedder._httpx_post", fake  # returns 2 vectors)
    ...
    for v in embed_batch(["a", "b"]):
        assert len(v) == 384 and abs(sum(x*x for x in v) - 1.0) < 1e-3

def test_embed_non_200_raises(monkeypatch):
    # fake post returns 500 → pytest.raises(EmbedError)
```

- [ ] **Step 2: Run** — expect FAIL (`gateway.cache.embedder` missing).
- [ ] **Step 3: Implement `embedder.py`** — httpx client (reuse `gateway.llm` httpx pattern), normalize each vector, batch input. Cache client per call to avoid pooling issues.
- [ ] **Step 4: Run `pytest -m integration tests/unit/test_embedder.py`** — expect PASS once Ollama runs `all-minilm-l6-v2` (verify model present: `ollama list`).
- [ ] **Step 5: Commit** — single file `src/gateway/cache/embedder.py`.

## Task 4: ORM models + session

**Files:**
- Create: `src/gateway/db/__init__.py`, `src/gateway/db/session.py`, `src/gateway/db/models.py`
- Test: `tests/unit/test_session.py`

**Interfaces:**
- Consumes: `gateway.config.settings`.
- Produces: `Base` (DeclarativeBase), `Request`, `CacheEntry`, `Vector` ORM classes (table names `requests`, `cache_entries`, `vectors`; columns per migration Task 2); `engine` + `SessionLocal` (NullPool/pool_pre_ping per mode); `get_db()` FastAPI dependency generator.

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_session.py
def test_engine_creates_nullpool_for_transaction_mode(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    from gateway.db.session import make_engine
    from sqlalchemy.pool import NullPool
    from gateway.db import models
    e = make_engine()
    assert isinstance(e.pool, NullPool)
```

- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement `models.py`** (SQLAlchemy 2 Mapped/mapped_column, `Mapped[uuid.UUID]` mapped to `UUID(as_uuid=True)`, `Vector(384)`, `Numeric(10,6)` etc.), `session.py` (`make_engine()` per design; `week` decision none needed — direct engine + NullPool paths).
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** — single file `src/gateway/db/session.py`.

## Task 5: LLM client abstraction

**Files:**
- Create: `src/gateway/llm/__init__.py`, `src/gateway/llm/base.py`, `src/gateway/llm/ollama_client.py`, `src/gateway/llm/mock_client.py`
- Test: `tests/unit/test_llm.py`

**Interfaces:**
- Consumes: `gateway.config.settings` (`OLLAMA_URL`, `LLM_SMALL_MODEL`, `LLM_LARGE_MODEL`).
- Produces: `LLMOutput(text: str, input_tokens: int, output_tokens: int)`, `Protocol LLMClient.generate(prompt: str, context: str, model: str, temperature: float = 0.0, seed: int = 42, top_p: float = 0.9, top_k: int = 40) -> LLMOutput`; `OllamaClient` (raw httpx `POST OLLAMA_URL/api/chat`, system+user messages, counts from `prompt_eval_count`/`eval_count`); `MockClient` (no network, echoes `[mock:{model}]`, deterministic token counts).

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_llm.py
def test_mock_client_returns_expected():
    c = MockClient()
    out = c.generate("q", "ctx", "qwen3:4b")
    assert out.text.startswith("[mock:qwen3:4b]")
    assert out.input_tokens == 10 and out.output_tokens == 20

def test_ollama_client_payload(monkeypatch):
    import httpx, gateway.llm.ollama_client as oc
    captured = {}
    def fake_post(self, *a, **kw): captured.update(kw); return FakeResp(...)  # trainer implements minimal stub
    monkeypatch.setattr(httpx.Client, "post", fake_post)
    OllamaClient().generate("q", "ctx", "qwen3:8b")
    body = captured["json"]
    assert body["model"] == "qwen3:8b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 42
```

- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement `base.py`** (dataclass + Protocol), `mock_client.py`, `ollama_client.py` (httpx.Client, POST `/api/chat`, parse `message.content`, `prompt_eval_count`, `eval_count`; raise `LLMError` on non-200).
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** — single file `src/gateway/llm/ollama_client.py`.

## Task 6: Cost model

**Files:**
- Create: `src/gateway/observability/__init__.py`, `src/gateway/observability/cost.py`
- Test: `tests/unit/test_cost.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `PRICES: dict[str, tuple[float, float]]` (per 1M: (input, output)) keyed `"gpt-4o-mini"`, `"gpt-4o"`, `"qwen3:4b"`, `"qwen3:8b"` — **last two fetched from cited source at build, timestamped comment**; `compute_cost(model: str, input_tokens: int, output_tokens: int) -> float` (0.0 if model not in PRICES).

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_cost.py
def test_compute_cost_gpt4o_mini():
    assert compute_cost("gpt-4o-mini", 1000, 0) == pytest.approx(0.00015, rel=1e-3)
def test_unknown_model_zero():
    assert compute_cost("nope", 5, 5) == 0.0
```

- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** — `PRICES` + `compute_cost` per PRD §13.8. **Build-time: fetch qwen3 price via web search, cite source URL + date in module docstring; if unfindable, leave `0.0` entries and mark `# TODO(owner): vendor list price` in README tradeoffs**.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** — single file `src/gateway/observability/cost.py`.

## Task 7: Semantic cache store (pgvector)

**Files:**
- Create: `src/gateway/cache/__init__.py`, `src/gateway/cache/store_pgvector.py`, `src/gateway/cache/policy.py`
- Test: `tests/unit/test_cache.py` (unit, mocked DB) + `tests/integration/test_cache_integration.py` (real Supabase, gated)

**Interfaces:**
- Consumes: `embed` (Ollama, 384-dim), `Vector`, `CacheEntry`, `Request` models, `settings`, `Session` from `get_db`.
- Produces: `CachePolicy.cls_` names — `CACHE_KIND = "cache"`; `CacheStore.similarity(query_vec, ns, db, thresh) -> CacheEntry | None` (per design §cache lookup); `CacheStore.upsert_from_generation(...)`; `CacheStore.hit(entry, db)` (increment `hit_count`); `CacheStore.purge_kind("cache", db) -> int` (delete `vectors where kind='cache'`); `CacheStore.count_kind("corpus", db) -> int`.

- [ ] **Step 1: Write failing unit tests** — use SQLite in-memory + create tables (embedding stored as plain Float? — SQLite lacks vector type; guard: skip pgvector column requirement → test only the policy/threshold logic against a fake store; keep pgvector happy via `integration`). Tests: `similarity` computes hit when score >= thresh; miss below; expired entry miss (mock `expires_at`); namespace isolation.
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** — SQL query per design (ready SQL), threshold/TTL/namespace filter, `purge_kind` + `count_kind`.
- [ ] **Step 4: Run integration** — needs real Supabase + vector extension; gated `-m integration`, run once locally to verify.
- [ ] **Step 5: Commit** — single file `src/gateway/cache/store_pgvector.py`.

## Task 8: Retriever + generator (baseline RAG)

**Files:**
- Create: `src/gateway/rag/__init__.py`, `src/gateway/rag/retriever.py`, `src/gateway/rag/generator.py`, `src/gateway/rag/pipeline.py`
- Test: `tests/unit/test_retriever.py`, `tests/integration/test_rag_integration.py`

**Interfaces:**
- Consumes: `embed` (Ollama, 384-dim), `Vector` (kind='corpus'), `LLMClient`, `settings`.
- Produces: `retrieve(query_embedding, db, k=5, ns="default") -> (list[str], float)` (top chunk texts + top score); `generate(llm, prompt, context, model) -> LLMOutput`; `baseline_ask(...)` convenience covering ingest-loop?

- [ ] **Step 1: Write failing unit tests** — `retrieve` returns top-k texts from fake store; `generator.generate` calls `llm.generate` with composed context prompt; `pipeline.ask` orchestrates model default = large.
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** — retriever SQL `select chunk_text, 1-(embedding<=>:q) as sim from vectors where kind='corpus' and namespace=:ns order by sim desc limit :k`; generator prompt `f"Answer the question using ONLY the context.\nContext:\n{context}\n\nQuestion: {prompt}\nAnswer:"`.
- [ ] **Step 4: Run integration** — real Supabase + Ollama, gated.
- [ ] **Step 5: Commit** — single file `src/gateway/rag/pipeline.py`.

## Task 9: Heuristic router + fallback

**Files:**
- Create: `src/gateway/router/__init__.py`, `src/gateway/router/heuristic.py`, `src/gateway/router/fallback.py`
- Test: `tests/unit/test_router.py`

**Interfaces:**
- Consumes: `settings` (`ROUTER_*`, `FALLBACK_CONFIDENCE_THRESHOLD`).
- Produces: `RouteDecision(route, reason)`; `decide(query, retrieval_top_score, query_tokens) -> RouteDecision` (weak_retrieval → large; long_query → large; complex_hint → large; else small); `confidence(answer, retrieval_top_score) -> float`; `should_fallback(conf, threshold) -> bool`.

- [ ] **Step 1: Write failing tests** — decide: weak retrieval `0.6` → large; long query `50` tokens → large; `"compare A vs B"` → large; `"hello"` + high score + short → small. confidence: empty/short answer → 0.2; contains "I don't know"/"cannot find" → 0.3; else `min(1, 0.5 + 0.5*top_score)`. fallback decision boundary at threshold 0.6.
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** — per PRD §13.6/13.7 verbatim constants: `COMPLEX_HINTS = ("compare","versus","vs","why","difference","explain step by step")`, regex `\b(i don'?t know|not sure|cannot find)\b`.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** — single file `src/gateway/router/heuristic.py`.

## Task 10: Full request flow in `routes_ask.py` + request logger

**Files:**
- Create: `src/gateway/api/__init__.py`, `src/gateway/api/routes_ask.py`, `src/gateway/observability/logger.py`
- Test: `tests/integration/test_ask_flow.py` (gated) + `tests/unit/test_routes_ask.py` (DB mocked)

**Interfaces:**
- Consumes: everything above (cache store, retrieve, decide, confidence, compute_cost, models).
- Produces: `POST /ask` (flow per design §Request flow: cache lookup → hit return cached + log; miss → retrieve → route → generate → fallback → write cache → log → respond). Meta keys exactly: `request_id, route, model, cache_hit, cache_similarity, fallback, cost_usd, latency_ms, retrieval_ms, generation_ms`. Logger writes a `Request` row on every request incl. failure (503 path).

- [ ] **Step 1: Write failing unit test** — with mocked DB + MockClient: request → small model when simple; fallback when low confidence; cache hit path returns cached answer, cost 0. (Mock store/DB so no network.)
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement `routes_ask.py`** — sync `def ask(...)` per PRD §13.9 shape; `logger.log_request(db, **fields)`; ensure 503 on LLMError still logs + raises.
- [ ] **Step 4: Run integration `test_ask_flow.py`** — real stack; verify a second identical query hits cache.
- [ ] **Step 5: Commit** — single file `src/gateway/api/routes_ask.py`.

## Task 11: `/health`, `/metrics`, `/admin/cache` routes

**Files:**
- Create: `src/gateway/main.py`, `src/gateway/api/routes_metrics.py`, `src/gateway/api/routes_admin.py`
- Test: `tests/integration/test_api.py` (gated) + unit where cheap

**Interfaces:**
- Consumes: `engine`, models.
- Produces: `GET /health` → `{status, db, llm}`; `GET /metrics?window=1h` → dict per PRD §10 (`requests, cache_hit_rate, cost_usd, p50_latency_ms, p95_latency_ms, model_distribution`); `POST /admin/cache/invalidate {namespace}` → 204 clear cache kind for ns; `app` FastAPI instance with routers mounted; `main.py` assembles.

- [ ] **Step 1: Write failing test** — unit: `window_metrics` SQL returns expected keys when DB mocked.
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** — metrics via SQL aggregate (PRD §13.14), p50/p95 via `percentile_cont`; admin invalidate stub wired to `purge_kind`; `main.py` mounts routers + `/health`.
- [ ] **Step 4: Run integration** — real stack; `/health` healthy.
- [ ] **Step 5: Commit** — single file `src/gateway/main.py`.

## Task 12: Ingest script (FastAPI docs + authored help pages)

**Files:**
- Create: `ingest/ingest.py`
- Test: `tests/integration/test_ingest.py` (gated) + inline asserts in script

**Interfaces:**
- Consumes: `embed_batch`, `Vector` (kind='corpus'), session.
- Produces: `ingest.run(source: str = "fastapi" | "authored", namespace="default")` — idempotent (skips chunk if embedding for its hash exists); writes `data/chunks.jsonl`; produces `Vector` rows (embedding chunk). Authored pages live at `data/authored/` (markdown files, 10–20) as golden-traceable corpus.

- [ ] **Step 1: Write failing test** — authored page loaded into corpus rows.
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement `ingest.py`** — fetch FastAPI docs subset (https://fastapi.tiangolo.com/llms.txt or scrape a fixed list of pages) → markdown → chunk ~500 tokens (split on headings) → embed_batch (Ollama `/api/embed`) → insert Vector(kind='corpus'...). `data/authored/*.md` seeded in this task. Idempotency via `metadata.json` hash.
- [ ] **Step 4: Run integration** — real Supabase; assert `count_kind('corpus')` > 0 after ingest.
- [ ] **Step 5: Commit** — single file `ingest/ingest.py`.

## Task 13: Golden set + eval runner + judge + report

**Files:**
- Create: `eval/golden_set.jsonl`, `eval/run_eval.py`, `eval/judge.py`, `eval/render_report.py`
- Test: `tests/integration/test_eval_smoke.py` (gated)

**Interfaces:**
- Consumes: `/ask` client (or `pipeline.ask`), `CacheStore.purge_kind`, `settings.EVAL_NAMESPACE`, judge LLM.
- Produces: `eval/golden_set.jsonl` (≥50 lines: id, query, reference_answer, difficulty simple|complex, paraphrase_of|null; fixed order, base-before-paraphrase, refs trace to authored/FastAPI chunks); `eval/run_eval.py` (arg `--label baseline|optimized`; reset cache-only; run each q with settings swap; measure cost/latency/quality; write `eval_results/{label}.json` + `eval_runs` row); `eval/judge.py` (qwen3:8b temp0, strict `\d` parse, failures recorded); `eval/render_report.py` (PRD §16 table from two jsons + judge snapshot).

- [ ] **Step 1: Write golden set** — ≥50 Qs: ~30% paraphrases of base (paraphrase_of), ~40% simple, ~30% complex, refs pinned to chunks. Fixed order.
- [ ] **Step 2: Write failing test** — judge parses `"5"` line; run_eval writes baseline.json with keys `{cost, p50, p95, mean_quality, cache_hit_rate}`.
- [ ] **Step 3: Run** — expect FAIL.
- [ ] **Step 4: Implement `run_eval.py` + `judge.py` + `render_report.py`** — settings: baseline (`cache_enabled=False, force_large=True, fallback=False`), optimized (defaults). Timeouts: 120s/req, whole-run budget arg. Label output `eval_runs`.
- [ ] **Step 5: Run integration smoke `make eval` on a 5–10q subset** — expect report renders.
- [ ] **Step 6: Commit** — single file `eval/run_eval.py`.

## Task 14: Streamlit dashboard

**Files:**
- Create: `dashboard/app.py`
- Test: none (manual; dashboard is read-only)

**Interfaces:**
- Consumes: `engine`/SQL (reads `requests`).
- Produces: Streamlit page: cost over time, p50/p95 (from `requests` latency), cache hit rate, model distribution, recent requests table. Refresh button.

- [ ] **Step 1: Implement `dashboard/app.py`** — pandas reads from `requests` via SQLAlchemy, `st.line_chart` etc.
- [ ] **Step 2: Run** — `streamlit run dashboard/app.py` against real Supabase; visual confirm.
- [ ] **Step 3: Commit** — single file `dashboard/app.py`.

## Task 15: Threshold calibration + docs/README

**Files:**
- Create: `docs/architecture.md`, `docs/cache.md`, `docs/routing.md`, `docs/supabase.md`, `docs/tradeoffs.md`, `README.md`, `eval/threshold_sweep.py`
- Modify: `pyproject.toml` (maybe)

**Interfaces:**
- Consumes: eval runner, cache store.
- Produces: `eval/threshold_sweep.py` (run golden paraphrases at thresholds 0.85–0.98, report hit-rate vs false-positive); docs + README with measured results table (PRD §16), tradeoffs, honest claim "evaluated at published vendor prices; actual Ollama spend $0", limitations incl. self-eval confound + judge==generator.

- [ ] **Step 1: Implement `threshold_sweep.py`** — reuse golden set, sweep, emit `eval_results/sweep.json`.
- [ ] **Step 2: Run sweep** (local) — pick operating point, record in `docs/cache.md`.
- [ ] **Step 3: Write `README.md` + `docs/*.md`** — quickstart (`docker compose up`, `make eval`), architecture diagram (design §Request flow), results table, tradeoffs, limitations, future work.
- [ ] **Step 4: Full `make eval`** — produce real report; verify G1 (cost≥40%), G2 (p95≥30%), G3 (quality≥95%). If below target, adjust router/cache params (still honest report).
- [ ] **Step 5: Commit** — single file per doc/README; threshold_sweep.py file.

## Task 16: Final review gate

**Files:** (review only)
- Modify: none

**Interfaces:** consumes all tasks.

- [ ] **Step 1: Run `make lint` + `make test`** — green.
- [ ] **Step 2: Run `docker compose up`** — `/health` ok; `/ask` roundtrip.
- [ ] **Step 3: Run `make eval`** full — report exists, numbers recorded, eval_runs rows present, README updated to final.
- [ ] **Step 4: Whole-branch review** (fresh reviewer subagent on most capable model) — check plan coverage, no skipped requirements, commit hygiene (one-file commits, no Claude attribution).
- [ ] **Step 5: Final commit/push** — push all remaining commits to origin/main.

## Execution Handoff

Plan complete and saved. Owner to review; then choose execution method (subagent-driven vs native) per their call.
