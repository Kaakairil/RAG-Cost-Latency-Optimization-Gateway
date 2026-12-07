# PRD.md — RAG Cost & Latency Optimization Gateway (Supabase-backed)

> **Status:** Draft v1.1
> **Owner:** <your name>
> **Last updated:** <date>
> **Repo:** `rag-opt-gateway`
> **Database:** Supabase (managed PostgreSQL)
> **Vector store:** Qdrant (self-hosted via Docker) + `pgvector` (optional fallback)

---

## 1. Overview

### 1.1 Problem Statement

A naive RAG service sends every user query to a large LLM. As traffic grows, two things break:

1. **Cost** scales linearly with request volume — the same common question is paid for hundreds of times.
2. **Latency** is dominated by large-model generation — p95 latency makes the product feel slow.

Without an optimization layer, a RAG product is not affordable at scale.

### 1.2 Solution

Build a **gateway** in front of the RAG pipeline with three pillars:

1. **Semantic caching** — serve answers for queries whose embeddings are similar to a previously answered query.
2. **Cost-aware routing** — send simple queries to a small/cheap model, hard queries to a large/expensive model, with fallback.
3. **Per-request cost & latency tracking** — log every request to Supabase and expose a dashboard.

### 1.3 One-Line Pitch (for README)

> A drop-in gateway for RAG services that adds semantic caching, cost-aware model routing, and per-request cost/latency observability — backed by Supabase — reducing LLM cost and p95 latency while maintaining answer quality.

---

## 2. Goals & Non-Goals

### 2.1 Goals

| # | Goal | Measure |
|---|------|---------|
| G1 | Reduce LLM cost vs baseline | ≥ 40% cost reduction on golden set |
| G2 | Reduce p95 latency vs baseline | ≥ 30% reduction |
| G3 | Maintain answer quality | ≥ 95% of baseline quality score |
| G4 | Per-request visibility | 100% requests logged to Supabase |
| G5 | Reproducible | `docker compose up` + `make eval` works end-to-end |

### 2.2 Non-Goals (v1)

- Multi-tenant billing and invoicing.
- Trained router classifier (stretch only).
- Fine-tuning any model.
- Production-grade auth/SSO.
- Kubernetes / horizontal scaling.
- Non-English eval set.

---

## 3. Target Users & Use Cases

| Persona | Need |
|---|---|
| **ML/Backend engineer** | Cut RAG cost/latency without rewriting the pipeline |
| **Reviewer / recruiter** | Measurable before/after numbers + clean architecture |
| **Future maintainer** | Reproducible eval, tests, docs |

**Primary use case:** a documentation Q&A bot over a public corpus (e.g., FastAPI docs, a product help center) receiving repetitive questions plus a long tail of unique ones.

---

## 4. Success Metrics

Computed on the **golden evaluation set** (§9) and recorded in README.

| Metric | Definition | Baseline | Target |
|---|---|---|---|
| `cost_per_1k_requests` | sum(token × price) / requests × 1000 | measured | −40% |
| `p50_latency_ms` | median end-to-end latency | measured | −25% |
| `p95_latency_ms` | 95th percentile | measured | −30% |
| `cache_hit_rate` | hits / total | 0% | 25–50% |
| `cache_false_positive_rate` | wrong cached answers / hits | n/a | < 5% |
| `router_fallback_rate` | small→large escalations | n/a | < 20% |
| `quality_score` | mean LLM-as-judge (0–5) | baseline | ≥ 95% of baseline |

> Report **actual** measured numbers, even if below target. Honesty about trade-offs scores better than inflated claims.

---

## 5. User Stories

- **US1** — As a user, a semantically identical question returns in < 200 ms with no LLM call.
- **US2** — As a user, simple questions answer via a small model quickly; hard ones via a large model.
- **US3** — As an engineer, I see per request: model, tokens, cost, latency, cache status.
- **US4** — As an engineer, one command reproduces the before/after eval.
- **US5** — As an engineer, low-confidence small-model answers auto-escalate to the large model.

---

## 6. Scope

### 6.1 MVP (must ship)

- FastAPI service: `/ask`, `/health`, `/metrics`.
- Baseline RAG (retrieval + generation) as reference.
- Semantic cache: embedding + vector store + similarity threshold + TTL.
- Router: heuristic + fallback.
- Supabase for request logs, cache metadata, eval runs, metrics aggregation.
- Streamlit dashboard (reads from Supabase).
- Golden eval set (≥ 50 questions) + eval script.
- Docker Compose, pytest, GitHub Actions CI, README with results.

### 6.2 Stretch

- Trained router classifier.
- Grafana dashboard via Supabase Postgres datasource.
- Multi-tenant cache namespacing (with RLS).
- OpenTelemetry tracing.
- Cache invalidation API.
- A/B quality harness.
- `pgvector` inside Supabase as an alternative to Qdrant for the semantic cache.

---

## 7. Architecture

### 7.1 High-Level Concept

```
User → /ask → [ Semantic Cache ] --hit--> return cached answer
                    |
                   miss
                    ↓
            [ Router: simple? ]
                /          \
          small model    large model
                \          /
             [ answer ] → [ Supabase logger ] → dashboard
                    ↑
             [ retriever ] (Qdrant over corpus)
```

### 7.2 Component View

| Component | Responsibility | Tech |
|---|---|---|
| **API layer** | Endpoints, validation, request IDs | FastAPI + Pydantic |
| **Cache** | Embed + similarity search + TTL | Qdrant (vectors) + Supabase (metadata), or `pgvector` inside Supabase |
| **Embedder** | Text → vectors | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Router** | Small vs large | Heuristic module (v1) → classifier (stretch) |
| **Retriever** | Top-k chunks | Qdrant / FAISS |
| **Generator** | LLM call | Provider abstraction (`small`, `large`) |
| **Fallback** | Escalate small→large | Confidence heuristic |
| **Logger** | Per-request rows | Supabase (PostgreSQL) |
| **Metrics** | Aggregate stats | SQL views on Supabase |
| **Dashboard** | Visualize | Streamlit |
| **Eval harness** | Golden set run + report | Python + LLM-as-judge |

### 7.3 Request Flow

1. `POST /ask {query, user_id?, namespace?}`.
2. Generate `request_id` (UUID).
3. Embed query.
4. **Cache lookup** in Qdrant (or `pgvector`): top-1 similarity.
   - If `similarity ≥ THRESHOLD` AND `age < TTL` AND namespace matches → return cached answer, log `cache_hit=true`, `model="cache"`.
5. **Retrieve** top-k chunks.
6. **Route** → `small` or `large`.
7. **Generate**.
8. **Fallback check** → escalate to large if low confidence.
9. **Write cache** (Supabase metadata + Qdrant vector).
10. **Log** to Supabase `requests` table.
11. Return answer + metadata.

### 7.4 Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `CACHE_SIM_THRESHOLD` | `0.92` | Cosine similarity cutoff |
| `CACHE_TTL_SECONDS` | `86400` | Cache entry lifetime |
| `CACHE_TOP_K` | `1` | Neighbors |
| `ROUTER_MAX_TOKENS_SMALL` | `40` | Query length cutoff |
| `ROUTER_MIN_RETRIEVAL_SCORE` | `0.75` | Below → hard → large |
| `FALLBACK_CONFIDENCE_THRESHOLD` | `0.6` | Below → escalate |
| `LLM_SMALL_MODEL` | `gpt-4o-mini` | Small model id |
| `LLM_LARGE_MODEL` | `gpt-4o` | Large model id |
| `RETRIEVAL_TOP_K` | `5` | Chunks per query |
| `SUPABASE_URL` | — | `https://<ref>.supabase.co` |
| `SUPABASE_SERVICE_ROLE_KEY` | — | Server-side key (bypasses RLS) |
| `SUPABASE_DB_URL` | — | SQLAlchemy connection string (§8.4) |
| `SUPABASE_POOL_MODE` | `transaction` | `direct` / `session` / `transaction` |
| `QDRANT_URL` | `http://qdrant:6333` | Vector store |

---

## 8. Data Model (Supabase / PostgreSQL)

All tables live in Supabase. Because Supabase exposes Postgres over PostgREST, we control the schema via SQL migrations and access it from the app via SQLAlchemy.

### 8.1 `requests` table

```sql
create table public.requests (
  id                uuid primary key default gen_random_uuid(),
  query             text        not null,
  query_embedding_id text,
  route             text        not null check (route in ('cache','small','large')),
  fallback          boolean     not null default false,
  cache_hit         boolean     not null default false,
  cache_similarity  real,
  model             text        not null,
  input_tokens      integer     not null default 0,
  output_tokens     integer     not null default 0,
  cost_usd          numeric(10,6) not null default 0,
  latency_ms        integer     not null,
  retrieval_ms      integer,
  generation_ms     integer,
  answer            text,
  user_id           text,
  namespace         text        not null default 'default',
  created_at        timestamptz not null default now()
);

create index idx_requests_created_at on public.requests (created_at desc);
create index idx_requests_route      on public.requests (route);
create index idx_requests_namespace  on public.requests (namespace, created_at desc);
```

### 8.2 `cache_entries` table

```sql
create table public.cache_entries (
  id             uuid primary key default gen_random_uuid(),
  query          text        not null,
  answer         text        not null,
  embedding_ref  text        not null,          -- Qdrant point id or pgvector row id
  namespace      text        not null default 'default',
  created_at     timestamptz not null default now(),
  expires_at     timestamptz not null,
  hit_count      integer     not null default 0
);

create index idx_cache_ns_expires on public.cache_entries (namespace, expires_at);
```

### 8.3 `eval_runs` table

```sql
create table public.eval_runs (
  id             uuid primary key default gen_random_uuid(),
  label          text        not null check (label in ('baseline','optimized')),
  git_commit     text,
  config_json    jsonb       not null,
  mean_quality   numeric(4,2),
  total_cost     numeric(10,4),
  p50_latency    integer,
  p95_latency    integer,
  cache_hit_rate real,
  created_at     timestamptz not null default now()
);
```

### 8.4 Optional `pgvector` fallback (alternative to Qdrant)

If you prefer to keep everything in Supabase:

```sql
create extension if not exists vector;

create table public.cache_vectors (
  id         uuid primary key default gen_random_uuid(),
  entry_id   uuid not null references public.cache_entries(id) on delete cascade,
  embedding  vector(384) not null
);

create index on public.cache_vectors
  using ivfflat (embedding vector_cosine_ops) with (lists = 100);
```

Query:

```sql
select e.answer, 1 - (v.embedding <=> $1) as similarity
from public.cache_vectors v
join public.cache_entries e on e.id = v.entry_id
where e.namespace = $2 and e.expires_at > now()
order by v.embedding <=> $1
limit 1;
```

### 8.5 Connection modes (important for Supabase)

Supabase offers three connection strings. Pick one via `SUPABASE_POOL_MODE`:

| Mode | Port | Use for | SQLAlchemy setting |
|---|---|---|---|
| `direct` | `5432` | Long-running containers / VMs | `create_engine(url)` (default `QueuePool`) |
| `session` | `5432` | Session-level pooling via Supavisor | `create_engine(url, poolclass=NullPool)` |
| `transaction` | `6543` | Serverless, edge, GitHub Actions CI | `create_engine(url, poolclass=NullPool)` |

**Rules of thumb:**

- **Direct** = best performance but **IPv6 only** (unless you have the IPv4 add-on). CI on GitHub Actions has no IPv6 → CI must use `transaction` pooler or IPv4 add-on.
- **Transaction pooler** does NOT support prepared statements → SQLAlchemy must set `connect_args={"prepare_threshold": None}` for `psycopg` (v3) or use `NullPool` + `psycopg2` without server-side prepared statements.
- Always use `NullPool` when connecting through Supavisor in `transaction` or `session` modes.

### 8.6 Row Level Security (RLS)

**v1 (MVP):** RLS is **disabled**. The app connects with the **service role key** (bypasses RLS). This is fine because the API is the only writer and reads from the dashboard are trusted.

**v2 (multi-tenant stretch):** enable RLS on `requests`, `cache_entries`, and `eval_runs`:

```sql
alter table public.requests     enable row level security;
alter table public.cache_entries enable row level security;
alter table public.eval_runs     enable row level security;

-- example policy for multi-tenant cache
create policy "tenant_isolation_cache"
  on public.cache_entries
  for all
  using (namespace = current_setting('app.namespace', true));
```

Set `app.namespace` per request via `SET LOCAL app.namespace = 'tenant_a';` at the start of the transaction.

**Note:** `CREATE POLICY` must be committed explicitly (DDL). If using SQLAlchemy manual-transaction mode, wrap and commit explicitly or run via `supabase db push` migration tooling.

---

## 9. Evaluation Plan

### 9.1 Golden Set

- **Size:** 50–100 questions.
- **Composition:** ~30% paraphrases (exercise cache), ~40% simple (small model), ~30% complex (large model).
- **Format:** `eval/golden_set.jsonl`

```jsonl
{"id":"q001","query":"...","reference_answer":"...","difficulty":"simple","paraphrase_of":null}
{"id":"q002","query":"...","reference_answer":"...","difficulty":"simple","paraphrase_of":"q001"}
```

### 9.2 Metrics

- **Quality:** LLM-as-judge (0–5) + exact-match on factual questions.
- **Cost:** sum token cost.
- **Latency:** p50/p95 from `requests.latency_ms`.
- **Cache:** hit rate, false-positive rate.

### 9.3 Baseline vs Optimized

- `baseline` — cache off, router forced to large, no fallback.
- `optimized` — cache on, router on, fallback on.

### 9.4 Reproducibility

`make eval` must:
1. Truncate `eval_runs` and `cache_entries` on the Supabase **test project** (not prod).
2. Run baseline → write `eval_results/baseline.json` + row in `eval_runs`.
3. Clear cache only.
4. Run optimized → write `eval_results/optimized.json` + row in `eval_runs`.
5. Render `eval_results/report.md` with the comparison table.

---

## 10. API Specification

### `POST /ask`

```json
// request
{ "query": "How do I reset my password?", "user_id": "u_123", "namespace": "docs" }

// response 200
{
  "answer": "...",
  "meta": {
    "request_id": "…",
    "route": "small",
    "model": "gpt-4o-mini",
    "cache_hit": false,
    "fallback": false,
    "cost_usd": 0.00031,
    "latency_ms": 412
  }
}
```

### `GET /health`
`{"status":"ok","db":"ok","vector":"ok"}`

### `GET /metrics?window=1h`

```json
{
  "requests": 1284,
  "cache_hit_rate": 0.38,
  "cost_usd": 0.91,
  "p50_latency_ms": 380,
  "p95_latency_ms": 1420,
  "model_distribution": {"cache": 0.38, "small": 0.44, "large": 0.18}
}
```

### `POST /admin/cache/invalidate` (stretch)
Body: `{"namespace": "docs"}` → clears cache for namespace.

---

## 11. Task Breakdown

Estimates in ideal days.

### Epic 0 — Project Bootstrap

- **T0.1 Repo & tooling** — `pyproject.toml`, ruff/black, pre-commit, `.env.example`, `Makefile`. AC: `make lint` + `make test` pass. **0.5d**
- **T0.2 Supabase project setup** — create project, run migrations, copy `SUPABASE_URL` + service role key + connection string into `.env`. AC: `select 1` works from a script. **0.5d**
- **T0.3 Docker Compose** — services `api`, `qdrant`, `dashboard`. Supabase is external (managed). AC: `docker compose up` healthy; `/health` reachable. **0.5d**
- **T0.4 Config loader** — Pydantic `Settings` (§7.4). AC: startup fails loudly on invalid config. **0.5d**

### Epic 1 — Baseline RAG

- **T1.1 Corpus ingestion** — chunk FastAPI docs to ~500-token chunks. AC: idempotent. **1d**
- **T1.2 Vector store + retriever** — index in Qdrant; `retrieve(q, k)`. AC: unit test with fixed query. **1d**
- **T1.3 LLM provider abstraction** — `LLMClient` protocol + `OpenAIClient` + `MockClient`. AC: no network in unit tests. **1d**
- **T1.4 Baseline `/ask`** — embed → retrieve → generate(large). AC: end-to-end via Compose. **1d**

### Epic 2 — Semantic Cache

- **T2.1 Embedder module** — wrap `sentence-transformers`, normalize, batch. AC: deterministic. **0.5d**
- **T2.2 Cache store** — Qdrant collection `queries` + Supabase `cache_entries`. AC: insert + search round-trip; expired entries ignored. **1.5d**
- **T2.3 Cache lookup/write in `/ask`** — before retrieval; write after generation. AC: identical → hit, paraphrase above threshold → hit, below → miss. **1d**
- **T2.4 Threshold calibration** — sweep 0.85–0.98 on golden set; pick operating point. AC: documented choice in `docs/cache.md`. **1d**
- **T2.5 TTL + namespace** — enforce expiry, scope by namespace, purge job. AC: expired entry is miss; different namespace never hits. **0.5d**
- **T2.6 (Stretch) pgvector backend** — same interface, Supabase-only. AC: benchmark vs Qdrant, documented. **1d**

### Epic 3 — Router & Fallback

- **T3.1 Router heuristic v1** — rules: query length, retrieval top score, comparison/multi-hop keywords → `simple`/`hard`. AC: confusion vs golden labels in `docs/routing.md`. **1d**
- **T3.2 Small/large wiring** — route to `LLM_SMALL_MODEL` / `LLM_LARGE_MODEL`. AC: logs show route; cost differs. **0.5d**
- **T3.3 Fallback on low confidence** — confidence heuristic; re-generate with large on low. AC: fallback path covered by test; `fallback=true` logged. **1d**
- **T3.4 (Stretch) Trained router** — logistic regression on golden set. AC: only merged if it beats heuristic without quality loss. **2d**

### Epic 4 — Observability

- **T4.1 Request logger** — every `/ask` writes a Supabase row. AC: 100% coverage incl. failure paths. **1d**
- **T4.2 Cost computation** — price table + `cost_usd` per request. AC: unit test with known tokens. **0.5d**
- **T4.3 Metrics endpoint** — `GET /metrics` from SQL views. AC: matches SQL ground truth. **1d**
- **T4.4 Streamlit dashboard** — cost over time, p50/p95, cache hit rate, model distribution, recent requests. AC: reads Supabase, refreshes, works from Compose. **1.5d**

### Epic 5 — Evaluation

- **T5.1 Golden set** — ≥ 50 questions, references, difficulty labels. AC: ≥ 30% paraphrases, ≥ 30% complex. **1.5d**
- **T5.2 Eval runner** — run golden set by label; write JSON + `eval_runs` row. AC: `make eval` produces artifacts. **2d**
- **T5.3 LLM-as-judge** — judge prompt + parsing, deterministic. AC: stable on rerun. **1d**
- **T5.4 Report** — render `report.md`. AC: committed, linked from README. **0.5d**

### Epic 6 — Quality & Delivery

- **T6.1 Tests** — unit + integration (with `MockClient`) + eval smoke. AC: ≥ 70% coverage on core modules. **2d**
- **T6.2 CI** — lint + tests on PR; eval smoke on main. **Must use `SUPABASE_POOL_MODE=transaction`** (IPv6 issue). AC: badge green. **0.5d**
- **T6.3 README** — problem, architecture, quickstart, results table, trade-offs, limitations. AC: stranger can run it. **1.5d**
- **T6.4 Demo GIF** — 30–60s of dashboard + `/ask`. **0.5d**

### Summary

| Epic | Est. days |
|---|---|
| 0 Bootstrap | 2 |
| 1 Baseline RAG | 4 |
| 2 Semantic Cache | 4.5 (+1 stretch) |
| 3 Router & Fallback | 2.5 (+2 stretch) |
| 4 Observability | 4 |
| 5 Evaluation | 5 |
| 6 Delivery | 4.5 |
| **Total MVP** | **~26.5 days** |

---

## 12. Repository Structure

```
rag-opt-gateway/
├── README.md
├── PRD.md
├── Makefile
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── .github/workflows/ci.yml
├── supabase/
│   ├── migrations/
│   │   ├── 0001_init.sql
│   │   ├── 0002_indexes.sql
│   │   └── 0003_pgvector_optional.sql
│   └── seed.sql
├── src/gateway/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── routes_ask.py
│   │   ├── routes_metrics.py
│   │   └── routes_admin.py
│   ├── cache/
│   │   ├── embedder.py
│   │   ├── store_qdrant.py
│   │   ├── store_pgvector.py
│   │   └── policy.py
│   ├── router/
│   │   ├── heuristic.py
│   │   └── fallback.py
│   ├── rag/
│   │   ├── retriever.py
│   │   ├── generator.py
│   │   └── pipeline.py
│   ├── llm/
│   │   ├── base.py
│   │   ├── openai_client.py
│   │   └── mock_client.py
│   ├── observability/
│   │   ├── logger.py
│   │   ├── cost.py
│   │   └── metrics.py
│   └── db/
│       ├── session.py          # Supabase engine + NullPool logic
│       ├── models.py           # SQLAlchemy mirror of migrations
│       └── views.sql           # metric views
├── dashboard/app.py
├── ingest/ingest.py
├── eval/
│   ├── golden_set.jsonl
│   ├── run_eval.py
│   ├── judge.py
│   ├── threshold_sweep.py
│   └── render_report.py
├── eval_results/sample_report.md
├── docs/
│   ├── architecture.md
│   ├── routing.md
│   ├── cache.md
│   ├── supabase.md
│   └── tradeoffs.md
├── data/chunks.jsonl
└── tests/
    ├── conftest.py
    ├── unit/{test_cache.py,test_router.py,test_cost.py,test_session.py}
    └── integration/test_ask_flow.py
```

---

## 13. Code Skeletons

### 13.1 `src/gateway/config.py`

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    llm_small_model: str = "gpt-4o-mini"
    llm_large_model: str = "gpt-4o"
    openai_api_key: str

    # Cache
    cache_sim_threshold: float = 0.92
    cache_ttl_seconds: int = 86400
    cache_top_k: int = 1

    # Router
    router_max_tokens_small: int = 40
    router_min_retrieval_score: float = 0.75
    fallback_confidence_threshold: float = 0.6

    # Retrieval
    retrieval_top_k: int = 5

    # Supabase
    supabase_url: str
    supabase_service_role_key: str
    supabase_db_url: str
    supabase_pool_mode: str = "transaction"   # direct | session | transaction

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"

settings = Settings()
```

### 13.2 `src/gateway/db/session.py`

```python
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from gateway.config import settings

def make_engine():
    url = settings.supabase_db_url
    mode = settings.supabase_pool_mode

    if mode == "direct":
        # IPv6 only; best for long-running containers
        return create_engine(url, pool_pre_ping=True, future=True)

    # session or transaction pooler -> NullPool is mandatory
    connect_args = {}
    if mode == "transaction":
        # Supavisor transaction mode: no prepared statements
        connect_args = {"prepare_threshold": None}

    return create_engine(
        url,
        poolclass=NullPool,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

engine = make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

### 13.3 `src/gateway/db/models.py`

```python
import uuid
from datetime import datetime
from sqlalchemy import String, Integer, Boolean, Numeric, DateTime, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase): ...

class Request(Base):
    __tablename__ = "requests"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_embedding_id: Mapped[str | None] = mapped_column(String)
    route: Mapped[str] = mapped_column(String, nullable=False)
    fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_similarity: Mapped[float | None]
    model: Mapped[str] = mapped_column(String, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Numeric(10, 6), default=0)
    latency_ms: Mapped[int] = mapped_column(Integer)
    retrieval_ms: Mapped[int | None]
    generation_ms: Mapped[int | None]
    answer: Mapped[str | None] = mapped_column(Text)
    user_id: Mapped[str | None] = mapped_column(String)
    namespace: Mapped[str] = mapped_column(String, default="default")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class CacheEntry(Base):
    __tablename__ = "cache_entries"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    embedding_ref: Mapped[str] = mapped_column(String)
    namespace: Mapped[str] = mapped_column(String, default="default")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    hit_count: Mapped[int] = mapped_column(Integer, default=0)

class EvalRun(Base):
    __tablename__ = "eval_runs"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    label: Mapped[str] = mapped_column(String)
    git_commit: Mapped[str | None]
    config_json: Mapped[dict] = mapped_column()
    mean_quality: Mapped[float | None] = mapped_column(Numeric(4, 2))
    total_cost: Mapped[float | None] = mapped_column(Numeric(10, 4))
    p50_latency: Mapped[int | None]
    p95_latency: Mapped[int | None]
    cache_hit_rate: Mapped[float | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
```

### 13.4 `src/gateway/cache/embedder.py`

```python
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import numpy as np

@lru_cache
def _model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def embed(text: str) -> np.ndarray:
    v = _model().encode(text, normalize_embeddings=True)
    return v.astype("float32")

def embed_batch(texts: list[str]) -> np.ndarray:
    return _model().encode(texts, normalize_embeddings=True, batch_size=32).astype("float32")
```

### 13.5 `src/gateway/cache/store_qdrant.py`

```python
import uuid
from datetime import datetime, timedelta, timezone
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from gateway.cache.embedder import embed
from gateway.config import settings
from gateway.db.models import CacheEntry

COLL = "queries"

class QdrantCache:
    def __init__(self):
        self.client = QdrantClient(url=settings.qdrant_url)
        self._ensure()

    def _ensure(self):
        if not self.client.collection_exists(COLL):
            self.client.create_collection(
                collection_name=COLL,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )

    def search(self, db, query: str, namespace: str):
        vec = embed(query)
        res = self.client.search(
            collection_name=COLL, query_vector=vec, limit=settings.cache_top_k,
            query_filter={"must": [{"key": "namespace", "match": {"value": namespace}}]},
        )
        if not res:
            return None
        top = res[0]
        if top.score < settings.cache_sim_threshold:
            return None
        entry_id = top.payload.get("entry_id")
        entry = db.get(CacheEntry, entry_id)
        if not entry or entry.expires_at < datetime.now(timezone.utc):
            return None
        return entry, top.score

    def write(self, db, query: str, answer: str, namespace: str) -> CacheEntry:
        entry = CacheEntry(
            query=query, answer=answer, namespace=namespace,
            embedding_ref=str(uuid.uuid4()),
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=settings.cache_ttl_seconds),
        )
        db.add(entry); db.commit(); db.refresh(entry)

        vec = embed(query)
        self.client.upsert(COLL, points=[PointStruct(
            id=entry.embedding_ref, vector=vec,
            payload={"entry_id": str(entry.id), "namespace": namespace},
        )])
        return entry
```

### 13.6 `src/gateway/router/heuristic.py`

```python
from dataclasses import dataclass
from gateway.config import settings

COMPLEX_HINTS = ("compare", "versus", "vs", "why", "difference", "explain step by step")

@dataclass
class RouteDecision:
    route: str            # "small" | "large"
    reason: str

def decide(query: str, retrieval_top_score: float, query_tokens: int) -> RouteDecision:
    if retrieval_top_score < settings.router_min_retrieval_score:
        return RouteDecision("large", "weak_retrieval")
    if query_tokens > settings.router_max_tokens_small:
        return RouteDecision("large", "long_query")
    q = query.lower()
    if any(h in q for h in COMPLEX_HINTS):
        return RouteDecision("large", "complex_hint")
    return RouteDecision("small", "simple")
```

### 13.7 `src/gateway/router/fallback.py`

```python
import re

def confidence(answer: str, retrieval_top_score: float) -> float:
    if not answer or len(answer.strip()) < 20:
        return 0.2
    if re.search(r"\b(i don'?t know|not sure|cannot find)\b", answer, re.I):
        return 0.3
    return min(1.0, 0.5 + 0.5 * retrieval_top_score)

def should_fallback(conf: float, threshold: float) -> bool:
    return conf < threshold
```

### 13.8 `src/gateway/observability/cost.py`

```python
PRICES = {
    # per 1M tokens: (input, output)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o":      (2.50, 10.00),
}

def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICES:
        return 0.0
    pi, po = PRICES[model]
    return (input_tokens * pi + output_tokens * po) / 1_000_000
```

### 13.9 `src/gateway/api/routes_ask.py`

```python
import time, uuid
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session
from gateway.db.session import get_db
from gateway.db.models import Request as RequestRow
from gateway.cache.store_qdrant import QdrantCache
from gateway.rag.pipeline import retrieve
from gateway.llm.base import LLMClient
from gateway.router.heuristic import decide
from gateway.router.fallback import confidence, should_fallback
from gateway.observability.cost import compute_cost
from gateway.config import settings

router = APIRouter()
cache = QdrantCache()

class AskReq(BaseModel):
    query: str
    user_id: str | None = None
    namespace: str = "default"

@router.post("/ask")
def ask(body: AskReq, db: Session = Depends(get_db), llm: LLMClient = Depends(lambda: None)):
    t0 = time.perf_counter()
    rid = uuid.uuid4()

    # 1. cache
    hit = cache.search(db, body.query, body.namespace)
    if hit:
        entry, sim = hit
        latency = int((time.perf_counter() - t0) * 1000)
        db.add(RequestRow(
            id=rid, query=body.query, route="cache", model="cache",
            cache_hit=True, cache_similarity=sim, latency_ms=latency,
            answer=entry.answer, user_id=body.user_id, namespace=body.namespace,
        )); db.commit()
        return {"answer": entry.answer, "meta": {
            "request_id": str(rid), "route": "cache", "model": "cache",
            "cache_hit": True, "fallback": False, "cost_usd": 0.0, "latency_ms": latency,
        }}

    # 2. retrieve
    t_ret = time.perf_counter()
    chunks, top_score = retrieve(body.query, k=settings.retrieval_top_k)
    retrieval_ms = int((time.perf_counter() - t_ret) * 1000)
    context = "\n\n".join(chunks)

    # 3. route
    decision = decide(body.query, top_score, len(body.query.split()))

    # 4. generate
    t_gen = time.perf_counter()
    model = settings.llm_small_model if decision.route == "small" else settings.llm_large_model
    out = llm.generate(prompt=body.query, context=context, model=model)
    generation_ms = int((time.perf_counter() - t_gen) * 1000)

    # 5. fallback
    fell_back = False
    conf = confidence(out.text, top_score)
    if decision.route == "small" and should_fallback(conf, settings.fallback_confidence_threshold):
        model = settings.llm_large_model
        out = llm.generate(prompt=body.query, context=context, model=model)
        fell_back = True

    cost = compute_cost(model, out.input_tokens, out.output_tokens)
    latency = int((time.perf_counter() - t0) * 1000)

    # 6. cache write
    cache.write(db, body.query, out.text, body.namespace)

    # 7. log
    db.add(RequestRow(
        id=rid, query=body.query, route=decision.route, model=model,
        fallback=fell_back, cache_hit=False, input_tokens=out.input_tokens,
        output_tokens=out.output_tokens, cost_usd=cost,
        latency_ms=latency, retrieval_ms=retrieval_ms, generation_ms=generation_ms,
        answer=out.text, user_id=body.user_id, namespace=body.namespace,
    )); db.commit()

    return {"answer": out.text, "meta": {
        "request_id": str(rid), "route": decision.route, "model": model,
        "cache_hit": False, "fallback": fell_back, "cost_usd": cost, "latency_ms": latency,
    }}
```

### 13.10 `src/gateway/llm/base.py`

```python
from dataclasses import dataclass
from typing import Protocol

@dataclass
class LLMOutput:
    text: str
    input_tokens: int
    output_tokens: int

class LLMClient(Protocol):
    def generate(self, prompt: str, context: str, model: str) -> LLMOutput: ...
```

### 13.11 `src/gateway/llm/mock_client.py`

```python
from gateway.llm.base import LLMOutput

class MockClient:
    def generate(self, prompt: str, context: str, model: str) -> LLMOutput:
        return LLMOutput(text=f"[mock:{model}] answer to {prompt!r}", input_tokens=10, output_tokens=20)
```

### 13.12 `src/gateway/main.py`

```python
from fastapi import FastAPI
from gateway.api.routes_ask import router as ask_router
from gateway.api.routes_metrics import router as metrics_router

app = FastAPI(title="RAG Opt Gateway")
app.include_router(ask_router)
app.include_router(metrics_router)

@app.get("/health")
def health():
    return {"status": "ok"}
```

### 13.13 `supabase/migrations/0001_init.sql`

```sql
create table if not exists public.requests (
  id                uuid primary key default gen_random_uuid(),
  query             text        not null,
  query_embedding_id text,
  route             text        not null check (route in ('cache','small','large')),
  fallback          boolean     not null default false,
  cache_hit         boolean     not null default false,
  cache_similarity  real,
  model             text        not null,
  input_tokens      integer     not null default 0,
  output_tokens     integer     not null default 0,
  cost_usd          numeric(10,6) not null default 0,
  latency_ms        integer     not null,
  retrieval_ms      integer,
  generation_ms     integer,
  answer            text,
  user_id           text,
  namespace         text        not null default 'default',
  created_at        timestamptz not null default now()
);

create index if not exists idx_requests_created_at on public.requests (created_at desc);
create index if not exists idx_requests_route      on public.requests (route);
create index if not exists idx_requests_namespace  on public.requests (namespace, created_at desc);

create table if not exists public.cache_entries (
  id             uuid primary key default gen_random_uuid(),
  query          text        not null,
  answer         text        not null,
  embedding_ref  text        not null,
  namespace      text        not null default 'default',
  created_at     timestamptz not null default now(),
  expires_at     timestamptz not null,
  hit_count      integer     not null default 0
);

create index if not exists idx_cache_ns_expires on public.cache_entries (namespace, expires_at);

create table if not exists public.eval_runs (
  id             uuid primary key default gen_random_uuid(),
  label          text        not null check (label in ('baseline','optimized')),
  git_commit     text,
  config_json    jsonb       not null,
  mean_quality   numeric(4,2),
  total_cost     numeric(10,4),
  p50_latency    integer,
  p95_latency    integer,
  cache_hit_rate real,
  created_at     timestamptz not null default now()
);
```

### 13.14 `src/gateway/observability/metrics.py` (query example)

```python
from sqlalchemy import text
from sqlalchemy.orm import Session

def window_metrics(db: Session, minutes: int = 60) -> dict:
    row = db.execute(text("""
        with w as (
          select * from public.requests
          where created_at >= now() - (:m || ' minutes')::interval
        )
        select
          count(*)                                as requests,
          avg(case when cache_hit then 1 else 0 end) as cache_hit_rate,
          sum(cost_usd)                           as cost_usd,
          percentile_cont(0.5) within group (order by latency_ms)  as p50,
          percentile_cont(0.95) within group (order by latency_ms) as p95
        from w
    """), {"m": minutes}).mappings().one()
    return dict(row)
```

---

## 14. Milestones

| Week | Milestone | Exit criteria |
|---|---|---|
| 1 | Baseline RAG + Supabase connected | `/ask` works; baseline metrics logged to Supabase |
| 2 | Semantic cache | Cache hit on paraphrase; threshold sweep done |
| 3 | Router + fallback | Golden set routed; fallback tested |
| 4 | Observability | Dashboard live; 100% requests logged |
| 5 | Evaluation | Before/after table produced |
| 6 | Polish | CI green, README complete, demo GIF |

---

## 15. Risks & Trade-offs

| Risk | Impact | Mitigation |
|---|---|---|
| **Cache false positives** | Wrong answers served confidently | Threshold sweep; namespace scoping; monitor FP rate |
| **Router misclassification** | Weak model on hard query | Fallback + retrieval-score gate; confusion matrix |
| **Fallback doubles cost** | Cost regression | Cap fallback rate; monitor |
| **Embedding drift** | Cache silently invalidated | Version embedder; include model id in cache key |
| **Supabase IPv6-only direct connection** | CI cannot connect | Use transaction pooler (`SUPABASE_POOL_MODE=transaction`) with `NullPool` |
| **Transaction pooler + prepared statements** | Errors with psycopg/psycopg2 | `prepare_threshold=None`; avoid server-side prepared statements |
| **Supabase free-tier row limits** | Eval logs may exceed quota | Use a separate **test project** for eval; prune old rows |
| **LLM price changes** | Stale cost numbers | Price table with date stamp in `config.py` |
| **Judge bias** | Inflated quality | Spot-check judgments; per-difficulty breakdown |
| **Eval set leakage** | Optimistic numbers | Keep tuning set separate from eval set |

---

## 16. Results Table Template (for README)

| Metric | Baseline | Optimized | Δ |
|---|---|---|---|
| Total cost (golden set) | $X.XX | $Y.YY | −Z% |
| Cost per 1k requests | $… | $… | −…% |
| p50 latency | … ms | … ms | −…% |
| p95 latency | … ms | … ms | −…% |
| Mean quality (0–5) | … | … | … |
| Cache hit rate | 0% | …% | — |
| Cache false-positive rate | — | …% | — |
| Router fallback rate | — | …% | — |

Fill with **measured** numbers. State golden set size, model IDs, date, hardware.

---

## 17. Definition of Done (MVP)

- [ ] Supabase project created; migrations applied; service role key in `.env`.
- [ ] `docker compose up` runs API + Qdrant + dashboard (Supabase is external).
- [ ] `make test` green; coverage ≥ 70% on core modules.
- [ ] CI green on PR — using `SUPABASE_POOL_MODE=transaction`.
- [ ] Golden set ≥ 50 questions with references + difficulty.
- [ ] `make eval` produces before/after report + `eval_runs` rows in Supabase.
- [ ] Dashboard shows cost, p50/p95, cache hit rate, model distribution.
- [ ] README has problem, architecture, quickstart, results, trade-offs, limitations.
- [ ] Demo GIF embedded.
- [ ] At least one documented failure mode (e.g., cache FP example).

---

## 18. Future Work

- Trained router classifier + online learning from fallback events.
- Multi-tenant cache with RLS + per-tenant TTL and quotas.
- OpenTelemetry tracing + Grafana on Supabase.
- Streaming responses.
- Cache warm-up from request logs.
- Budget guard per user.
- Swap Qdrant → `pgvector` entirely to reduce ops surface.

---

## Appendix A — Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation |
| **Semantic cache** | Cache keyed by meaning (embedding similarity) |
| **Cost-aware routing** | Picking a model by cost/difficulty trade-off |
| **p95 latency** | 95% of requests at or below this time |
| **Golden set** | Fixed labeled eval dataset |
| **LLM-as-judge** | Scoring answers with an LLM against references |
| **Fallback** | Escalating small → large model |
| **Cache false positive** | A hit that returns a wrong answer |
| **Supavisor** | Supabase's connection pooler |
| **NullPool** | SQLAlchemy pool that opens/closes per checkout (required by poolers) |

## Appendix B — `.env.example`

```dotenv
# LLM
LLM_SMALL_MODEL=gpt-4o-mini
LLM_LARGE_MODEL=gpt-4o
OPENAI_API_KEY=sk-...

# Cache
CACHE_SIM_THRESHOLD=0.92
CACHE_TTL_SECONDS=86400
CACHE_TOP_K=1

# Router
ROUTER_MAX_TOKENS_SMALL=40
ROUTER_MIN_RETRIEVAL_SCORE=0.75
FALLBACK_CONFIDENCE_THRESHOLD=0.6

# Retrieval
RETRIEVAL_TOP_K=5

# Supabase
SUPABASE_URL=https://<ref>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=eyJ...
# transaction pooler (port 6543) for CI/serverless; direct (5432) for long-running
SUPABASE_DB_URL=postgresql+psycopg://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres
SUPABASE_POOL_MODE=transaction

# Qdrant
QDRANT_URL=http://qdrant:6333
```

## Appendix C — Supabase-specific notes

- **CI connection:** GitHub Actions has no IPv6. Use the **transaction pooler** (`SUPABASE_POOL_MODE=transaction`, port `6543`) in CI, or add the Supabase IPv4 add-on.
- **Eval isolation:** run `make eval` against a **separate Supabase project** (e.g., `rag-opt-gateway-eval`) so production logs aren't polluted and free-tier row counts stay healthy.
- **Migrations:** apply SQL in `supabase/migrations/` either via `supabase db push` (CLI) or by pasting into the SQL editor. Commit these files — they are the source of truth.
- **RLS in v1 is off**; the app connects with the service role key. If you later enable auth, switch to the anon key + RLS policies scoped by `namespace`.
- **Dashboards:** for a quick Grafana setup, add the Supabase Postgres instance as a datasource (use the **direct** or **session** connection, not transaction mode — Grafana holds connections).