# RAG Cost & Latency Optimization Gateway

[![CI](https://github.com/Kaakairil/RAG-Cost-Latency-Optimization-Gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Kaakairil/RAG-Cost-Latency-Optimization-Gateway/actions/workflows/ci.yml)

A gateway in front of a RAG pipeline that cuts LLM cost and latency — semantic cache + cost-aware router with fallback + Supabase observability, all running on a **free, local, offline** stack (Ollama + Supabase pgvector). Portfolio MVP, built from PRD §16 goals: reduce cost ≥40% and p95 ≥30% vs baseline while holding quality.

**Measured on a laptop (2026-12-29):** median latency **24.1 s → 6.8 s (−72%)**, cost **−20%**, p95 **−16.5%**, quality held (**3.90 → 4.08** / 5) — see [Results](#results-golden-set-60-queries-local-laptop--2026-12-29).

## What it does

`POST /ask` answers a question through the full pipeline:

1. **Semantic cache** — a near-duplicate question is answered from cache at $0 in ~2 s.
2. **Retrieval** — top-5 corpus chunks from pgvector ground the answer.
3. **Router** — short, well-grounded questions go to the small model (`qwen3:4b-instruct`); long, complex (`why`, `compare`, …) or weakly-grounded ones go to the large model (`qwen3:8b`). The retrieval threshold is calibrated from measured data (`eval/calibrate_router.py`).
4. **Grounding + fallback** — models answer only from the retrieved context and say "I don't know" otherwise; a weak or refused small-model answer is re-run on the large model.
5. **Observability** — every request is logged to Supabase `requests`, rolled up by `GET /metrics`, and viewable in a Streamlit dashboard.

Architecture, request flow and all knobs: see [`docs/architecture.md`](docs/architecture.md).

## Stack

| Layer | Choice |
|---|---|
| API | FastAPI (Python 3.11) |
| LLM | Ollama local — small `qwen3:4b-instruct` (non-thinking), large `qwen3:8b`, judge `qwen3:8b` |
| Embedding | Ollama `/api/embed`, `all-minilm` (384-dim) |
| Vector store / DB | Supabase Postgres + pgvector (`requests`, `cache_entries`, `vectors`, `eval_runs`) via the IPv4 transaction pooler |
| Dashboard | Streamlit (read-only) |
| Orchestration | Docker Compose — api + ollama + dashboard (Supabase external) |

## Quickstart

```bash
# 1. Configure — use the Supabase *pooler* URL (Dashboard -> Connect -> Transaction pooler);
#    the direct db.<ref>.supabase.co host is IPv6-only and fails on many networks.
cp .env.example .env        # fill SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_DB_URL, ADMIN_TOKEN

# 2. Apply migrations to a fresh database (schema source of truth: supabase/migrations/)
make migrate                # applies 0001…0006 via SUPABASE_DB_URL (or the SQL editor / supabase db push)

# 3. Start the models + API, then seed the corpus (the gateway's own docs, data/authored/)
docker compose up -d        # ollama (pulls qwen3:4b-instruct, qwen3:8b, all-minilm) + api :8000 + dashboard :8501
python ingest/ingest.py authored --namespace eval

# 4. Ask it something
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"query":"How does the router decide between the small and large model?","namespace":"eval"}'
```

Ask the same question again and it comes back from the cache (`"route": "cache"`, $0). An off-topic question (`"What is the capital of Australia?"`) returns `I don't know.` instead of an answer from the model's own memory. To serve a different corpus, `python ingest/ingest.py fastapi` seeds a FastAPI-docs subset into the `default` namespace.

## Eval

```bash
python -m eval.run_eval --label baseline      # retrieval + large model only: no cache, router or fallback
python -m eval.run_eval --label optimized     # cache + router + fallback (= make eval)
# eval_results/report.md renders once both JSONs exist
python -m eval.calibrate_router               # replays router thresholds from per-query small/large results
```

The harness runs the 60-question golden set (`eval/golden_set.jsonl`) through both arms, measuring cost at published vendor prices, p50/p95 latency, and LLM-as-judge quality (qwen3:8b, excluded from latency). Runs checkpoint after every query and resume; transient DB errors retry in-process. Cache threshold tuning: `eval/threshold_sweep.py` → [`docs/cache.md`](docs/cache.md). Router threshold: [`docs/routing.md`](docs/routing.md).

## Results (golden set, 60 queries, local laptop — 2026-12-29)

Small model on an RTX 3050 laptop GPU (4 GB), large model and judge on CPU. **60/60 completed in both arms, 0 failures.**

| Metric | Baseline | Optimized | Delta |
|---|---|---|---|
| Total cost (USD, at published vendor prices) | 0.0026 | 0.0021 | **−20.0%** |
| p50 latency | 24.1 s | 6.8 s | **−71.8%** |
| p95 latency | 45.7 s | 38.2 s | −16.5% |
| Mean quality (0–5, LLM-as-judge) | 3.900 | 4.083 | +4.7% |
| Route split (optimized) | 60 large | 46 small · 13 large · 1 cache | 5 fallbacks |

Generated output (`eval_results/*.json`, `report.md`) is gitignored — rerun the eval to reproduce. Costs are the managed-API equivalent of the local models; actual Ollama spend is $0.

**What changed since the 2026-12-26 run** (cost −5.8%, p50 −3%, only 2 small-model answers):

- **Small model fixed.** The installed `qwen3:4b` is a thinking-only build: with `think: false` Ollama stops separating its reasoning, so ~300 tokens of "Let me analyze the context…" landed in every answer. `qwen3:4b-instruct` answers directly — 5.1 s median on the GPU, judged 3.87 vs the large model's 3.90 on the same 60 questions.
- **Router threshold calibrated, 0.75 → 0.45.** 0.75 sent 3/60 questions to the small model. `eval/calibrate_router.py` replays every threshold from one small pass + the baseline's large answers; quality holds down to 0.45, and below it the large model measurably helps.
- **Grounding.** The prompt asks for a concise answer from the context only, else exactly "I don't know" — which the fallback gate escalates. Off-topic questions are now refused instead of answered from model memory.
- **Corpus gaps closed.** 8 golden questions (eval methodology, choosing the cache threshold) had no supporting text in the corpus; earlier runs answered them ungrounded. `data/authored/evaluation.md` and two sections now cover them.
- **Database reliability.** The direct Supabase host is IPv6-only; every earlier "flaky Supabase" failure was IPv6 dropping out. The pooler (IPv4) gave 0 DB failures across both arms.

Honest summary against the PRD goals (details in [`docs/tradeoffs.md`](docs/tradeoffs.md)):

- **G1 cost ≥40% — not met (−20%), and close to its ceiling.** At published prices the 4B costs 0.6× the 8B per token, so even routing *every* question to the small model caps savings at ~40%. 13 questions legitimately need the large model (long, `why`/`compare`, or weakly grounded) and the 5 fallbacks pay for both passes.
- **G2 p95 ≥30% — not met (−16.5%).** The median fell 72%, but the tail is the 18 large-model and fallback answers on a CPU 8B at ~1.5 tokens/s (median 28 s). Moving the large model to a GPU or a hosted endpoint is what moves p95.
- **G3 quality — held** (3.900 → 4.083). On 60 questions that +4.7% is within judge noise; read it as "no loss".
- **Cache — 1 genuine hit** (q048, a paraphrase of q018 at similarity 0.93), served at $0. Correction: the 2026-12-26 run reported 6 hits, but 5 were retries hitting their own earlier answers after DB failures; the runner now purges a query's own cache entry before retrying.

## Limitations

- **Self-eval confound**: the judge (qwen3:8b) is the same family as the generators; deltas partly reflect judge preference.
- **Cache fires thinly on this set**: the golden paraphrases are deliberate rewordings that `all-minilm` places below the 0.92 false-positive-free threshold (`docs/cache.md`). Exact and near-exact repeat traffic is where the cache wins.
- **Small, single-run eval**: 60 questions, one run per arm, latency from one laptop.
- **Large model on CPU**: generation timeout is 120 s (`LLM_TIMEOUT_S`); the CPU 8B dominates the tail.

## Repo layout

```
src/gateway/        # API, cache, router, rag, llm, observability, db
eval/               # golden set, run_eval, judge, render_report, calibrate_router, sweeps
ingest/ingest.py    # corpus -> pgvector (idempotent)
data/authored/      # the corpus: the gateway's own docs, written to be retrievable
dashboard/app.py    # Streamlit read-only view
supabase/migrations/# schema source of truth (0001_init … 0006_widen_eval_cost_precision)
docs/               # architecture, cache, routing, supabase, tradeoffs + PRD
```

## Docs

- [`docs/architecture.md`](docs/architecture.md) — components, request flow, config, deviations
- [`docs/cache.md`](docs/cache.md) — threshold calibration sweep, operating point 0.92, embedder recall
- [`docs/routing.md`](docs/routing.md) — router heuristic, threshold calibration, fallback gate, measured behavior
- [`docs/supabase.md`](docs/supabase.md) — schema, migrations, indexes, connection notes
- [`docs/tradeoffs.md`](docs/tradeoffs.md) — what the numbers can and cannot claim, future work
- PRD: [`docs/RAG Cost & Latency Optimization Gateway.md`](docs/RAG%20Cost%20%26%20Latency%20Optimization%20Gateway.md)
