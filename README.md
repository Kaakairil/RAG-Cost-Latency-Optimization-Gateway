# RAG Cost & Latency Optimization Gateway

A gateway in front of a RAG pipeline that cuts LLM cost and p95 latency — semantic cache + cost-aware router with fallback + Supabase observability, all running on a **free, local, offline** stack (Ollama + Supabase pgvector). Portfolio MVP, built from PRD §16 goals: reduce cost ≥40% and p95 ≥30% vs baseline while holding quality.

## What it does

`POST /ask` answers a question through the full pipeline:

1. **Semantic cache** — a near-duplicate question is answered from cache at $0 and sub-second (embedding excluded).
2. **Retrieval** — top-5 corpus chunks from pgvector ground the answer.
3. **Router** — complex or weakly-grounded questions go to the large model (qwen3:8b); simple questions go to the small model (qwen3:4b).
4. **Fallback** — if the small model's answer looks untrustworthy, it is re-run on the large model.
5. **Observability** — every request is logged to Supabase `requests` and viewable in a Streamlit dashboard.

Architecture, request flow and all knobs: see [`docs/architecture.md`](docs/architecture.md).

## Stack

| Layer | Choice |
|---|---|
| API | FastAPI (Python 3.11) |
| LLM | Ollama local — small `qwen3:4b`, large `qwen3:8b`, judge `qwen3:8b` |
| Embedding | Ollama `/api/embed`, `all-minilm` (384-dim) |
| Vector store / DB | Supabase Postgres + pgvector (`requests`, `cache_entries`, `vectors`, `eval_runs`) |
| Dashboard | Streamlit (read-only) |
| Orchestration | Docker Compose — api + ollama + dashboard (Supabase external) |

## Quickstart

```bash
# 1. Configure — Supabase pooler URL, ollama model names
cp .env.example .env        # fill SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_DB_URL

# 2. Apply migrations (schema source of truth: supabase/migrations/)
#    Supabase SQL editor or: supabase db push

# 3. Seed the corpus, then run everything
python ingest/ingest.py authored --namespace eval   # or: --source fastapi (network)
docker compose up -d          # ollama (auto-pulls models) + api :8000 + dashboard :8501

# 4. Smoke test
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"query":"How do I declare a path parameter in FastAPI?"}'
```

## Eval

```bash
make eval     # = python -m eval.run_eval   (runs the OPTIMIZED arm)
```

To compare against baseline run both arms and re-render the report (the runner resumes from checkpoints):

```bash
python -m eval.run_eval --label baseline      # cache off, always large
python -m eval.run_eval --label optimized     # cache + router + fallback
# report auto-renders to eval_results/report.md once both jsons exist
```

The eval harness runs the 60-question golden set (`eval/golden_set.jsonl`) through baseline and optimized arms, measuring cost at published vendor prices, p50/p95 latency, and LLM-as-judge quality (qwen3:8b, excluded from p95). See `eval/run_eval.py`. Threshold tuning for the cache: `eval/threshold_sweep.py` → [`docs/cache.md`](docs/cache.md).

## Results (golden set, 60 queries, local CPU — 2026-12-19)

Fixed 13.6/13.7 router + fallback, 0 failures, all 60 judged in both arms.

| Metric | Baseline | Optimized | Delta |
|---|---|---|---|
| Total cost (USD, at published vendor prices) | 0.0019 | 0.0018 | **−6.8%** |
| p50 latency (ms) | 17067.6 | 17752.3 | +4.0% |
| p95 latency (ms) | 59959.5 | 49509.9 | **−17.4%** |
| Mean quality (0–5, LLM-as-judge) | 2.983 | 2.917 | −2.2% |
| Cache hit rate | 0.000 | 0.017 | 1 hit (q048) |

0 rows failed. Full breakdown: `eval_results/report.md`, `eval_results/baseline.json`, `eval_results/optimized.json`. Costs are the managed-API-equivalent of the local models at published vendor prices (arithmetic in `docs/tradeoffs.md`); actual Ollama spend is $0 for both arms.

Honest summary against goals (details in [`docs/tradeoffs.md`](docs/tradeoffs.md)):

- **G3 quality is a wash** — optimized scored −2.2% (2.983 → 2.917) on the judge, within run-to-run noise of the 95%-of-baseline goal.
- **G1 cost / G2 latency are latency-noise level, not met — because the router correctly refuses to use the small model here.** Measured retrieval top-scores on the golden set average 0.28 and sit below 0.75 for 59/60 queries, so PRD §13.6's weak-retrieval guard sends nearly everything to 8b. No small-model answers → no fallback → the cost/latency win of routing never engages on this set. Both arms are one 8b pass except one genuine cache hit (q048, sim 0.9315, $0, 4.6 s). The optimized p95 is −17.4% vs baseline and cost −6.8%, but the mechanisms that *actually* deliver ≥30%/≥40% — cache hits and confident-retrieval small routing — need a corpus or threshold setup where the router can fire. With cache-hit traffic and any non-CPU inference these flip; see the tradeoffs doc for the bounds of this claim.

## Limitations

- **Self-eval confound**: the judge (qwen3:8b) is the same family that generates large-model answers; deltas partly reflect judge preference, not user-facing quality.
- **Cache rarely fires on the eval set**: the golden set is mostly novel questions, so the cache engaged once (q048 ↔ q018 paraphrase, sim 0.9315). Exact/near-exact repeat traffic is where the cache wins; threshold calibration in `docs/cache.md`.
- **Local-CPU-only latency**: p50/p95 are laptop-CPU numbers, not representative of any hosted tier.
- Small golden set (60), one run, no variance beyond retries.

## Repo layout

```
src/gateway/        # API, cache, router, rag, llm, observability, db
eval/               # golden set, run_eval, judge, render_report, threshold_sweep
ingest/ingest.py    # corpus -> pgvector (idempotent)
dashboard/app.py    # Streamlit read-only view
supabase/migrations/# schema source of truth (0001_init, 0002_eval_runs)
docs/               # architecture, cache, routing, supabase, tradeoffs + PRD
```

## Docs

- [`docs/architecture.md`](docs/architecture.md) — components, request flow, config, deviations
- [`docs/cache.md`](docs/cache.md) — threshold calibration sweep, operating point 0.92
- [`docs/routing.md`](docs/routing.md) — router heuristic + fallback gate, measured behavior
- [`docs/supabase.md`](docs/supabase.md) — schema, migrations, indexes, connection notes
- [`docs/tradeoffs.md`](docs/tradeoffs.md) — what the numbers can and cannot claim, future work
- PRD: [`docs/RAG Cost & Latency Optimization Gateway.md`](docs/RAG%20Cost%20%26%20Latency%20Optimization%20Gateway.md)
