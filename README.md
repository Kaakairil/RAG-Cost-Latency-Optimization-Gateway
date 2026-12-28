# RAG Cost & Latency Optimization Gateway

[![CI](https://github.com/Kaakairil/RAG-Cost-Latency-Optimization-Gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Kaakairil/RAG-Cost-Latency-Optimization-Gateway/actions/workflows/ci.yml)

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
#    make migrate  (applies 0001…0006 via SUPABASE_DB_URL), Supabase SQL editor, or: supabase db push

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

## Results (golden set, 60 queries, local CPU — 2026-12-26)

Post-fix rerun (Tasks 0–9 applied, including fixes 2.4/2.8/2.7). Baseline n=58 (2 rows failed: q017/q051 — 8b CPU generations >60 s hitting the fix 2.8 client timeout), optimized n=57 (3 failed: q051 on the same cap, q001/q021 on Supabase connect timeouts during a flaky window). Both arms compared on their completed rows.

| Metric | Baseline | Optimized | Delta |
|---|---|---|---|
| Total cost (USD, at published vendor prices) | 0.0026 | 0.0024 | **−5.8%** |
| p50 latency (ms) | 27348.8 | 26530.7 | −3.0% |
| p95 latency (ms) | 51322.3 | 48785.6 | **−4.9%** |
| Mean quality (0–5, LLM-as-judge) | 3.914 | 3.965 | +1.3% |
| Cache hit rate | 0.000 | 0.105 | 6 cache hits |

Full breakdown is written locally to `eval_results/report.md`, `baseline.json` and `optimized.json` (generated output, gitignored — rerun the eval to reproduce). Costs are the managed-API-equivalent of the local models at published vendor prices (arithmetic in `docs/tradeoffs.md`); actual Ollama spend is $0 for both arms.

Honest summary against goals (details in [`docs/tradeoffs.md`](docs/tradeoffs.md)):

- **For the first time, the routing + cache mechanisms fire on the golden set**: 2 small-model answers (q018, q033 — both scored **5.0**) and **6 cache hits** (q002, q008, q010, q023, q031, q048, all $0, ~3 s). This is a direct consequence of the post-fix order: cache lookup, and the couple of queries whose retrieval cleared the 0.75 floor, now actually get served cheaply instead of always being re-run on 8b.
- **G1 cost / G2 p95 still not met (≥40% / ≥30%) — same eval-set reason as before, now sharper.** Most golden queries are novel and weakly-grounded (`top_score < 0.75`), so `decide` correctly sends them to 8b; the small+fallback path engages only where the corpus grounds the question. The mechanism-level deltas that now appear (−5.8% cost, −4.9% p95) come from those cache hits and 2 small answers, not from routing the bulk. The ≥30/40% goals need cache-hit-heavy or confidently-grounded traffic — see `docs/tradeoffs.md` for the bounds.
- **New post-fix finding**: fix 2.8's shared 60 s httpx client timeout (previously a 240 s per-call limit) kills the longest 8b CPU generations — q051 in both arms, q017 in baseline (it finished at 55.5 s in the optimized arm, just under the cap). On this laptop that's a real latency ceiling for the large model; it does not affect correctness of served answers.
- **G3 quality is a wash** — optimized scored +1.3% (3.914 → 3.965), comfortably at baseline.

## Limitations

- **Self-eval confound**: the judge (qwen3:8b) is the same family that generates large-model answers; deltas partly reflect judge preference, not user-facing quality.
- **Cache still fires thinly**: the golden set is mostly novel questions; the cache engaged 6 times (default `CACHE_SIM_THRESHOLD=0.92`, q048 plus five near-exact repeats), all $0 and ~3 s. Exact/near-exact repeat traffic is where the cache wins; threshold calibration in `docs/cache.md`.
- **Supabase flakiness during this run**: a ~50-min window of periodic connect timeouts (21 s each) dropped rows in both arms; the run was resumed to completion and failed rows excluded. `run_eval.py` now records results locally regardless of DB state and retries failed rows on resume.
- **Local-CPU-only latency**: p50/p95 are laptop-CPU numbers, not representative of any hosted tier. Fix 2.8's 60 s client cap also bounds the longest 8b CPU generations.
- Small golden set (60), one run, no variance beyond retries.

## Repo layout

```
src/gateway/        # API, cache, router, rag, llm, observability, db
eval/               # golden set, run_eval, judge, render_report, threshold_sweep
ingest/ingest.py    # corpus -> pgvector (idempotent)
dashboard/app.py    # Streamlit read-only view
supabase/migrations/# schema source of truth (0001_init … 0006_widen_eval_cost_precision)
docs/               # architecture, cache, routing, supabase, tradeoffs + PRD
```

## Docs

- [`docs/architecture.md`](docs/architecture.md) — components, request flow, config, deviations
- [`docs/cache.md`](docs/cache.md) — threshold calibration sweep, operating point 0.92
- [`docs/routing.md`](docs/routing.md) — router heuristic + fallback gate, measured behavior
- [`docs/supabase.md`](docs/supabase.md) — schema, migrations, indexes, connection notes
- [`docs/tradeoffs.md`](docs/tradeoffs.md) — what the numbers can and cannot claim, future work
- PRD: [`docs/RAG Cost & Latency Optimization Gateway.md`](docs/RAG%20Cost%20%26%20Latency%20Optimization%20Gateway.md)
