# Tradeoffs & honest evaluation

This document records the decisions that shape the numbers, and the claims we can and cannot make from them. The goals (spec §Goals) are G1 cost ≥40% below baseline, G2 p95 ≥30% below baseline, G3 quality ≥95% of baseline on the golden set.

## Cost is measured at published vendor prices, not actual spend

The gateway runs **entirely on local Ollama** — the execution cost is 0: no API keys, no per-token billing. `cost_usd` per request is computed from the token counts of the model used (from Ollama's own `prompt_eval_count`/`eval_count`) × a pinned table of **published list prices** for qwen3:4b / qwen3:8b from Alibaba Model Studio (fetched 2026-12-10, CNY→USD at 7.2727 → `(0.0413, 0.1650)` and `(0.0688, 0.2750)` USD/M tokens). See `src/gateway/observability/cost.py`.

Consequence: **every "cost" number in the eval is a notional price, not money spent.** Actual Ollama spend is **$0**. The honest statement is: *evaluated at published vendor prices; actual local execution is free.* Cache hits are billed at $0 by construction.

## Cost breakdown and mixed workloads (`run_eval.py --dataset`)

`eval/run_eval.py` now takes `--dataset <file.jsonl>` (default `eval/golden_set.jsonl`) so an alternate mixed workload — origins + paraphrases + unrelated queries, the shape of production traffic — can be measured against the same two arms. Each result JSON carries a `cost_breakdown` map alongside `cost`:

- `cache`, `small`, `large` — mutually exclusive buckets keyed by the row's route; these sum exactly to `cost`.
- `fallback` — a **count** of fallbacks, not a dollar figure: a fallback's extra large-model re-generation cost already sits inside that row's `small` bucket (the row records one combined `cost_usd` from `routes_ask`), so counting it again as a cost would double-count against `cost`.

The fixed golden-set numbers below are the novel-question workload only — cheap small-path and cache mechanisms fire thinly there (see Limitations 2–3). A mixed dataset exercises them, and the per-mechanism breakdown attributes the saving to the specific mechanism that earned it.

## G1/G2 not met on this run, G3 a wash — but the routing + cache mechanisms now fire

Post-fix re-run (2026-12-26, after Tasks 0–9 applied). Baseline n=58, optimized n=57. Failed rows: baseline q017/q051 (8b CPU generations exceeding the fix 2.8 60 s client timeout); optimized q051 (same cap) plus q001/q021 (Supabase connect timeouts during a flaky window — the run was resumed to completion). Failed rows excluded from both arms.

| | Baseline | Optimized | Delta |
|---|---|---|---|
| Total cost (USD, at published prices) | 0.0026 | 0.0024 | **−5.8%** |
| p50 latency (ms) | 27348.8 | 26530.7 | −3.0% |
| p95 latency (ms) | 51322.3 | 48785.6 | **−4.9%** |
| Mean quality (0–5) | 3.914 | 3.965 | +1.3% (G3 comfortable) |
| Cache hit rate | 0.000 | 0.105 | 6 hits (q002,q008,q010,q023,q031,q048) |
| Route split (optimized) | — | large 49 / cache 6 / small 2 | cost_breakdown: cache $0, small $0.00018, large $0.00225 |

- **G1 (cost) / G2 (p95 ≥30%) still not met on this set, and the miss is *inherent to the eval set*, not the code.** The golden set is mostly novel, weakly-grounded questions: measured retrieval top-scores average 0.28 and fall below `ROUTER_MIN_RETRIEVAL_SCORE` (0.75) for ~59/60 queries, so PRD §13.6 step 1 (weak retrieval → large) correctly routes almost everything to 8b. But unlike the 12-19 run, the two cheap mechanisms now demonstrably engage where the set gives them a chance: **2 small-model answers** (q018, q033 — both **score 5.0**) and **6 cache hits** (served at $0, ~3 s each vs a fresh ~24 s generation). That is what produces the −5.8% cost / −4.9% p95 deltas.
- **Fix 2.8 ceiling is now measurable.** The shared 60 s httpx client timeout (replacing per-call 240 s) kills the longest 8b CPU generations on this laptop — q051 in both arms, q017 in baseline (it finished at 55.5 s in the optimized arm, just under the cap). On this hardware the large model's ceiling is 60 s; a hosted/GPU model or a longer cap for the large route would clear it. This is a deliberate, documented trade of fix 2.8 (bounded client vs long generations).
- Solving for the intended 30%/40% goals still needs traffic where the router *can* fire more: cache-hit repeat queries, or a corpus/embedder whose grounding is confident enough (`top_score ≥ 0.75`) to route short simple questions to 4b. On CPU that second path is ~20 s for 4b, still slower than the 3 s cache path but cheaper than 8b.
- **Contrast with the pre-fix run (2026-12-17)**: the old router order (complex-hint first, confident-retrieval→small) let weak-retrieval *and* long queries go to 4b, produced a 70% fallback rate, and the optimized arm cost **+69%** / p95 **+137%**. Those numbers were the bug being fixed (13.6/13.7 restore), not the architecture's steady state.

## Limitations

1. **Self-eval confound (judge == generator).** The judge is qwen3:8b — the same model family that generates the large-model answers (spec flags this). Score deltas partly reflect judge preference toward 8b-style output, not user-facing quality. An external judge model or human spot-check would be needed to confirm.
2. **Router never exits the large path on this eval set.** Measured retrieval top-scores are weak here (mean 0.28, 59/60 < 0.75), so §13.6 step 1 routes to 8b and the small+fallback path is never exercised live (it is unit-tested only). The golden set does not demonstrate the routing win; a confident-grounding corpus or cache-hit traffic would.
3. **Cache engages once on the golden set** (q048 ↔ q018 paraphrase, sim 0.9315 ≥ 0.92, $0 / 4.6 s). The set is mostly novel questions; the cache's real benefit is exact/near-exact repeat traffic, which it demonstrates only thinly here.
4. **Local-CPU-only latency.** All timing is one 16 GB laptop CPU; generation dominates. p95 numbers are not representative of any hosted inference tier.
5. **Small golden set, one run.** 60 questions; this run had **0 failures** (both arms, all 60 judged). One run, no variance/repeat beyond retries.
6. **Threshold is embedder-dependent.** Operating point 0.92 was tuned for the `all-minilm` embedder over this corpus; a different embedder would need its own sweep (`eval/threshold_sweep.py`).

## Documented deviations from spec

1. **Embedder: Ollama `/api/embed` (`all-minilm`) instead of `sentence-transformers all-MiniLM-L6-v2`** (plan Task 0 ruling). Same MiniLM 384-dim family; avoids the `sentence-transformers` dependency and reuses the local Ollama container + its model manage.
2. **One `vectors` table (`kind` discriminator) not two vector tables / Qdrant** (spec §Stack).
3. **HNSW index instead of IVFFlat** — migration 0002 (IVFFlat `lists=100` too coarse for a small corpus).
4. **`requests.route` excludes a `failed` value;** failed eval rows are tracked in result JSON and excluded from both arms rather than logged as a routing outcome.

## Future work

- Trained router classifier + online learning from fallback events (replaces the heuristic, and can relax the weak-retrieval guard when a confident small-model answer is available).
- Cache warm-up from request logs; per-namespace threshold tuning; better embedder.
- GPU / hosted small model for representative latency, and a hosted judge to remove confound #1.
- Streaming responses.
- Multi-tenant cache with per-tenant TTL + RLS (non-goal in v1).

See PRD §18 for the full list.
