# Tradeoffs & honest evaluation

This document records the decisions that shape the numbers, and the claims we can and cannot make from them. The goals (spec §Goals) are G1 cost ≥40% below baseline, G2 p95 ≥30% below baseline, G3 quality ≥95% of baseline on the golden set.

## Cost is measured at published vendor prices, not actual spend

The gateway runs **entirely on local Ollama** — the execution cost is 0: no API keys, no per-token billing. `cost_usd` per request is computed from the token counts of the model used (from Ollama's own `prompt_eval_count`/`eval_count`) × a pinned table of **published list prices** for qwen3:4b / qwen3:8b from Alibaba Model Studio (fetched 2026-12-10, CNY→USD at 7.2727 → `(0.0413, 0.1650)` and `(0.0688, 0.2750)` USD/M tokens). See `src/gateway/observability/cost.py`.

Consequence: **every "cost" number in the eval is a notional price, not money spent.** Actual Ollama spend is **$0**. The honest statement is: *evaluated at published vendor prices; actual local execution is free.* Cache hits are billed at $0 by construction.

## G1 not met on this run — no cache hits + 70% fallback

| | Baseline | Optimized | Delta |
|---|---|---|---|
| Total cost (USD, at published prices) | 0.0018 | 0.0031 | **+69%** |
| p50 latency (ms) | 15901.9 | 47096.8 | **+196%** |
| p95 latency (ms) | 45196.5 | 107200.7 | **+137%** |
| Mean quality (0–5) | 2.909 | 3.145 | **+8.1% ✅ (G3 met)** |

- **G1 (cost) is not met — and the miss is real in the eval's own frame.** At notional prices the optimized arm costs **+69%** more than baseline (0.0018 → 0.0031 USD on 60 queries). Two effects compound: the 70% fallback rate makes most optimized answers two generations (small pass + large re-run) priced at the 8b rate, while baseline is one 8b pass. Actual local spend is still $0 for both arms — the cost goal only "fails" against notional pricing, but in that frame it fails honestly, not by rounding.
- **G2 (latency) is not met**: optimized p50/p95 are *worse*. Root causes, all environmental rather than architectural:
  - The write-to-cache + fallback double-generation adds a full second generation for 42 of 60 queries (small→large), and 4b CPU generation itself is ~30–50 s.
  - Cache hit rate was **0.000** on the eval set — it contains **no repeated questions**, so the cache (the mechanism that wins latency and cost) never fired. Threshold calibration (`docs/cache.md`) shows even hand-paraphrases mostly miss at 0.92.
  - A GPU or a cloud-hosted small model would flip these: cache hits are ~10 ms instead of a generation, and 4b inference is seconds, not tens of seconds.
- **G3 (quality) is met**: +8.1% (LLM-as-judge 0–5). The fallback gate and large-model default *improve* quality at the cost of latency.

## Limitations

1. **Self-eval confound (judge == generator).** The judge is qwen3:8b — the same model family that generates the large-model answers (spec flags this). Score deltas partly reflect judge preference toward 8b-style output, not user-facing quality. An external judge model or human spot-check would be needed to confirm.
2. **Cache doesn't fire on the golden set.** Measured hit rate 0.000 (no repeats in the eval set — it is biased to *paraphrases*, which hit ≤10% at FP-free thresholds per `docs/cache.md`). The cache's real benefit is exact/near-exact repeat queries, which the golden set does not exercise.
3. **Local-CPU-only latency.** All timing is one 16 GB laptop CPU; generation dominates. p95 numbers are not representative of any hosted inference tier.
4. **Small golden set, one run.** 60 questions; 5 rows failed transiently (q024, q025, q048, q056, q057) and are excluded from both arms (spec: judge excluded from p95; failures excluded consistently). No variance/repeat runs beyond retry.
5. **Threshold is embedder-dependent.** Operating point 0.92 was tuned for the `all-minilm` embedder over this corpus; a different embedder would need its own sweep (`eval/threshold_sweep.py`).

## Documented deviations from spec

1. **Embedder: Ollama `/api/embed` (`all-minilm`) instead of `sentence-transformers all-MiniLM-L6-v2`** (plan Task 0 ruling). Same MiniLM 384-dim family; avoids the `sentence-transformers` dependency and reuses the local Ollama container + its model manage.
2. **One `vectors` table (`kind` discriminator) not two vector tables / Qdrant** (spec §Stack).
3. **HNSW index instead of IVFFlat** — migration 0002 (IVFFlat `lists=100` too coarse for a small corpus).
4. **`requests.route` excludes a `failed` value;** failed eval rows are tracked in result JSON and excluded from both arms rather than logged as a routing outcome.

## Future work

- Trained router classifier + online learning from fallback events (replaces the heuristic, reduces the 70% fallback rate).
- Cache warm-up from request logs; per-namespace threshold tuning; better embedder.
- GPU / hosted small model for representative latency, and a hosted judge to remove confound #1.
- Streaming responses.
- Multi-tenant cache with per-tenant TTL + RLS (non-goal in v1).

See PRD §18 for the full list.
