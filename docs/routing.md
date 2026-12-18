# Routing & fallback

The gateway keeps cost and latency low by answering many questions with the small model (qwen3:4b) and reserving the large model (qwen3:8b) for hard questions — but it re-routes to the large model whenever the small model's answer looks untrustworthy.

```
            ┌─────────────────────────────────────────────┐
   query ──>│  complex-hint match?  ──> yes ──> LARGE      │  (qwen3:8b)
            │  no, top corpus score ≥ 0.75 ──> SMALL       │  (qwen3:4b)
            │  no, query ≤ 40 tokens ──> SMALL             │
            │  otherwise ──> LARGE                         │
            └─────────────────────────────────────────────┘
                        │ small
                        ▼
            confidence(answer, top_score) < 0.6?
                        │ yes ──> re-run on LARGE (fallback=true)
                        │ no  ──> keep small answer
```

## Router (`src/gateway/router/heuristic.py`)

`decide(query, top_score, token_estimate)` decides in order (PRD §13.6):

1. **Complex hint** → `large`. Query contains any of `summarize, compare, contrast, list all, explain, how to, why is, why does, in detail, step by step, differences between, relationship between, pros and cons` (case-insensitive substring).
2. **Confident retrieval** → `small`: best corpus chunk `top_score ≥ ROUTER_MIN_RETRIEVAL_SCORE` (default `0.75`). The retrieval grounding already answered the question.
3. **Tiny query** → `small`: `token_estimate ≤ ROUTER_MAX_TOKENS_SMALL` (default `40`, a word-count proxy).
4. **Otherwise** → `large` (default to accuracy when retrieval is weak and query is meaty).

`top_score` is the cosine similarity of the best retrieved chunk (0.0 when retrieval is empty).

## Fallback (`src/gateway/router/fallback.py`)

`should_fallback(answer, top_score)` guards small-model answers (PRD §13.7):

- `top_score < FALLBACK_CONFIDENCE_THRESHOLD (0.6)` → confidence 0 → fallback. Weak grounding never passes.
- Confidence starts at 1.0 and is discounted:
  - **−0.4** if the answer has fewer than 5 words (too terse to trust);
  - **−0.5** if the answer matches a weak-answer pattern — `cannot, can't, unable, unknown, unclear, not sure, insufficient, does not … specified, could not find, no information`.
- Fallback when confidence `< 0.6` → regenerate the same query+context on the large model, `fallback=true`.

`confidence()` is deliberately *not* grounded on a probability model — it is a deterministic, explainable heuristic over answer shape, which is what an MVP router can assert in tests.

## Measured behavior on the golden set (local CPU)

From `eval_results/optimized.json` (60 queries, 5 excluded due to failures — see README):

| Route | Count | Median latency | note |
|---|---|---|---|
| small, no fallback | 6 | 39.3 s | high-quality short answers |
| small → large fallback | 42 | 53.1 s | weak/terse answers re-run on 8b |
| large | 8 | 36.2 s | complex or weak-retrieval queries |

- Fallback rate 70% — the small model (4b, CPU) produces terse or hedged answers for most of the golden set, which the confidence gate correctly escalates.
- The flat 30–53 s per-query latencies are dominated by CPU-only generation (4b at ~30 s, 8b at ~50 s), *not* by routing overhead.
- Because fallback doubles generation for the majority of requests, optimized p50/p95 came out *worse* than baseline on this machine. This is an honest limitation of running all-local CPU — see `docs/tradeoffs.md`.

## Knobs

| Env var | Default | Meaning |
|---|---|---|
| `ROUTER_MIN_RETRIEVAL_SCORE` | `0.75` | corpus-score at/above → small |
| `ROUTER_MAX_TOKENS_SMALL` | `40` | query token budget → small |
| `FALLBACK_CONFIDENCE_THRESHOLD` | `0.6` | below → run large |
| `RETRIEVAL_TOP_K` | `5` | chunks fed to generation |
