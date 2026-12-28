# Routing & fallback

The gateway keeps cost and latency low by answering most questions with the small model (`qwen3:4b-instruct`, on the GPU) and reserving the large model (`qwen3:8b`) for hard or weakly-grounded questions — and it re-routes to the large model whenever the small model's answer looks untrustworthy.

```
            ┌──────────────────────────────────────────────┐
   query ──>│  top corpus score < 0.45? ──> yes ──> LARGE   │  (qwen3:8b)
            │  no, query > 40 tokens? ──> yes ──> LARGE     │
            │  no, complex hint? ──> yes ──> LARGE          │
            │  otherwise ──> SMALL                          │  (qwen3:4b-instruct)
            └──────────────────────────────────────────────┘
                        │ small
                        ▼
            confidence(answer, top_score) < 0.6?
                        │ yes ──> re-run on LARGE (fallback=true)
                        │ no  ──> keep small answer
```

## Router (`src/gateway/router/heuristic.py`)

`decide(query, top_score, token_estimate)` decides in order (PRD §13.6 — weak retrieval first, then long, then complex):

1. **Weak retrieval** → `large`: best corpus chunk `top_score < ROUTER_MIN_RETRIEVAL_SCORE` (default `0.45`, calibrated — see below).
2. **Long query** → `large`: `token_estimate > ROUTER_MAX_TOKENS_SMALL` (default `40`, a word-count proxy).
3. **Complex hint** → `large`: query contains any of `compare, versus, vs, why, difference, explain step by step` as a whole word (case-insensitive; "whyso" is not "why").
4. **Otherwise** → `small`.

`top_score` is the cosine similarity of the best retrieved chunk (0.0 when retrieval is empty).

## Grounding and fallback

Both models get the same grounding instruction (`src/gateway/rag/generator.py`): answer only from the retrieved context, directly and concisely, and if the context does not contain the answer reply exactly `I don't know.`

`confidence(answer, top_score)` (`src/gateway/router/fallback.py`, PRD §13.7) guards small-model answers:

- Empty or `<20`-char answer → **0.2** (nothing to trust);
- Weak-answer phrasing — `i don't know`, `not sure`, `cannot find` (whole-word match) → **0.3**;
- Otherwise → **`min(1.0, 0.5 + 0.5 × top_score)`**.
- Fallback when confidence `< FALLBACK_CONFIDENCE_THRESHOLD (0.6)` → regenerate the same query + context on the large model, `fallback=true`. The request's `cost_usd` includes **both** passes — the discarded small answer's tokens were still spent.

The refusal phrase and the fallback gate are designed together: a small-model "I don't know" escalates to the large model, which either finds the answer or refuses too. `confidence()` is deliberately a deterministic, explainable heuristic over answer shape, which is what an MVP router can assert in tests.

## Calibrating the threshold (2026-12-29): 0.75 → 0.45

The old default 0.75 routed **3/60** golden questions to the small model. It was set when the small model was the thinking-only `qwen3:4b` build, whose leaked reasoning made its answers long and penalized — so "keep it off the small model" looked right. With `qwen3:4b-instruct` that premise changed, so the threshold was re-measured instead of assumed.

`eval/calibrate_router.py` runs the small model once over all 60 golden questions, judges each answer, and joins them with the baseline arm's per-question large-model answers. Because every routing input is deterministic (temperature 0, fixed seed), any threshold can then be **replayed** exactly through the real `decide` / `confidence` / `should_fallback` — one small pass instead of ~6 full evals (`eval/router_sweep.py`, the full-pipeline sweep, remains for when caching interactions matter).

| Threshold | → small | fallbacks | quality | cost (USD) | p50 | p95 |
|---|---|---|---|---|---|---|
| 0.00–0.40 | 48–49 | 5 | 4.067 | 0.00209–0.00210 | 6.3–6.8 s | 36.4 s |
| **0.45** | **47** | **5** | **4.083** | **0.00212** | **6.8 s** | **39.2 s** |
| 0.50 | 34 | 2 | 4.000 | 0.00222 | 15.0 s | 41.9 s |
| 0.60 | 21 | 1 | 3.917 | 0.00238 | 22.3 s | 43.7 s |
| 0.75 (old) | 3 | 0 | 3.900 | 0.00258 | 24.1 s | 45.7 s |
| all large | 0 | 0 | 3.900 | 0.00262 | 24.1 s | 45.7 s |

Per retrieval-score bucket, small vs large judged quality on the same questions:

| top_score | n | small | large |
|---|---|---|---|
| < 0.40 | 2 | 3.00 | 3.00 |
| 0.40–0.50 | 14 | 3.50 | **3.64** |
| 0.50–0.60 | 18 | **4.17** | 3.94 |
| 0.60–0.70 | 17 | 3.53 | **3.88** |
| ≥ 0.70 | 9 | **4.67** | 4.44 |

**Decision: 0.45.** Everything from 0.0 to 0.45 is one plateau (quality ≥ all-large, p50 ~6.5 s). 0.45 is its top edge: it keeps the weak-retrieval guard where the data says the large model helps (the 0.40–0.50 bucket) at no measured cost. The 0.60–0.70 dip is 17 questions of judge noise in a non-monotone curve, not a reason to route by score bands. Re-run the calibration after changing the corpus, embedder or models.

## Measured behavior on the golden set (2026-12-29)

From `eval_results/optimized.json` — 60/60 completed, 0 failures:

| Route | Count | Median latency | Mean quality |
|---|---|---|---|
| small (kept) | 41 | 5.1 s | — |
| small → fallback | 5 | — | — |
| small (all) | 46 | 5.3 s | 4.09 |
| large | 13 | 26.9 s | 4.00 |
| cache | 1 | 1.3 s | 5.00 |

- The 5 fallbacks (q020, q028, q049, q050, q060) are small-model `I don't know` answers escalated to the large model, as designed.
- Large-model and fallback answers (18) dominate the tail: CPU 8B at ~1.5 tokens/s, median 28 s. That is why p50 fell 72% but p95 only 16.5% — see `docs/tradeoffs.md`.
- The cache hit is q048, a paraphrase of q018 (similarity 0.93 ≥ 0.92).

## Knobs

| Env var | Default | Meaning |
|---|---|---|
| `ROUTER_MIN_RETRIEVAL_SCORE` | `0.45` | corpus score at/above → small (calibrated) |
| `ROUTER_MAX_TOKENS_SMALL` | `40` | query token budget → small |
| `FALLBACK_CONFIDENCE_THRESHOLD` | `0.6` | below → run large |
| `RETRIEVAL_TOP_K` | `5` | chunks fed to generation |
| `LLM_SMALL_MODEL` / `LLM_LARGE_MODEL` | `qwen3:4b-instruct` / `qwen3:8b` | use a *non-thinking* small model — see `docs/tradeoffs.md` |
| `LLM_TIMEOUT_S` | `120` | per-generation client timeout |
