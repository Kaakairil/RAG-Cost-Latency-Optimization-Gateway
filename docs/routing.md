# Routing & fallback

The gateway keeps cost and latency low by answering many questions with the small model (qwen3:4b) and reserving the large model (qwen3:8b) for hard questions — but it re-routes to the large model whenever the small model's answer looks untrustworthy.

```
            ┌──────────────────────────────────────────────┐
   query ──>│  top corpus score < 0.75? ──> yes ──> LARGE   │  (qwen3:8b)
            │  no, query > 40 tokens? ──> yes ──> LARGE     │
            │  no, complex hint? ──> yes ──> LARGE          │
            │  otherwise ──> SMALL                          │  (qwen3:4b)
            └──────────────────────────────────────────────┘
                        │ small
                        ▼
            confidence(answer, top_score) < 0.6?
                        │ yes ──> re-run on LARGE (fallback=true)
                        │ no  ──> keep small answer
```

## Router (`src/gateway/router/heuristic.py`)

`decide(query, top_score, token_estimate)` decides in order (PRD §13.6 — weak retrieval first, then long, then complex):

1. **Weak retrieval** → `large`: best corpus chunk `top_score < ROUTER_MIN_RETRIEVAL_SCORE` (default `0.75`). Without confident grounding the small model would hallucinate.
2. **Long query** → `large`: `token_estimate > ROUTER_MAX_TOKENS_SMALL` (default `40`, a word-count proxy).
3. **Complex hint** → `large`: query contains any of `compare, versus, vs, why, difference, explain step by step` (case-insensitive substring).
4. **Otherwise** → `small` (the cheap default only when retrieval is confident, query is short, and no complex phrasing appears).

`top_score` is the cosine similarity of the best retrieved chunk (0.0 when retrieval is empty).

## Fallback (`src/gateway/router/fallback.py`)

`confidence(answer, top_score)` guards small-model answers (PRD §13.7):

- Empty or `<20`-char answer → **0.2** (nothing to trust);
- Weak-answer phrasing — `i don't know`, `not sure`, `cannot find` (whole-word match) → **0.3**;
- Otherwise → **`min(1.0, 0.5 + 0.5 × top_score)`**.
- Fallback when confidence `< FALLBACK_CONFIDENCE_THRESHOLD (0.6)` → regenerate the same query+context on the large model, `fallback=true`.

`confidence()` is deliberately *not* grounded on a probability model — it is a deterministic, explainable heuristic over answer shape, which is what an MVP router can assert in tests.

## Measured behavior on the golden set (local CPU)

From `eval_results/optimized.json` (60 queries, 3 failed rows — q051 Ollama >60 s timeout, q001/q021 Supabase connect timeouts — excluded; fixed 13.6/13.7 behavior):

| Route | Count | Median latency | note |
|---|---|---|---|
| large | 49 | ~26 s | weak retrieval (<0.75) or long/complex queries |
| cache | 6 | ~3.2 s | q002, q008, q010, q023, q031, q048 — served at $0, see `docs/cache.md` |
| small | 2 | ~25 s | q018, q033 — both judge **5.0**, see below |

- The small model still barely engages: measured retrieval top-score on the golden set averages **0.28** and is below 0.75 for ~59/60 queries (a few are exactly 0.0 — empty retrieval). So PRD §13.6 step 1 correctly routes almost everything to the large model. But this run had **2 legitimate small-model answers** — q018 (21.9 s, $0.000086, score **5.0**) and q033 (28.6 s, $0.000090, score **5.0**): short, confident-retrieval questions that cleared the floor and produced top-quality answers at 4b cost. That is the routing mechanism working, not a dormant path.
- Fallback rate **0** — the two small answers both scored high enough that no escalation fired. The gate is unit-tested against weak answers (`tests/unit/test_fallback.py`) and smoke-tested end-to-end.
- The cache fired 6 times (q002, q008, q010, q023, q031, q048) at **$0 in ~3.1–3.5 s** vs a fresh ~24 s generation. q048 is a paraphrase of q018; similarity 0.9315 ≥ 0.92 threshold.
- The flat ~7–111 s per-query latencies are dominated by CPU-only 8b generation, *not* by routing overhead. Fix 2.8's 60 s client cap kills the longest 8b generations (q051 here; q017 too in baseline), a documented ceiling — see `docs/tradeoffs.md`.
- With the cheap mechanisms active, the optimized arm now shows −5.8% cost, −4.9% p95, +1.3% quality over baseline on the shared query set. See `docs/tradeoffs.md`.

## Why the threshold stays at 0.75 (fix 1.3 — no sweep run)

`eval/router_sweep.py` sweeps `ROUTER_MIN_RETRIEVAL_SCORE` across 0.55–0.8 by running the golden set through the real pipeline per threshold (route splits, cost, p95). It is **evidence-gated**: the Task 1 embedder verdict (`docs/cache.md`) measured all-minilm / nomic-embed-text / bge-m3 over the golden set and found **57–59 of 60 queries below the 0.75 floor under every embedder**. Low top_score is a corpus-space property (query phrasing and chunk text share little surface), not an embedder artifact — so there is no threshold value that routes more queries to small-model while the corpus is embedded with `all-minilm` at 384-dim. Lowering the default would reproduce the pre-fix 70% fallback / +69% cost bug (13.6/13.7 restore in tradeoffs.md).

**Decision: accept 0.75, do not lower it.** The sweep is the tool for the recorded upgrade path: migrate `vectors.embedding` to `vector(768)`, re-embed the corpus with `nomic-embed-text` (the one candidate that materially raised mean top_score, 0.56 → 0.72), then run the sweep and move the default only if a measured point beats 0.75 on cost with fallback rate at/below the pre-fix baseline. Until then `ROUTER_MIN_RETRIEVAL_SCORE` stays 0.75 in `config.py` and `.env.example`.

## Knobs

| Env var | Default | Meaning |
|---|---|---|
| `ROUTER_MIN_RETRIEVAL_SCORE` | `0.75` | corpus-score at/above → small |
| `ROUTER_MAX_TOKENS_SMALL` | `40` | query token budget → small |
| `FALLBACK_CONFIDENCE_THRESHOLD` | `0.6` | below → run large |
| `RETRIEVAL_TOP_K` | `5` | chunks fed to generation |
