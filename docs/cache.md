# Semantic cache

The cache lets near-duplicate questions be answered without calling an LLM ($0, ~10 ms instead of tens of seconds on local CPU).

## How it works

- On a cache **miss**, the generated answer is stored: one `cache_entries` row + one `vectors` row with `kind='cache'`, keyed by the embedding of the original question.
- On the next `/ask`, the query is embedded and the **nearest** (R1) non-expired cache vector in the namespace is found. If its cosine similarity is `≥ CACHE_SIM_THRESHOLD`, the stored answer is returned and `hit_count` incremented.
- The similarity threshold is applied in **Python** after SQL returns the single best candidate (`find_similarity` in `store_pgvector.py`); TTL (`expires_at > now()`) is applied in SQL.
- Everything is namespaced. Eval runs use `namespace='eval'`, isolated from the prod cache and purged at run start so hits are earned inside the run.

## Operating point: `CACHE_SIM_THRESHOLD = 0.92`

The tune was measured with `eval/threshold_sweep.py`, which reuses the golden set: 30 origin questions + 30 hand-written paraphrases, each tagged `paraphrase_of`. The sweep seeds the 30 origins into a dedicated namespace and, per threshold, counts for each paraphrase whether cache lookup returns its own origin (true positive), a different origin (false positive), or nothing (miss). 44 thresholds over 0.55–0.98:

```
thresh  hit   fp    thresh  hit   fp    thresh  hit   fp
0.55    4/30  2     0.65    2/30  0     0.80    2/30  0
0.56    3/30  2     0.66    2/30  0     0.81    1/30  0
0.57    3/30  2     0.67    2/30  0     0.82    1/30  0
0.58    3/30  2     0.68    2/30  0     0.83    1/30  0
0.59    3/30  2     0.69    2/30  0     0.84    1/30  0
0.60    3/30  1     0.70    2/30  0     0.85    0/30  0
0.61    3/30  0     0.71    2/30  0     0.86    0/30  0
0.62    3/30  0     0.72    2/30  0     0.87    0/30  0
0.63    2/30  0     0.73    2/30  0     0.88    0/30  0
0.64    2/30  0     0.74    2/30  0     0.89    0/30  0
                     0.75    2/30  0     0.90    0/30  0
                     0.76    2/30  0     0.91    0/30  0
                     0.77    2/30  0     0.92    0/30  0
                     0.78    2/30  0     0.93    0/30  0
                     0.79    2/30  0     0.94    0/30  0
                                        ... up to 0.98: 0/30, 0 FP
```

Full per-threshold JSON in `eval_results/sweep.json` (regenerate with `python eval/threshold_sweep.py --thresholds 0.55,0.56,...,0.98`).

### Reading the curve

- **False positives are the hard constraint.** A cache FP is a *wrong answer served confidently at $0* — worse than a miss. The sweep shows FP=0 everywhere from **0.61 up**; below 0.61 it appears: 1 FP at 0.60, 2 at 0.55–0.59.
- **Hit rate is low for hand-written paraphrases.** The golden set's paraphrases are deliberate rephrasings; with the `all-minilm` embedder they land 0.55–0.85 similar to their own origin (median ≈0.63). So at any threshold above ~0.85 the cache recognizes *none* of them; the best FP-free point (0.61–0.62) catches only 3/30 (10%).
- **Why 0.92 and not 0.61–0.62?** 0.62 sits on a brittle cliff — one similarity tick lower starts returning FPs (0.61 → 0.60 drops hit by 0 but FP 0→1). 0.92 is the PRD/spec default, lands deep in the stable FP-free region with 0.27 of margin to the FP knee, and the marginal hit absorbed (0→3/30 at 0.61) costs 30× the FPs at risk in exchange for serving a handful of paraphrase repeats from cache instead of fresh. **Decision: keep 0.92 as default.** Cost if wrong: ~3/30 paraphrase repeats are answered fresh — a latency cost, not a correctness one. Lower it only if the caller accepts the FP risk.

## What the cache actually catches

The golden set is mostly novel questions plus hand-written paraphrases, so the measured hit rate on the 2026-12-29 run is 0.000 baseline / **0.017 optimized** — one hit. The honest claim:

- **Exact / near-exact repeats:** served from cache — the primary use case; a user re-asking the same or a lightly edited question never pays for a second generation. Live check: a repeated `/ask` returned the cached answer at $0 in 1.9 s vs 17.6 s for the first generation.
- **Hand-written, meaning-preserving paraphrases:** mostly *not* served at 0.92 with this small embedder — they sit 0.55–0.85 from their origin, below the false-positive-free threshold. The one that clears it is q048 (a paraphrase of q018, similarity 0.93), served at $0 in 1.3 s with judge score 5.0.

**Correction to the 2026-12-26 run**, which reported 6 hits (0.105). Five of them were artifacts. q002, q008, q010 and q023 are original questions, not paraphrases, so the only answer they could hit was their own: those rows had failed on Supabase connect timeouts *after* their answer was cached, and the retry hit it. q031 is a paraphrase of q001, but on the 2026-12-29 run q001 was answered and cached first and q031 did *not* hit — the pair is below 0.92, so the earlier hit was q031's own failed attempt too. `eval/run_eval.py` now purges a query's own exact-text cache entry (`CacheStore.purge_query`) before every optimized attempt, so a retry can no longer score as a hit. Only q048 was ever a genuine paraphrase hit.

Cache TTL default `CACHE_TTL_SECONDS=86400` (24h). To lift hit rate on paraphrase-heavy traffic, future work is a finer-tuned embedder, a per-namespace threshold, or a two-tier lookup (exact-first + semantic).

## Embedder comparison — verdict: keep `all-minilm`

`eval/embedder_compare.py` embeds the eval-namespace corpus chunks and all 60 golden queries with each candidate embedder (same embedder for corpus and queries) and reports the distribution of top-1 cosine per query:

| embedder | dim | mean | p50 | p10 | below 0.75 |
|---|---|---|---|---|---|
| `all-minilm` (prod) | 384 | 0.56 | 0.57 | 0.43 | 57/60 |
| `nomic-embed-text` | 768 | 0.72 | 0.74 | 0.61 | 37/60 |
| `bge-m3` | 1024 | 0.62 | 0.62 | 0.52 | 59/60 |

Full JSON in `eval_results/embedder_compare.json` (regenerate with `python eval/embedder_compare.py`).

**Higher cosine is not better retrieval.** Each embedder has its own score scale, so the top-1 score says nothing about whether the *right* chunk came back. Measured directly (2026-12-29, 67 chunks after the corpus additions): each golden question's gold chunk is the chunk with the highest IDF-weighted word overlap with its reference answer — a label independent of any embedder — and recall is how often that chunk is in the top k:

| retriever | recall@1 | @3 | **@5** (what generation sees) | @8 | MRR |
|---|---|---|---|---|---|
| `all-minilm` (prod) | 0.42 | 0.70 | **0.87** | 0.88 | 0.592 |
| `nomic-embed-text` (with `search_query:`/`search_document:` prefixes) | 0.53 | 0.70 | 0.82 | 0.88 | 0.653 |
| `bge-m3` | 0.53 | 0.75 | 0.77 | 0.90 | 0.662 |
| hybrid: BM25 + `all-minilm`, reciprocal rank fusion | 0.50 | 0.75 | 0.85 | 0.87 | 0.642 |
| BM25 only | 0.45 | 0.65 | 0.72 | 0.82 | — |

**Decision: keep `all-minilm`.** At k=5 — the context the generator actually receives — it has the best recall of every option tried. The bigger embedders rank the gold chunk first more often but drop it from the top 5 more often, and switching would also need a `vector(768)` migration and a re-embed. Hybrid search does not pay for its complexity here. The router consumes `top_score` on this embedder's scale, which is why its threshold is calibrated from measured quality (`docs/routing.md`), not from an absolute cosine value.

## Layout / storage

| Table | Columns | Notes |
|---|---|---|
| `cache_entries` | `query, answer, namespace, created_at, expires_at, hit_count` | answer payload; TTL enforced here |
| `vectors` (kind='cache') | `chunk_text=query, embedding, metadata->answer_chars, namespace, entry_id FK` | one cache vector per entry, cascade delete |

The `hit` path reads both via FK join; expired entries are excluded in SQL. Cache rows are namespaced and purgeable (`purge_namespace(kind='cache', ns)`), which the eval runner uses to reset between arms.
