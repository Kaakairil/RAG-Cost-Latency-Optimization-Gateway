# Fix-Plan Execution — RAG Cost & Latency Optimization Gateway

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the 2026-12-19 Fix Plan (18 items 0.1–3.4, grouped PR-1..PR-5) against the shipped MVP — fix the bugs verified live against code + Supabase, then re-run the eval to confirm the cost/latency story holds. Work is verified-or-dead: two plan hypotheses (1.1 chunk truncation, 2.4 generate unify) were checked against live data and re-scoped below.

**Architecture:** Fixes land across five files of schema (`supabase/migrations/0003..0005`), the serve path (`src/gateway/api/routes_ask.py`, `cache/store_pgvector.py`, `router/heuristic.py`), the eval harness (`eval/run_eval.py`, `threshold_sweep.py`), config (`src/gateway/config.py`), and docs. Order follows the plan's "3 things first" (0.1, 1.1, 1.2) then P0 bugs (0.2–0.5), then the rest. Each task ends runnable and independently testable; schema tasks apply migrations to live Supabase via MCP and to `Makefile` via SQL files.

**Tech Stack:** SQLAlchemy 2 sync + psycopg3, FastAPI, pgvector (`Vector(384)`), Ollama (`all-minilm-l6-v2` embed, `qwen3:4b`/`qwen3:8b` gen, judge `qwen3:8b`), pytest. No torch. Free/local models only; list vendor prices are notional baseline.

**Spec:** Fix Plan working doc (2026-12-19, "in progress"), recovered verbatim at compaction. Original MVP plan: `docs/superpowers/plans/2026-12-08-rag-gateway-mvp.md`; PRD: `docs/RAG Cost & Latency Optimization Gateway.md`.

## Verified corrections (from live evidence, recorded before Task 1)

- **0.3 CONFIRMED LIVE:** `vectors` has both `idx_vectors_embedding` (ivfflat, lists=100, from 0001) and `idx_vectors_embedding_hnsw` (m=5, from 0002) — 0002's `DROP INDEX idx_vectors_embedding_ivf` dropped a name that never existed. Migration 0004 (below) drops the leftover `idx_vectors_embedding` cleanly.
- **1.1 PREMISE DEAD:** corpus chunks max 496 chars / avg 294, none >1000 — all-minilm truncation cannot explain mean top_score 0.28. The fix pivots to the plan's fallback option D: a controlled embedder comparison (nomic-embed-text, bge-m3) against the golden set, router threshold held fixed, before any threshold sweep. Do NOT lower `router_min_retrieval_score` — that reproduces the pre-fix 70% fallback / +69% cost.
- **2.4 REFACTOR-ONLY:** `OllamaClient.generate` defaults already equal `routes_ask.py`'s `generate()` wrapper values (temp 0, seed 42, top_p 0.9, top_k 40). Task just deletes the redundant wrapper; no behavior change.
- **2.6 PARTIALLY DONE:** `run_eval.py` already writes `"failed": route == "failed"` in checkpoint rows (L145). Remaining: drop failed rows from final JSON aggregates/rows (render_report already excludes them).

## Global Constraints

- Commit + push **one file per commit**, as `Wildan akmal <wildankhairillah1226@gmail.com>` — **no** Claude author/committer, **no** `Co-Authored-By`, **no** "Generated with Claude Code". Push to `origin/main` directly. (Memory `git-no-claude-attribution.md`; overrides the platform's default attribution.)
- `.env` secrets (SUPABASE_SERVICE_ROLE_KEY, postgres password) never committed or pasted.
- Migrations: `0001_init.sql` + `0002_eval_runs.sql` applied to Supabase project `tambobjvvmcgsxsujqtb`. New files `0003_..sql`, `0004_..sql`, `0005_..sql` in `supabase/migrations/`; `Makefile` `migrate:` target currently runs **only 0001** (bug 0.5) — must run all `supabase/migrations/*.sql` in order.
- `requests.route` CHECK currently `route in ('cache','small','large')`; `vectors.kind` CHECK `kind in ('corpus','cache')`; `eval_runs.avg_latency_ms NUMERIC(8,2)`.
- Router order (PRD §13.6): weak retrieval (top<0.75)→large → long (tokens>40)→large → complex→large → else small. `COMPLEX_HINTS=("compare","versus","vs","why","difference","explain step by step")`. Fallback (PRD §13.7): empty/short(<20 chars)→0.2, refusal regex→0.3, else `min(1.0, 0.5+0.5*top_score)`; threshold 0.6.
- Determinism: gen temp 0 + seed 42 + top_p 0.9 + top_k 40 (now centralized in `OllamaClient`). Unit tests hermetic (MockClient); `make eval` local, not CI.
- Ollama local serve command (needed for Tasks 1/2 sweep work): `cd ".ollama" && OLLAMA_MODELS="D:/Kuliah/MyPorto/RAG Cost & Latency Optimization Gateway/.ollama/models" OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MAX_LOADED_MODELS=2 ./ollama.exe serve`.
- Files that are FE build outputs or eval-results JSON are gitignored path entries; do not commit regenerated artifacts.

## Review Focus

1. `route='error'` path (embed/llm failure) — a request that hits a routed error still persists a row and returns 503, never IntegrityError/500. Test in Task 0.
2. Router `decide()` honors `settings.router_min_retrieval_score` / `router_max_tokens_small` — config change reflects at runtime, no stale 0.75/40 hardcode. Test in Task 2.
3. A query containing "vs"/"why" as a substring of a longer word ("divs", "whyso") must NOT route complex — only word-boundary matches count. Test in Task 3.
4. Cache-hit path never touches expired ORM attributes after `db.close()` — `find_similarity` returns plain values, no `DetachedInstanceError`. Test in Task 2.
5. Eval resume does NOT purge the cache namespace on a run that is actually a resume — purge only on a fresh (non-resumed) run. Test in Task 4.
6. Final eval result JSON excludes failed rows from aggregates and row list; report matches. Test in Task 6.
7. Admin `/cache/invalidate` no longer open to the network unauthenticated. Test in Task 9.

---

## Task 0: Fix 0.1 — route='error' violates CHECK, 500 instead of 503

**Files:**
- Create: `supabase/migrations/0003_allow_error_route.sql`
- Modify: `src/gateway/api/routes_ask.py:73-95` (error handler)
- Modify: `Makefile:22-23` (migrate runs all files — bug 0.5, folded in here for a single reviewable deliverable)
- Test: `tests/test_route_error.py`

**Interfaces:**
- Consumes: `routes_ask.py` embed/llm failure handler (current: `except EmbedError:` / `except LLMError:` → logs `route="error"` then re-raises).
- Produces: `_log_request`-compatible error row with `route="error"` persisted, then HTTP 503; new migration 0003 relaxing the CHECK; `Makefile` `migrate:` applying all `supabase/migrations/*.sql`.

- [ ] **Step 1: Write failing test**

```python
# tests/test_route_error.py
import pytest
from fastapi.testclient import TestClient

def test_embed_error_returns_503_not_500(monkeypatch):
    # mock: embed_batch raises gateway.cache.embedder.EmbedError
    # call client.post("/api/ask", json={"question": "x", "namespace": "test"})
    # assert r.status_code == 503
    # assert one requests row persisted with route == "error" (mock session .add/commit)
```

- [ ] **Step 2: Run to verify fail** — Run: `pytest tests/test_route_error.py -v`. Expected: FAIL (500 / no row: IntegrityError on CHECK).

- [ ] **Step 3: Write `supabase/migrations/0003_allow_error_route.sql`**

```sql
-- 0003: relax requests.route CHECK to admit 'error' (routes_ask.py logs it on LLM/embed failure)
ALTER TABLE requests DROP CONSTRAINT IF EXISTS requests_route_check;
ALTER TABLE requests ADD CONSTRAINT requests_route_check CHECK (route IN ('cache','small','large','error'));
```

- [ ] **Step 4: Make `routes_ask.py` error path persist + 503** — On `EmbedError`/`LLMError`, `_log_request(... route="error", model=<current>, latency_ms=0, fallback=False)` then return `JSONResponse(status_code=503, ...)` instead of re-raising. Apply 0003 to live DB via Supabase MCP `apply_migration` (name `allow_error_route`).

- [ ] **Step 5: Fix `Makefile` `migrate:` to run all `supabase/migrations/*.sql` in filename order** — replace the single-file `0001_init.sql` execution with a loop over `sorted(pathlib.Path("supabase/migrations").glob("*.sql"))`.

- [ ] **Step 6: Run test to verify pass** — `pytest tests/test_route_error.py -v`. Expected: PASS (503 + row route="error").

- [ ] **Step 7: Commit** — two commits: `git add supabase/migrations/0003_allow_error_route.sql && git commit -m "fix(db): allow error route in requests CHECK"` then `git add Makefile src/gateway/api/routes_ask.py tests/test_route_error.py && git commit -m "fix(ask): persist error rows + return 503; make migrate runs all files"`. Push each to `origin/main`.

## Task 1: Fix 1.1 — embedder comparison to raise retrieval top_score (experiment; gate threshold change)

**Files:**
- Create: `eval/embedder_compare.py`
- Modify: `src/gateway/cache/embedder.py` (add `model` param if needed — default keeps behavior)
- Modify: `src/gateway/config.py` (add `embed_model` if `nomic-embed-text`/`bge-m3` wins)
- Modify: `docs/cache.md` (record verdict + measured top_score distribution)

**Interfaces:**
- Consumes: `golden_set.jsonl` (GOLDEN_FILE, in eval/), `gateway.cache.embedder.embed_batch`, live Ollama.
- Produces: `embedder_compare.py` → prints, per embedder, mean/p50/p10 top_score over the golden set (retrieval top-1 cosine vs corpus, corpus embedded with the **same** embedder), and picks a winner or recommends staying on `all-minilm-l6-v2`.

- [ ] **Step 1: Start Ollama** — run the serve command from Global Constraints (background). Pull `nomic-embed-text`, `bge-m3`. (Ollama is currently OFF.)
- [ ] **Step 2: Write `eval/embedder_compare.py`** — for each embedder in `["all-minilm-l6-v2", "nomic-embed-text", "bge-m3"]`: embed all 60 corpus vectors into `vectors` kind=corpus under a scratch namespace, embed the golden-set origin+paraphrase queries, compute top-1 cosine top_score distribution vs the corpus; print mean/p50/p10 and count<0.75. Does NOT write corpus permanently — reuses/overwrites a scratch namespace.
- [ ] **Step 3: Run it** — `python eval/embedder_compare.py`. Record the table.
- [ ] **Step 4: Decide** — if a candidate clears the plan's target (mean top_score materially above 0.28 with count<0.75 near zero), set `EMBED_MODEL` default in `config.py` to the winner and note dimension change if ≠384 (bge-m3=1024 → requires migration; treat as out-of-scope unless winner is 384-dim). Otherwise keep `all-minilm-l6-v2` and record "low top_score is a corpus-space property, not embedder-truncation — accepted."
- [ ] **Step 5: Record verdict in `docs/cache.md`** — measured numbers per embedder, the decision, and why the router threshold stays at 0.75 (or moves only if evidence supports).
- [ ] **Step 6: Commit** — one commit per changed file: `eval/embedder_compare.py`; `src/gateway/config.py` (only if embed model changed); `docs/cache.md`. Push each.

## Task 2: Fix 1.2 + 2.1/2.2 — cache threshold re-sweep + kill DetachedInstanceError

**Files:**
- Modify: `eval/threshold_sweep.py` (re-sweep on winner embedder)
- Modify: `src/gateway/cache/store_pgvector.py:55-70` (`find_similarity` → plain values; `:105-108` `hit()`)
- Modify: `src/gateway/api/routes_ask.py:98-131` (cache-hit path — drop expired-attr read)
- Modify: `src/gateway/config.py` (cache_sim_threshold if sweep says so)
- Modify: `docs/cache.md` (threshold + hit-rate claim)

**Interfaces:**
- Consumes: Task 1's embedder verdict; `cache/store_pgvector.py` `find_similarity(query_vec, ns, db, thresh=None) -> tuple[CacheEntry, float] | None`; `CachePolicy(sim_threshold=settings.cache_sim_threshold)`.
- Produces: `find_similarity` returns `tuple[CacheHit, float]` where `CacheHit` is a plain (non-ORM) object (dataclass with `query`, `answer`, `namespace`); `hit(entry_id, db)` takes an id/plain value and increments count. Threshold sweep prints hit_rate/fp_rate per threshold on the winner embedder.

- [ ] **Step 1: Write failing test** — `tests/test_cache_hit_values.py`: after `find_similarity` returns, `db.close()` then read `hit.query`/`hit.answer` — must not raise `DetachedInstanceError`.
- [ ] **Step 2: Run to verify fail** — `pytest tests/test_cache_hit_values.py -v`. Expected: FAIL (DetachedInstanceError on current expired ORM object).
- [ ] **Step 3: Add `CacheHit` dataclass; make `find_similarity` return it** — read `query`, `answer`, `namespace`, `id` inside the session (select those columns, not the ORM object), return `CacheHit(...)` + score. No `db.rollback()` after select (it expires results). Update `similarity()` shim to unwrap.
- [ ] **Step 4: Rewrite `hit()`** — accept `hit` (CacheHit) and `db`; increment `CacheEntry.hit_count` via `UPDATE ... WHERE id=hit.id` (bulk update), commit. No lazy-load of the row.
- [ ] **Step 5: Fix cache-hit path in `routes_ask.py`** — after `entry, sim = hit`, use `store.hit(entry, db)` (now id-only) and read answer/namespace from the plain `CacheHit` — remove `entry.answer` expired-attr re-select.
- [ ] **Step 6: Run test + sweep** — `pytest tests/test_cache_hit_values.py -v` PASS. Then run `eval/threshold_sweep.py` on the Task 1 embedder. If a threshold ≠0.92 strictly improves hit_rate without inflating fp_rate, update `CACHE_SIM_THRESHOLD` default in `config.py` + `.env.example`; else keep 0.92.
- [ ] **Step 7: Record in `docs/cache.md`** — new threshold + measured hit_rate/fp_rate; correct the earlier hit-rate claim with the new evidence.
- [ ] **Step 8: Commit** — one file per commit: `store_pgvector.py`, `routes_ask.py`, `config.py` (if changed), `threshold_sweep.py` (if changed), `docs/cache.md`. Push each.

## Task 3: Fix 0.2 + 2.3 — pass settings to router; word-boundary regex

**Files:**
- Modify: `src/gateway/api/routes_ask.py:140` (pass settings to `decide`)
- Modify: `src/gateway/router/heuristic.py:26-29` (`_COMPLEX_RE` word boundaries)
- Test: `tests/test_router.py`

**Interfaces:**
- Consumes: `gateway.config.settings`; `router.heuristic.decide(query, top_score, token_estimate, *, min_retrieval_score=0.75, max_tokens_small=40) -> str`.
- Produces: `decide` called with `min_retrieval_score=settings.router_min_retrieval_score, max_tokens_small=settings.router_max_tokens_small`; `is_complex` matches hints only as whole words.

- [ ] **Step 1: Write failing tests** — `tests/test_router.py`:
  - `is_complex("whyso") is False`, `is_complex("why") is True`, `is_complex("compare X vs Y") is True`, `is_complex("the divs are red") is False`.
  - a `decide(...)` call where `settings.router_min_retrieval_score` is set e.g. 0.6 routes a weak-retrieval query to large only if top_score < 0.6 (proves settings flow, not hardcoded 0.75).
- [ ] **Step 2: Run to verify fail** — `pytest tests/test_router.py -v`. Expected: FAIL (current regex has no word boundaries; decide not settings-driven at call site).
- [ ] **Step 3: Fix `_COMPLEX_RE`** — wrap each hint in `\b(?:...)\b` with alternation inside `\b(?:h1|h2|...)\b` (word boundaries on the whole alternation) so substrings like "divs"/"whyso" don't match.
- [ ] **Step 4: Pass settings in `routes_ask.py:140`** — `route = decide(query, top_score, len(query.split()), min_retrieval_score=settings.router_min_retrieval_score, max_tokens_small=settings.router_max_tokens_small)`.
- [ ] **Step 5: Run tests to verify pass** — `pytest tests/test_router.py -v`. PASS.
- [ ] **Step 6: Commit** — `heuristic.py`, `routes_ask.py`, `tests/test_router.py` — one commit each, push each.

## Task 4: Fix 0.4 — don't purge cache on eval resume

**Files:**
- Modify: `eval/run_eval.py:82` (conditional `purge_namespace`)

**Interfaces:**
- Consumes: existing `store.purge_namespace(CachePolicy.CACHE_KIND, ns, db)`.
- Produces: purge runs only when starting a fresh run (no existing checkpoint/done state), never on a resume.

- [ ] **Step 1: Read `run_eval.py` resume branch** — locate where resume vs fresh is determined (checkpoint file presence / `done` dict).
- [ ] **Step 2: Gate the purge** — `if not resuming: store.purge_namespace(...)` before first `_run`. Existing behavior preserved on fresh runs.
- [ ] **Step 3: Verify** — run `python eval/run_eval.py --resume` (or equivalent existing flag path) on a namespace with pre-seeded cache; assert cache rows survive (SQL: count cache rows before/after).
- [ ] **Step 4: Commit** — `run_eval.py`, push.
- [ ] **Step 5: Apply 0004 (drop leftover ivfflat index) as its own commit** — `supabase/migrations/0004_drop_leftover_ivf_index.sql`:

```sql
-- 0004: drop leftover ivfflat index (0002 dropped a wrong name; hnsw idx_vectors_embedding_hnsw is authoritative)
DROP INDEX IF EXISTS idx_vectors_embedding;
```

Apply to live DB via MCP (name `drop_leftover_ivf_index`). Commit the SQL file, push.

## Task 5: Fix 2.5 + 2.6 — rename avg_latency_ms, exclude failed rows from result JSON

**Files:**
- Create: `supabase/migrations/0005_rename_avg_latency.sql`
- Modify: `src/gateway/db/models.py` (`EvalRun.avg_latency_ms`)
- Modify: `eval/run_eval.py:236` (`_record_run`) + `:272-284` (drop failed rows from final json)
- Modify: `eval/render_report.py` (if column rename surfaces)

**Interfaces:**
- Consumes: `run_eval.py` checkpoint rows already carry `"failed": route=="failed"` and `avg_latency_ms` write at `_record_run`.
- Produces: column `avg_latency_ms` → `p50_latency_ms` (accurate semantics; stores p50 measured, not "average"); final result JSON aggregates and rows exclude `failed` rows.

- [ ] **Step 1: Write migration 0005** — `ALTER TABLE eval_runs RENAME COLUMN avg_latency_ms TO p50_latency_ms;` Apply to live DB via MCP.
- [ ] **Step 2: Update `models.py`** — `EvalRun.p50_latency_ms = mapped_column(Numeric(8,2))`; update `_record_run` call.
- [ ] **Step 3: Update `_record_run` + `_merge_result`** — keep p50 write; in `_merge_result`/final assembly, skip rows with `failed` truthy from per-arm sums and the `rows` list.
- [ ] **Step 4: Verify** — `python -I eval/run_eval.py` on a tiny inline dataset (or a prior checkpoint) produces JSON whose failed rows are absent from aggregates.
- [ ] **Step 5: Commit** — `0005_rename_avg_latency.sql`, `models.py`, `run_eval.py` — one commit each, push.

## Task 6: Fix 1.4 + 1.5 — mixed_production workload flag + per-mechanism cost breakdown

**Files:**
- Modify: `eval/run_eval.py` (add `--dataset` / `--mixed` flag; cost breakdown dict)
- Modify: `src/gateway/cache/policy.py` or `cost.py` if needed (breakdown source)
- Modify: `docs/tradeoffs.md`

**Interfaces:**
- Consumes: Task 5's `rows` (non-failed) with per-row `route`, `cost_usd`, `cache_hit`, `fallback`.
- Produces: `run_eval.py --dataset golden_set.jsonl` reads the file (currently no flag, single hardcoded GOLDEN_FILE); `--mixed` emits a `cost_breakdown` map `{"cache": x, "small": y, "large": z, "fallback": w}` alongside totals.

- [ ] **Step 1: Add `--dataset` argparse flag** — default to current GOLDEN_FILE; allow passing an alternate mixed workload file (origins + paraphrases + unrelated queries).
- [ ] **Step 2: Add per-mechanism cost breakdown** — in `_merge_result`, accumulate `cost_by_route[route]` (+ fallback counts) and emit as `cost_breakdown` in the result JSON.
- [ ] **Step 3: Verify** — `python -I eval/run_eval.py --dataset eval/golden_set.jsonl` prints a `cost_breakdown` that sums to `total_cost_usd`.
- [ ] **Step 4: Record in `docs/tradeoffs.md`** — mixed-workload numbers, cost breakdown.
- [ ] **Step 5: Commit** — `run_eval.py`, `docs/tradeoffs.md` — one commit each, push.

## Task 7: Fix 1.3 — router threshold sweep (evidence-gated, after embedder fix)

**Files:**
- Create: `eval/router_sweep.py`
- Modify: `src/gateway/config.py` (threshold only if evidence)
- Modify: `docs/routing.md`

**Interfaces:**
- Consumes: Task 1 embedder verdict, `router.heuristic.decide` (with word-boundary regex from Task 3).
- Produces: `router_sweep.py` → across `router_min_retrieval_score` in 0.55–0.8, runs golden set through `decide` + `run_eval._run` and reports route splits (small/large%), cost delta, p95 latency. Only the value shown best moves the config default. **Do NOT run if Task 1 kept low top_score — then fix is "accept 0.75", not lower it.**

- [ ] **Step 1: Write `eval/router_sweep.py`** — for each threshold in `[0.55, 0.6, 0.65, 0.7, 0.75, 0.8]`: set `settings.router_min_retrieval_score` override, run eval, record `{threshold, small_frac, large_frac, cost_usd, p95_ms}`.
- [ ] **Step 2: Run it** (`python -I eval/router_sweep.py`, Ollama up). Print table.
- [ ] **Step 3: Decide** — pick the threshold minimizing cost while keeping fallback rate at/below the pre-fix baseline. Update `config.py` default + `.env.example` only if it beats 0.75 on measured data; else keep 0.75.
- [ ] **Step 4: Record in `docs/routing.md`** — sweep table, chosen threshold, why.
- [ ] **Step 5: Commit** — `router_sweep.py`; `config.py`/`.env.example` (if changed); `docs/routing.md` — one commit each, push.

## Task 8: Fix 2.4 + 2.8 — unify generate (refactor), shared httpx client + 60s timeout

**Files:**
- Modify: `src/gateway/api/routes_ask.py:218-228` (delete wrapper)
- Modify: `src/gateway/rag/generator.py` (call `llm.generate` directly)
- Modify: `src/gateway/llm/ollama_client.py` (module-level shared `httpx.Client`; per-call timeout 60s)
- Modify: `src/gateway/cache/embedder.py` (`_httpx_post` shared client, 60s)

**Interfaces:**
- Consumes: `OllamaClient.generate(prompt, context, model)` (defaults temp 0/seed 42/top_p .9/top_k 40).
- Produces: single generate path; one shared `httpx.Client` per module; timeouts 60s. No correctness change (2.4) — verified the wrapper duplicated defaults.

- [ ] **Step 1: Open a module-level `httpx.Client` in `ollama_client.py`** — replace `with httpx.Client(timeout=240.0)` per-call with one shared client, `timeout=60.0`.
- [ ] **Step 2: Same in `embedder.py`** — module-level shared client, `timeout=60.0`; keep `_httpx_post` monkeypatch-able signature.
- [ ] **Step 3: Delete `routes_ask.py:218-228` wrapper** — `generate()` in `routes_ask`; make `routes_ask` call `llm.generate(prompt, context, model)` (the `rag/generator.py` decorator path) directly.
- [ ] **Step 4: Verify** — `make test` (unit, MockClient) passes; smoke `/ask` returns 200. No behavior change.
- [ ] **Step 5: Commit** — `ollama_client.py`, `embedder.py`, `routes_ask.py`/`generator.py` — one commit each, push.

## Task 9: Fix 2.7 — admin cache-invalidate auth / bind

**Files:**
- Modify: `src/gateway/config.py` (add `admin_token` or bind setting)
- Modify: `src/gateway/api/routes_admin.py` (guar /auth on `/admin/cache/invalidate`)
- Test: `tests/test_admin_auth.py`

**Interfaces:**
- Consumes: `routes_admin.py` `@router.post("/cache/invalidate")` prefix `/admin`, currently no auth.
- Produces: invalidate requires a shared secret (`ADMIN_TOKEN`) via header, or the service binds 127.0.0.1. Documented in README.

- [ ] **Step 1: Write failing test** — `tests/test_admin_auth.py`: POST `/admin/cache/invalidate` without token → 401; with token → 200/202.
- [ ] **Step 2: Run to verify fail** — expected FAIL (currently 200 unauthenticated).
- [ ] **Step 3: Add `ADMIN_TOKEN` to `config.py` Settings** + `.env.example`; guard the route — missing/mismatched `X-Admin-Token` header → 401.
- [ ] **Step 4: Run test to verify pass** — `pytest tests/test_admin_auth.py -v` PASS.
- [ ] **Step 5: Commit** — `config.py`, `routes_admin.py`, `.env.example`, `tests/test_admin_auth.py` — one commit each, push.

## Task 10: Fix 3.1–3.4 — docs + smoke test pass

**Files:**
- Modify: `README.md`, `docs/tradeoffs.md`, `docs/cache.md`, `docs/routing.md` (final honest numbers)
- Test: `tests/test_smoke.py` (extend to cover a fixed bug)

**Interfaces:**
- Consumes: all Tasks 0–9 results.
- Produces: docs state the post-fix measured numbers (fallback %, cost delta, hit rate, threshold, embedder verdict); smoke test covers at least one fixed behavior end-to-end.

- [ ] **Step 1: Re-run eval to post-fix numbers** — full golden eval, baseline vs optimized (Ollama up). Capture: total/normalized cost, p50/p95 latency, fallback %, cache hit rate, route split, cost_breakdown.
- [ ] **Step 2: Update docs** — README + tradeoffs + cache + routing with the post-fix numbers; record the embedder verdict and the accepted-low-top_score note.
- [ ] **Step 3: Extend `tests/test_smoke.py`** — one smoke assertion per Task 0/3/9 fix (route=error → 503; word-boundary routing; admin token required). Run `make test` — all pass.
- [ ] **Step 4: Commit** — one commit per doc file + one for `tests/test_smoke.py`; push each.

## Self-review notes

- **Spec coverage:** all 18 Fix-Plan items mapped: 0.1→T0, 0.2→T3, 0.3→T4(0004), 0.4→T4, 0.5→T0(Makefile); 1.1→T1, 1.2→T2, 1.3→T7, 1.4→T6, 1.5→T6; 2.1/2.2→T2, 2.3→T3, 2.4/2.8→T8, 2.5/2.6→T5, 2.7→T9; 3.1–3.4→T10. PR-1..PR-5 grouping preserved by task order.
- **Evidence-gated:** 1.1 (T1) and 1.3 (T7) run as experiments whose output decides whether config changes — never unconditional.
- **Type consistency:** `find_similarity` return changes once (T2) and consumers update in the same task; `decide` signature unchanged, only call-site args added; `_record_run` column rename confined to T5.
- **Review Focus:** 7 lines all owned by Tasks 0,2,3,4,6,9 with explicit tests.
