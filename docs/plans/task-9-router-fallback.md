# Task 9: Heuristic Router + Fallback

**Goal:** Route queries between small (qwen3:4b, cheap) and large (qwen3:8b, expensive) models using retrieval signal + complexity hints + confidence fallback.

**Files to Create/Modify:**
- `src/gateway/router/heuristic.py` — COMPLEX_HINTS detection, router.decide(query, top_score, tokens) → ("small" | "large")
- `src/gateway/router/fallback.py` — fallback.confidence(answer, top_score) → bool
- `src/gateway/router/__init__.py` — re-exports
- `tests/unit/test_router.py` — 6+ unit tests (fake embedder, fake LLM, no DB)
- `tests/integration/test_router_integration.py` — gated integration test with real pgvector
- `supabase/migrations/0002_eval_runs.sql` — eval_runs table (blocked on Task 2)
- `src/gateway/db/models.py` — add EvalRun ORM model (blocked on migration 0002)

**Key Logic:**
1. COMPLEX_HINTS (Plan §13.6, PRD): patterns like "summarize", "compare", "list all", "explain" → route to large
2. Router decide (Plan §13.7):
   - If COMPLEX_HINTS hit → large
   - Else if top_score >= ROUTER_MIN_RETRIEVAL_SCORE → small (confident corpus match)
   - Else if tokens within budget → small (small query, low token cost)
   - Else → large (default to accuracy)
3. Fallback confidence (Plan §13.7):
   - If answer length < min_words (heuristic) OR top_score < fallback threshold → low confidence
   - If answer contains negations ("cannot", "unknown", "unclear") → lower confidence
   - Otherwise → high confidence
   - Return: confidence >= FALLBACK_CONFIDENCE_THRESHOLD

**Gaps from Tasks 0–8 to Address Inline:**
- Migration 0002 not created → create it; apply via Supabase MCP
- EvalRun ORM model → add after migration applied
- Empty corpus signal (retrieve returns []) → router must not route to small based on score alone

**Testing:**
- Unit: FakeLLM, FakeSession (no real Ollama/Supabase)
- Integration: gated @pytest.mark.integration, hand-written vectors, StubLLM

**Determinism Requirement:**
- All decisions logged: `router_decision`, `router_confidence`, `fallback_applied`
- Eval harness later compares baseline (all large) vs optimized (router) cost/latency

---

## Implementation Steps

- [ ] Create migration 0002_eval_runs.sql with eval_runs table
- [ ] Apply migration via Supabase MCP
- [ ] Create EvalRun ORM model in src/gateway/db/models.py
- [ ] Write src/gateway/router/heuristic.py + __init__.py
- [ ] Write src/gateway/router/fallback.py
- [ ] Write tests/unit/test_router.py (6+ tests)
- [ ] Write tests/integration/test_router_integration.py (gated integration test)
- [ ] Run all tests: expect 55+ unit pass, 12 integration deselected locally
- [ ] Commit each file individually per git workflow
- [ ] All changes linted (ruff clean)
