"""Unit tests for POST /ask request flow (Task 10).

No DB, no Ollama. Pins the optimized path: routing to small vs large,
fallback regeneration on low confidence, and the cache-hit short-circuit
returning the cached answer at zero cost.

The route module imports `gateway.config.settings`, which fail-fasts
without SUPABASE_DB_URL, so every test sets it (or a fake) before the
module-level import happens.
"""

import pytest


def _import(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://u:p@h:5432/db")
    from gateway.api.routes_ask import ask
    from gateway.llm.base import LLMOutput
    from gateway.llm.mock_client import MockClient

    return ask, LLMOutput, MockClient


def _fake_cache(misses=0):
    """Cache store whose first `misses` lookups miss, then always hits."""

    class FakeStore:
        def __init__(self):
            self.pending = 0
            self.hits = 0
            self.entry_obj = object()
            self.score = 0.9

        def similarity(self, query_vec, ns, db, thresh=None):
            hit = self.find_similarity(query_vec, ns, db, thresh)
            return hit[0] if hit else None

        def find_similarity(self, query_vec, ns, db, thresh=None):
            self.pending += 1
            if self.pending <= misses:
                return None
            self.hits += 1
            return self.entry_obj, self.score

        def upsert_from_generation(self, query, answer, ns, db, query_vec=None, ttl_seconds=None):
            return self.entry_obj

    return FakeStore()


def _fake_db():
    """Minimal stand-in for a SQLAlchemy Session: logger only builds + adds
    a Request row, never flushes/commits."""

    class FakeDB:
        def __init__(self):
            self.added = []
            self.committed = 0

        def add(self, row):
            self.added.append(row)

        def commit(self):
            self.committed += 1

    return FakeDB()


def test_simple_query_routes_small(monkeypatch):
    ask, LLMOutput, MockClient = _import(monkeypatch)
    db = _fake_db()
    store = _fake_cache(misses=1)
    calls = []

    class RecordingClient:
        def generate(self, prompt, context, model, temperature=0.0, seed=42, top_p=0.9, top_k=40):
            calls.append((prompt, context, model))
            return LLMOutput(
                text="You configure the API key in the .env file.",
                input_tokens=12,
                output_tokens=9,
            )

    import gateway.api.routes_ask as routes

    monkeypatch.setattr(routes, "CacheStore", lambda policy=None: store)
    monkeypatch.setattr(routes, "retrieve", lambda qv, db, k=5, ns="default": (["chunk"], 0.9))
    monkeypatch.setattr(routes, "embed", lambda text: [0.0] * 384)

    result = ask("how do I set up the api key", RecordingClient(), db)

    assert result["meta"]["route"] == "small"
    assert result["meta"]["model"] == routes.settings.llm_small_model
    assert result["meta"]["fallback"] is False
    assert result["meta"]["cache_hit"] is False
    assert calls[0][2] == routes.settings.llm_small_model
    assert len(db.added) == 1  # one Request row logged


def test_low_confidence_falls_back_to_large(monkeypatch):
    ask, LLMOutput, MockClient = _import(monkeypatch)
    db = _fake_db()
    store = _fake_cache(misses=1)
    responses = [
        LLMOutput(text="not sure", input_tokens=5, output_tokens=2),
        LLMOutput(text="the latency comes from slow retrieval", input_tokens=7, output_tokens=11),
    ]
    calls = []

    class RecordingClient:
        def generate(self, prompt, context, model, temperature=0.0, seed=42, top_p=0.9, top_k=40):
            calls.append(model)
            return responses.pop(0)

    import gateway.api.routes_ask as routes

    monkeypatch.setattr(routes, "CacheStore", lambda policy=None: store)
    monkeypatch.setattr(routes, "retrieve", lambda qv, db, k=5, ns="default": (["chunk"], 0.8))
    monkeypatch.setattr(routes, "embed", lambda text: [0.0] * 384)

    result = ask("what makes latency high", RecordingClient(), db)

    assert result["meta"]["fallback"] is True
    assert result["meta"]["model"] == routes.settings.llm_large_model
    assert len(calls) == 2
    assert calls[1] == routes.settings.llm_large_model


def test_fallback_cost_includes_discarded_small_pass(monkeypatch):
    """A fallback pays for both generations: the small pass's tokens were
    spent even though its answer is discarded, so cost_usd must include them."""
    ask, LLMOutput, MockClient = _import(monkeypatch)
    from gateway.observability.cost import compute_cost

    db = _fake_db()
    store = _fake_cache(misses=1)
    small_out = LLMOutput(text="not sure", input_tokens=500, output_tokens=200)
    large_out = LLMOutput(
        text="latency comes from slow retrieval", input_tokens=700, output_tokens=110
    )
    responses = [small_out, large_out]

    class Client:
        def generate(self, prompt, context, model, temperature=0.0, seed=42, top_p=0.9, top_k=40):
            return responses.pop(0)

    import gateway.api.routes_ask as routes

    monkeypatch.setattr(routes, "CacheStore", lambda policy=None: store)
    monkeypatch.setattr(routes, "retrieve", lambda qv, db, k=5, ns="default": (["chunk"], 0.8))
    monkeypatch.setattr(routes, "embed", lambda text: [0.0] * 384)

    result = ask("what makes latency high", Client(), db)

    expected = compute_cost(routes.settings.llm_small_model, 500, 200) + compute_cost(
        routes.settings.llm_large_model, 700, 110
    )
    assert result["meta"]["fallback"] is True
    assert result["meta"]["cost_usd"] == pytest.approx(expected)
    assert db.added[0].cost_usd == pytest.approx(expected)


def test_cache_hit_returns_cached_answer_zero_cost(monkeypatch):
    ask, LLMOutput, MockClient = _import(monkeypatch)
    db = _fake_db()

    class FakeEntry:
        id = "fake-entry-id"
        query = "install steps"
        answer = "already cached"

    class FakeStore:
        def similarity(self, query_vec, ns, db, thresh=None):
            hit = self.find_similarity(query_vec, ns, db, thresh)
            return hit[0] if hit else None

        def find_similarity(self, query_vec, ns, db, thresh=None):
            return FakeEntry(), 0.97

        def hit(self, entry, db):
            pass

    store = FakeStore()

    import gateway.api.routes_ask as routes

    monkeypatch.setattr(routes, "CacheStore", lambda policy=None: store)
    monkeypatch.setattr(routes, "retrieve", lambda qv, db, k=5, ns="default": ([], 0.0))
    monkeypatch.setattr(routes, "embed", lambda text: [0.0] * 384)

    result = ask("install steps", MockClient(), db)

    assert result["meta"]["cache_hit"] is True
    assert result["meta"]["cost_usd"] == 0.0
    assert result["answer"] == "already cached"
    assert set(result["meta"].keys()) == {
        "request_id",
        "route",
        "model",
        "cache_hit",
        "cache_similarity",
        "fallback",
        "cost_usd",
        "latency_ms",
        "retrieval_ms",
        "generation_ms",
    }


def test_embed_failure_logs_request_and_reraises(monkeypatch):
    """Update policy: embed failures are a 503 path (plan: "Ollama down at
    runtime -> /ask returns 503, request still logged"). The embed call runs
    before the cache lookup, so the failure must still log a Request row and
    re-raise — the app-level handler turns it into 503."""
    from gateway.cache.embedder import EmbedError

    ask, LLMOutput, MockClient = _import(monkeypatch)
    db = _fake_db()

    import gateway.api.routes_ask as routes

    monkeypatch.setattr(routes, "CacheStore", lambda policy=None: _fake_cache(misses=0))

    def _boom(text):
        raise EmbedError("ollama /api/embed request failed")

    monkeypatch.setattr(routes, "embed", _boom)

    try:
        ask("anything", MockClient(), db)
        raise AssertionError("expected EmbedError to propagate")
    except EmbedError:
        pass
    assert len(db.added) == 1  # the failed request is still logged
    row = db.added[0]
    assert row.route == "error"
    assert row.cache_hit is False
    assert row.cost_usd == 0.0


def test_decide_uses_settings_min_retrieval_score(monkeypatch):
    """Fix 0.2: the router threshold comes from settings, not a hardcoded 0.75.

    With `router_min_retrieval_score` at 0.6, a retrieval score of 0.7 is no
    longer weak -> routes small; at the default 0.75 it would route large.
    """
    ask, LLMOutput, MockClient = _import(monkeypatch)
    db = _fake_db()
    store = _fake_cache(misses=1)
    calls = []

    class RecordingClient:
        def generate(self, prompt, context, model, temperature=0.0, seed=42, top_p=0.9, top_k=40):
            calls.append((model, context))
            return LLMOutput(text="answer", input_tokens=5, output_tokens=5)

    import gateway.api.routes_ask as routes

    monkeypatch.setattr(routes, "CacheStore", lambda policy=None: store)
    monkeypatch.setattr(routes, "retrieve", lambda qv, db, k=5, ns="default": (["chunk"], 0.7))
    monkeypatch.setattr(routes, "embed", lambda text: [0.0] * 384)
    monkeypatch.setattr(routes.settings, "router_min_retrieval_score", 0.6)

    result = ask("how do i index this api", RecordingClient(), db)

    assert result["meta"]["route"] == "small"
    assert result["meta"]["cache_hit"] is False
    assert calls[0][0] == routes.settings.llm_small_model
