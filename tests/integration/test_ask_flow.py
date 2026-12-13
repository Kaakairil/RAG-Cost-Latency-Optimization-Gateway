"""Integration tests for the full /ask flow (Task 10) against real Supabase.

Drives `gateway.api.routes_ask.ask` end to end: embed -> cache lookup ->
retrieval -> route -> generate (mock LLM client, no Ollama) -> cache write ->
request logging. Verifies the plan's key property: a second identical query
hits the cache and returns the first answer at zero cost.

Gated like the other integration tests: marked `integration` (deselected by
the default addopts) and skipped unless `SUPABASE_DB_URL` points at a real
database with pgvector available.
"""

import os
import uuid

import pytest
from sqlalchemy import delete, select, text

SENTINEL_URL = "postgresql://nouser@localhost:5432/nodb"


@pytest.fixture(autouse=True)
def _real_db_env(monkeypatch):
    """Point SUPABASE_DB_URL at the real URL, or skip before any gateway import."""
    url = os.environ.get("SUPABASE_DB_URL")
    if not url:
        monkeypatch.setenv("SUPABASE_DB_URL", SENTINEL_URL)
        pytest.skip("SUPABASE_DB_URL not set")
    monkeypatch.setenv("SUPABASE_DB_URL", url)


@pytest.fixture
def db():
    """Real Session plus unique-namespace factory; cleans up vectors, cache
    entries and logged Request rows for the namespace in teardown."""
    from gateway.db.models import CacheEntry, Request, Vector
    from gateway.db.session import SessionLocal

    session = SessionLocal()
    try:
        session.execute(select(text("'[1,2,3]'::vector")))
    except Exception as exc:  # noqa: BLE001 - unusable pgvector means skip
        session.close()
        pytest.skip(f"pgvector type unavailable on target Postgres: {exc}")

    created: list[str] = []

    def new_ns() -> str:
        ns = f"askflow-{uuid.uuid4().hex[:12]}"
        created.append(ns)
        return ns

    yield session, new_ns

    for ns in created:
        session.execute(delete(Vector).where(Vector.namespace == ns))
        session.execute(delete(CacheEntry).where(CacheEntry.namespace == ns))
        session.execute(delete(Request).where(Request.namespace == ns))
    session.commit()
    session.close()


def _unit_vec() -> list[float]:
    return [0.05] * 384


class _MockLLM:
    """Deterministic, token-recording stand-in for the Ollama client."""

    def __init__(self, answer: str):
        self.answer = answer
        self.calls: list[str] = []

    def generate(self, prompt, context, model, temperature=0.0, seed=42, top_p=0.9, top_k=40):
        from gateway.llm.base import LLMOutput

        self.calls.append(model)
        return LLMOutput(text=self.answer, input_tokens=15, output_tokens=10)


@pytest.mark.integration
def test_second_identical_query_hits_cache(db):
    from gateway.api.routes_ask import ask
    from gateway.config import settings
    from gateway.db.models import Request

    session, new_ns = db
    ns = new_ns()
    # Seed one corpus chunk whose embedding matches the (monkeypatched) query
    # embedding, so retrieval returns the chunk at similarity 1.0.
    from gateway.db.models import Vector

    session.add(
        Vector(
            kind="corpus", chunk_text="the api key setup works", embedding=_unit_vec(), namespace=ns
        )
    )
    session.commit()

    llm = _MockLLM("the api key is configured in the env file")
    result = ask(
        "how do i set up the api key", llm, session, namespace=ns, user_id="itest-user"
    )

    assert result["meta"]["route"] == "small"
    assert result["meta"]["model"] == settings.llm_small_model
    assert result["meta"]["cache_hit"] is False
    assert result["meta"]["fallback"] is False
    assert result["meta"]["cost_usd"] > 0.0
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
    assert result["answer"] == llm.answer
    assert len(llm.calls) == 1

    # Second identical query: same embedding collides with the cached entry.
    result2 = ask(
        "how do i set up the api key", _MockLLM("should not be generated"), session, namespace=ns
    )
    assert result2["meta"]["cache_hit"] is True
    assert result2["meta"]["route"] == "cache"
    assert result2["meta"]["cost_usd"] == 0.0
    assert result2["answer"] == llm.answer  # cached first answer, not the mock's

    # Both requests were logged in the namespace.

    count = session.execute(
        select(text("count(*)")).select_from(Request).where(Request.namespace == ns)
    ).scalar()
    assert count == 2
