"""Integration tests for fix 0.1: the 503 error path must persist.

Bug: `log_request(..., route="error")` on an embed/LLM failure violated the
`requests.route` CHECK constraint (`route IN ('cache','small','large')`), so
the logging commit raised IntegrityError and the caller got a 500 instead of
the intended 503. Migration 0003 relaxes the CHECK to admit `'error'`.

These tests pin the fixed behavior against real Supabase: an embed failure
must (a) raise out of `ask` so main.py's LLMError/EmbedError handler returns
503, and (b) still persist one Request row with route='error' — the row that
used to blow up the whole request.

Gated like the other integration tests: marked `integration` (deselected by
the default addopts) and skipped unless `SUPABASE_DB_URL` points at a real
database with pgvector available.
"""

import os
import uuid

import pytest
from sqlalchemy import delete

SENTINEL_URL = "postgresql://nouser@localhost:5432/nodb"


@pytest.fixture(autouse=True)
def _real_db_env(monkeypatch):
    url = os.environ.get("SUPABASE_DB_URL")
    if not url:
        monkeypatch.setenv("SUPABASE_DB_URL", SENTINEL_URL)
        pytest.skip("SUPABASE_DB_URL not set")
    monkeypatch.setenv("SUPABASE_DB_URL", url)


@pytest.fixture
def db():
    """Real Session plus unique-namespace factory; cleans up in teardown."""
    from sqlalchemy import select, text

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
        ns = f"errroute-{uuid.uuid4().hex[:12]}"
        created.append(ns)
        return ns

    yield session, new_ns

    for ns in created:
        session.execute(delete(Vector).where(Vector.namespace == ns))
        session.execute(delete(CacheEntry).where(CacheEntry.namespace == ns))
        session.execute(delete(Request).where(Request.namespace == ns))
    session.commit()
    session.close()


@pytest.fixture
def client():
    """TestClient over the assembled app (import inside so env is patched first)."""
    from fastapi.testclient import TestClient

    from gateway.main import app

    with TestClient(app) as c:
        yield c


@pytest.mark.integration
def test_embed_failure_persists_error_route_row(db, monkeypatch):
    """Direct ask() call with a failing embedder: raises EmbedError AND leaves
    a committed Request row with route='error' (would IntegrityError pre-0003)."""
    from sqlalchemy import select, text

    from gateway.api import routes_ask
    from gateway.cache.embedder import EmbedError
    from gateway.db.models import Request

    session, new_ns = db
    ns = new_ns()

    def _boom(text_input):
        raise EmbedError("ollama /api/embed request failed")

    monkeypatch.setattr(routes_ask, "embed", _boom)

    with pytest.raises(EmbedError):
        routes_ask.ask("does this persist", object(), session, namespace=ns, user_id="itest-err")

    rows = session.execute(
        select(Request).where(Request.namespace == ns)
    ).scalars().all()
    assert len(rows) == 1
    row = rows[0]
    assert row.route == "error"
    assert row.cache_hit is False
    assert row.cost_usd == 0.0

    # And the error-route value is actually permitted by the DB constraint now.
    check = session.execute(
        text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conrelid = 'public.requests'::regclass AND conname = 'requests_route_check'"
        )
    ).scalar()
    assert "error" in check


@pytest.mark.integration
def test_embed_failure_returns_503(client, monkeypatch):
    """POST /ask with a failing embedder returns 503, not 500 (0.1)."""
    from gateway.api import routes_ask
    from gateway.cache.embedder import EmbedError

    def _boom(text_input):
        raise EmbedError("ollama /api/embed request failed")

    monkeypatch.setattr(routes_ask, "embed", _boom)

    resp = client.post("/ask", json={"query": "trigger the 503 path", "namespace": "errroute-http"})
    assert resp.status_code == 503
    assert resp.json()["detail"] == "ollama /api/embed request failed"
