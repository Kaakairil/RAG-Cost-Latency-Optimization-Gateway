"""Integration tests wiring the heuristic router to real retrieval scores.

Router and fallback are pure functions; what needs a real DB is the
retrieval score that feeds `decide`. Inserts a corpus into a throwaway
namespace, retrieves with the real cosine similarity, and asserts the
router routes a confident hit to the small model and a miss to large.
Gated: marked `integration` (deselected by default) and skipped unless
SUPABASE_DB_URL points at a real database.
"""

import os
import uuid

import pytest
from sqlalchemy import delete, select, text

from gateway.router import decide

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
    from gateway.db.models import Vector
    from gateway.db.session import SessionLocal

    session = SessionLocal()
    try:
        session.execute(select(text("'[1,2,3]'::vector")))
    except Exception as exc:  # noqa: BLE001 - any failure means unusable pgvector
        session.close()
        pytest.skip(f"pgvector type unavailable on target Postgres: {exc}")

    ns = f"itest-router-{uuid.uuid4().hex[:12]}"
    yield session, ns

    session.execute(delete(Vector).where(Vector.namespace == ns))
    session.commit()
    session.close()


def _vec(offset: int) -> list[float]:
    """Unit-ish 384-dim vector pointing along a distinct axis."""
    vec = [0.0] * 384
    vec[offset] = 1.0
    return vec


def _query(offset: int) -> str:
    # Keep the query below max_tokens_small so routing hangs on score alone.
    return f"query {offset}"


@pytest.mark.integration
def test_confident_real_hit_routes_to_small(db):
    from gateway.db.models import Vector
    from gateway.rag.retriever import retrieve

    session, ns = db
    session.add(
        Vector(
            kind="corpus",
            chunk_text="chunk on axis 0",
            metadata_={},
            namespace=ns,
            embedding=_vec(0),
        )
    )
    session.commit()

    _, score = retrieve(_vec(0), session, k=1, ns=ns)

    assert score >= 0.75
    assert decide(_query(0), score, token_estimate=3) == "small"


@pytest.mark.integration
def test_no_hit_short_query_routes_to_small(db):
    from gateway.rag.retriever import retrieve

    session, ns = db
    # Empty namespace: no corpus vectors at all.
    _, score = retrieve(_vec(0), session, k=1, ns=ns)

    assert score == 0.0
    # Tiny query stays cheap even with no retrieval (token-budget branch).
    assert decide(_query(0), score, token_estimate=3) == "small"


@pytest.mark.integration
def test_no_hit_long_query_routes_to_large(db):
    from gateway.rag.retriever import retrieve

    session, ns = db
    # Empty namespace: no corpus vectors at all.
    _, score = retrieve(_vec(0), session, k=1, ns=ns)

    assert score == 0.0
    # Long query with no retrieval defaults to the accurate model.
    assert decide(_query(0), score, token_estimate=50) == "large"
