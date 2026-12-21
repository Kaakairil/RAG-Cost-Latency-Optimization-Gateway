"""Integration: `find_similarity` returns plain values, safe after session close.

The old implementation returned the ORM `CacheEntry` and immediately
`db.rollback()`, which expires ORM attributes — reading `hit.query` /
`hit.answer` after the session closes raised `DetachedInstanceError`. The
fix returns a plain `CacheHit` dataclass holding scalars read inside the
session, so the cache-hit path in `routes_ask` never touches a detached row.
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
    """Yield a real Session plus a unique-namespace factory; clean up after."""
    from gateway.db.models import CacheEntry, Vector
    from gateway.db.session import SessionLocal

    session = SessionLocal()
    try:
        session.execute(select(text("'[1,2,3]'::vector")))
    except Exception as exc:  # noqa: BLE001 - any failure means unusable pgvector
        session.close()
        pytest.skip(f"pgvector type unavailable on target Postgres: {exc}")

    created: list[str] = []

    def new_ns() -> str:
        ns = f"itest-{uuid.uuid4().hex[:12]}"
        created.append(ns)
        return ns

    yield session, new_ns

    for ns in created:
        session.execute(delete(Vector).where(Vector.namespace == ns))
        session.execute(delete(CacheEntry).where(CacheEntry.namespace == ns))
    session.commit()
    session.close()


def _unit_vec() -> list[float]:
    return [0.05] * 384


@pytest.mark.integration
def test_find_similarity_returns_plain_values_readable_after_close(db):
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns = new_ns()
    store = CacheStore()
    entry = store.upsert_from_generation(
        "install steps", "already cached", ns, session, query_vec=_unit_vec()
    )
    entry_id = entry.id  # plain uuid, safe to hold across close

    hit = store.find_similarity(_unit_vec(), ns, session)
    assert hit is not None
    cache_hit, sim = hit
    session.close()  # the dangerous part: read after the session is gone

    # Plain values, no ORM expiry — these must not raise DetachedInstanceError.
    assert cache_hit.id == entry_id
    assert cache_hit.query == "install steps"
    assert cache_hit.answer == "already cached"
    assert cache_hit.namespace == ns
    assert sim == 1.0  # exact duplicate embedding -> cosine distance 0
