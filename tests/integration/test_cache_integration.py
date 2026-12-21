"""Integration tests for gateway.cache.store_pgvector against real Supabase pgvector.

Exercises `CacheStore` round trips, threshold gating, namespace isolation,
TTL expiry, hit counting, purge/count and cascade deletes against a live
Postgres with the `vector` extension. Gated: every test is marked
`integration` (deselected by the default addopts) and skipped unless
`SUPABASE_DB_URL` points at a real database. No Ollama calls — every
`upsert_from_generation` passes a hand-written `query_vec`.
"""

import os
import uuid

import pytest
from sqlalchemy import delete, select, text

SENTINEL_URL = "postgresql://nouser@localhost:5432/nodb"


@pytest.fixture(autouse=True)
def _real_db_env(monkeypatch):
    """Point SUPABASE_DB_URL at the real URL, or skip before any gateway import.

    `gateway.db.session` builds its engine at import time, so the env var must
    exist before the first `gateway.*` import inside a test body.
    """
    url = os.environ.get("SUPABASE_DB_URL")
    if not url:
        monkeypatch.setenv("SUPABASE_DB_URL", SENTINEL_URL)
        pytest.skip("SUPABASE_DB_URL not set")
    monkeypatch.setenv("SUPABASE_DB_URL", url)


@pytest.fixture
def db():
    """Yield a real Session plus a unique-namespace factory; clean up after.

    Skips when the target Postgres lacks the pgvector type (probed with a
    table-independent `'[1,2,3]'::vector` cast). Each test's namespaces are
    deleted in teardown, so tests are independent and repeatable.
    """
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


def _far_vec() -> list[float]:
    """Same norm as _unit_vec but orthogonal (dot product 0) -> similarity ~0."""
    return [0.05 if i % 2 == 0 else -0.05 for i in range(384)]


@pytest.mark.integration
def test_round_trip_upsert_and_lookup_returns_entry(db):
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns = new_ns()
    v1 = _unit_vec()
    entry = CacheStore().upsert_from_generation(
        "what is pgvector?", "a vector index", ns, session, query_vec=v1
    )
    # id comes from the server default gen_random_uuid(), assigned at commit.
    assert entry.id is not None

    hit = CacheStore().similarity(v1, ns, session)
    assert hit is not None
    assert hit.id == entry.id
    assert hit.answer == "a vector index"


@pytest.mark.integration
def test_threshold_duplicate_hits_and_far_vector_misses(db):
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns = new_ns()
    store = CacheStore()
    entry = store.upsert_from_generation("q", "cached", ns, session, query_vec=_unit_vec())

    # Exact duplicate embedding: cosine distance 0 -> similarity 1.0 >= 0.92.
    assert store.similarity(_unit_vec(), ns, session) is entry
    # Orthogonal embedding: similarity ~0.0, far below the 0.92 threshold.
    assert store.similarity(_far_vec(), ns, session) is None


@pytest.mark.integration
def test_namespace_isolation(db):
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns_a = new_ns()
    ns_b = new_ns()
    v1 = _unit_vec()
    store = CacheStore()
    entry_a = store.upsert_from_generation("q", "answer-a", ns_a, session, query_vec=v1)
    entry_b = store.upsert_from_generation("q", "answer-b", ns_b, session, query_vec=v1)

    hit_a = store.similarity(v1, ns_a, session)
    hit_b = store.similarity(v1, ns_b, session)
    assert hit_a is not None and hit_a.id == entry_a.id and hit_a.answer == "answer-a"
    assert hit_b is not None and hit_b.id == entry_b.id and hit_b.answer == "answer-b"


@pytest.mark.integration
def test_expired_entry_misses_and_fresh_entry_hits(db):
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns = new_ns()
    store = CacheStore()
    v1 = _unit_vec()
    # Negative TTL writes expires_at in the past -> already expired row.
    store.upsert_from_generation("q", "stale", ns, session, query_vec=v1, ttl_seconds=-1)
    assert store.similarity(v1, ns, session) is None

    fresh = store.upsert_from_generation("q", "fresh", ns, session, query_vec=v1)
    hit = store.similarity(v1, ns, session)
    assert hit is not None and hit.id == fresh.id and hit.answer == "fresh"


@pytest.mark.integration
def test_hit_increments_count_and_similarity_does_not(db):
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns = new_ns()
    store = CacheStore()
    v1 = _unit_vec()
    entry = store.upsert_from_generation("q", "answer", ns, session, query_vec=v1)

    store.hit(entry.id, session)
    session.expire(entry)
    session.refresh(entry)
    assert entry.hit_count == 1

    assert store.similarity(v1, ns, session) is not None
    assert store.similarity(v1, ns, session) is not None
    session.expire(entry)
    session.refresh(entry)
    assert entry.hit_count == 1  # lookups alone never auto-increment


@pytest.mark.integration
def test_purge_kind_returns_rowcount_and_empties_cache(db):
    from gateway.cache.policy import CachePolicy
    from gateway.cache.store_pgvector import CacheStore

    session, new_ns = db
    ns = new_ns()
    store = CacheStore()
    store.upsert_from_generation("q", "answer", ns, session, query_vec=_unit_vec())

    deleted = store.purge_kind(CachePolicy.CACHE_KIND, session)
    assert deleted >= 1
    # purge_kind is a global cache reset by design (plan: "Cache reset deletes
    # exactly kind='cache'"), so this test must run only against a disposable DB.
    assert store.count_kind(CachePolicy.CACHE_KIND, session) == 0


@pytest.mark.integration
def test_count_kind_isolation_and_corpus_unchanged_after_purge(db):
    from gateway.cache.policy import CachePolicy
    from gateway.cache.store_pgvector import CacheStore
    from gateway.db.models import Vector

    session, new_ns = db
    ns = new_ns()
    store = CacheStore()
    # Counts are scoped to this run's namespace: no assumptions about other
    # state on the database.
    corpus_count = lambda: store.count_kind(  # noqa: E731
        CachePolicy.CORPUS_KIND, session
    )
    cache_count = lambda: store.count_kind(  # noqa: E731
        CachePolicy.CACHE_KIND, session
    )
    cache_before = cache_count()

    session.add(
        Vector(kind=CachePolicy.CORPUS_KIND, chunk_text="doc", embedding=_unit_vec(), namespace=ns)
    )
    session.commit()
    assert corpus_count() == 1

    store.upsert_from_generation("q", "answer", ns, session, query_vec=_unit_vec())
    assert cache_count() == cache_before + 1

    store.purge_kind(CachePolicy.CACHE_KIND, session)
    assert cache_count() == 0
    # Carried requirement: purging cache never touches corpus rows.
    assert corpus_count() == 1


@pytest.mark.integration
def test_cascade_delete_removes_child_vector(db):
    from gateway.cache.store_pgvector import CacheStore
    from gateway.db.models import CacheEntry, Vector

    session, new_ns = db
    ns = new_ns()
    entry = CacheStore().upsert_from_generation(
        "q", "answer", ns, session, query_vec=_unit_vec()
    )
    entry_id = entry.id

    session.delete(entry)
    session.commit()

    assert session.get(CacheEntry, entry_id) is None
    remaining = (
        session.execute(select(Vector).where(Vector.namespace == ns)).scalars().all()
    )
    assert remaining == []
