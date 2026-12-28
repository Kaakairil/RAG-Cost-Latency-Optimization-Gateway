"""Unit tests for gateway.cache.store_pgvector (fake session; no DB, no pgvector).

The real `CacheStore` is exercised against a fake SQLAlchemy Session that
captures statements and returns canned results, so the store's semantics
(threshold gate, TTL/namespace SQL filters, purge/count, hit, upsert) are
tested network-free and DB-free. A small `FakeStore` mirrors the same
semantics in pure Python to pin the decision logic in fake terms.
"""

import uuid
from datetime import UTC, datetime, timedelta

import pytest


@pytest.fixture(autouse=True)
def _cfg_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")


class FakeResult:
    """Stand-in for sqlalchemy Result with only what CacheStore uses."""

    def __init__(self, row=None, scalar=None, rowcount=0):
        self._row = row
        self._scalar = scalar
        self.rowcount = rowcount

    def first(self):
        return self._row

    def scalar(self):
        return self._scalar


class FakeSession:
    """Captures statements/adds/commits instead of touching a database."""

    def __init__(self, result=None):
        self.result = result
        self.statements = []
        self.added = []
        self.commit_calls = 0

    def execute(self, stmt):
        self.statements.append(stmt)
        return self.result

    def rollback(self):
        """Mirror sqlalchemy.orm.Session: close the current read txn."""
        pass

    def add(self, obj):
        # Mimic flush(): assign a PK so entry/vector linking is observable.
        if hasattr(obj, "id") and obj.id is None:
            obj.id = uuid.uuid4()
        self.added.append(obj)

    def commit(self):
        self.commit_calls += 1


def _compiled(stmt):
    from sqlalchemy.dialects import postgresql

    return str(stmt.compile(dialect=postgresql.dialect()))


def _make_entry(answer="cached answer", hit_count=0):
    from gateway.db.models import CacheEntry

    return CacheEntry(
        id=uuid.uuid4(),
        query="q",
        answer=answer,
        namespace="default",
        created_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(seconds=3600),
        hit_count=hit_count,
    )


class FakeStore:
    """In-memory mirror of CacheStore semantics (pure Python, no DB)."""

    def __init__(self, policy=None):
        self.policy = policy
        self.entries = []

    def add(self, ns, answer, score, expires_at):
        self.entries.append(
            {"ns": ns, "answer": answer, "score": score, "expires_at": expires_at}
        )

    def similarity(self, query_vec, ns, db, thresh=None):
        from gateway.cache.policy import CachePolicy

        policy = self.policy or CachePolicy()
        now = datetime.now(UTC)
        best = None
        for e in self.entries:
            if e["ns"] != ns or e["expires_at"] <= now:
                continue
            if best is None or e["score"] > best["score"]:
                best = e
        if best is None or not policy.accepts(best["score"], thresh):
            return None
        return best["answer"]


# --- FakeStore semantics: threshold / TTL / namespace -------------------------


def test_fake_store_hit_at_threshold():
    from gateway.cache.policy import CachePolicy

    store = FakeStore(CachePolicy(sim_threshold=0.92))
    store.add("default", "answer", 0.92, datetime.now(UTC) + timedelta(3600))
    assert store.similarity([0.0], "default", None) == "answer"


def test_fake_store_miss_below_threshold():
    from gateway.cache.policy import CachePolicy

    store = FakeStore(CachePolicy(sim_threshold=0.92))
    store.add("default", "answer", 0.9199, datetime.now(UTC) + timedelta(3600))
    assert store.similarity([0.0], "default", None) is None


def test_fake_store_expired_entry_is_miss():
    store = FakeStore()
    store.add("default", "stale", 0.99, datetime.now(UTC) - timedelta(seconds=1))
    assert store.similarity([0.0], "default", None) is None


def test_fake_store_namespaces_are_isolated():
    future = datetime.now(UTC) + timedelta(3600)
    store = FakeStore()
    store.add("ns-a", "answer-a", 0.95, future)
    assert store.similarity([0.0], "ns-b", None) is None
    assert store.similarity([0.0], "ns-a", None) == "answer-a"


# --- Real CacheStore.similarity: threshold gate in Python ---------------------


def test_similarity_returns_entry_when_score_passes_threshold():
    from gateway.cache.store_pgvector import CacheStore

    entry = _make_entry()
    db = FakeSession(FakeResult(row=(entry, 0.92)))
    result = CacheStore().similarity([0.1] * 384, "default", db)
    assert result is entry


def test_similarity_returns_none_below_threshold():
    from gateway.cache.store_pgvector import CacheStore

    entry = _make_entry()
    db = FakeSession(FakeResult(row=(entry, 0.9199)))
    assert CacheStore().similarity([0.1] * 384, "default", db) is None


def test_similarity_threshold_override():
    from gateway.cache.store_pgvector import CacheStore

    entry = _make_entry()
    db = FakeSession(FakeResult(row=(entry, 0.7)))
    store = CacheStore()
    assert store.similarity([0.1] * 384, "default", db) is None
    assert store.similarity([0.1] * 384, "default", db, thresh=0.6) is entry


def test_similarity_returns_none_when_no_rows():
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(row=None))
    assert CacheStore().similarity([0.1] * 384, "default", db) is None


def test_similarity_sql_has_r1_filters():
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(row=None))
    CacheStore().similarity([0.1] * 384, "ns-x", db)
    sql = _compiled(db.statements[0])
    assert "JOIN vectors" in sql and "cache_entries.id" in sql
    assert "cache_entries.namespace" in sql
    assert "expires_at > now()" in sql
    assert "ORDER BY vectors.embedding <=>" in sql
    assert "LIMIT" in sql


# --- Real CacheStore.hit / purge_kind / count_kind -----------------------------


def test_hit_increments_hit_count_and_commits():
    from gateway.cache.store_pgvector import CacheStore

    entry = _make_entry(hit_count=4)
    db = FakeSession()
    CacheStore().hit(entry.id, db)
    sql = _compiled(db.statements[0])
    assert "UPDATE cache_entries" in sql
    assert "hit_count" in sql
    assert "cache_entries.hit_count" in sql  # RHS references the column (increment)
    assert db.commit_calls == 1


def test_purge_kind_deletes_only_requested_kind_and_returns_count():
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(rowcount=3))
    deleted = CacheStore().purge_kind("cache", db)
    assert deleted == 3
    sql = _compiled(db.statements[0])
    assert "DELETE FROM vectors" in sql
    assert "cache" in db.statements[0].compile().params.values()


def test_purge_kind_also_deletes_orphaned_cache_entries():
    """Purging kind='cache' vectors must not leave orphaned CacheEntry rows:
    the entries whose vectors were just deleted (that is, every kind='cache'
    entry — corpus vectors carry entry_id NULL) go with them."""
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(rowcount=3))
    CacheStore().purge_kind("cache", db)
    assert len(db.statements) == 2
    delete_entries = _compiled(db.statements[1])
    assert "DELETE FROM cache_entries" in delete_entries


def test_purge_namespace_deletes_orphaned_entries_in_ns_only():
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(rowcount=2))
    CacheStore().purge_namespace("cache", "ns-x", db)
    assert len(db.statements) == 2
    delete_entries = _compiled(db.statements[1])
    assert "DELETE FROM cache_entries" in delete_entries
    assert "ns-x" in db.statements[1].compile().params.values()


def test_count_kind_counts_only_requested_kind():
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(scalar=7))
    assert CacheStore().count_kind("corpus", db) == 7
    sql = _compiled(db.statements[0])
    assert "count" in sql.lower()
    assert "vectors" in sql
    assert "corpus" in db.statements[0].compile().params.values()


# --- Real CacheStore.upsert_from_generation -----------------------------------


def test_upsert_persists_entry_and_vector(monkeypatch):
    from gateway.cache.store_pgvector import CacheStore

    fake_vec = [0.5] * 384
    embed_calls = []
    monkeypatch.setattr(
        "gateway.cache.store_pgvector.embed",
        lambda text: embed_calls.append(text) or fake_vec,
    )
    db = FakeSession()
    entry = CacheStore().upsert_from_generation("what?", "the answer", "ns-1", db)

    assert embed_calls == ["what?"]
    assert entry in db.added
    assert entry.query == "what?"
    assert entry.answer == "the answer"
    assert entry.namespace == "ns-1"
    assert entry.vector is not None
    vec = entry.vector
    assert vec.kind == "cache"
    assert vec.namespace == "ns-1"
    assert vec.embedding == fake_vec
    assert vec.chunk_text == "what?"
    # entry_id is assigned by SQLAlchemy at flush via the relationship; the
    # backref on entry.vector is set immediately and is the observable seam.
    assert vec.entry is entry
    assert db.commit_calls == 1


def test_upsert_default_ttl_from_policy(monkeypatch):
    from gateway.cache.policy import CachePolicy
    from gateway.cache.store_pgvector import CacheStore

    monkeypatch.setattr(
        "gateway.cache.store_pgvector.embed", lambda text: [0.1] * 384
    )
    entry = CacheStore().upsert_from_generation("q", "a", "ns", FakeSession())
    delta = entry.expires_at - datetime.now(UTC)
    assert timedelta(seconds=CachePolicy.ttl_seconds - 30) < delta < timedelta(
        seconds=CachePolicy.ttl_seconds + 30
    )


def test_upsert_reuses_query_vec_without_embed_call(monkeypatch):
    from gateway.cache.store_pgvector import CacheStore

    embed_calls = []
    monkeypatch.setattr(
        "gateway.cache.store_pgvector.embed",
        lambda text: embed_calls.append(text) or [0.9] * 384,
    )
    db = FakeSession()
    entry = CacheStore().upsert_from_generation(
        "q", "a", "ns", db, query_vec=[0.2] * 384, ttl_seconds=60
    )
    assert embed_calls == []
    assert entry.vector.embedding == [0.2] * 384
    delta = entry.expires_at - datetime.now(UTC)
    assert timedelta(seconds=30) < delta < timedelta(seconds=90)


# --- CachePolicy boundary (pure logic seam shared with the store) --------------


def test_policy_accepts_boundary():
    from gateway.cache.policy import CachePolicy

    policy = CachePolicy(sim_threshold=0.92)
    assert policy.accepts(0.92) is True
    assert policy.accepts(0.9199) is False
    assert policy.accepts(0.5, threshold=0.4) is True


def test_purge_query_deletes_only_that_exact_query_in_namespace():
    """Eval retries purge their own earlier answer so a retry is not scored as
    a cache hit; scoped by exact query text + namespace, paraphrases untouched."""
    from gateway.cache.store_pgvector import CacheStore

    db = FakeSession(FakeResult(rowcount=1))
    deleted = CacheStore().purge_query("what is x", "eval", db)
    assert deleted == 1
    vec_sql, entry_sql = (_compiled(s) for s in db.statements)
    assert "DELETE FROM vectors" in vec_sql
    assert "vectors.kind" in vec_sql and "vectors.namespace" in vec_sql
    assert "vectors.chunk_text" in vec_sql
    assert "DELETE FROM cache_entries" in entry_sql
    assert "cache_entries.namespace" in entry_sql and "cache_entries.query" in entry_sql
    assert db.commit_calls == 1
