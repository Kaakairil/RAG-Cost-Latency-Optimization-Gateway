"""Integration tests for Task 12 ingest against real Supabase.

Gated: skipped unless SUPABASE_DB_URL points at a real database with
pgvector. Ollama's `embed_batch` is monkeypatched to a deterministic unit
vector so the test exercises the full DB path (chunk -> hash -> insert ->
skip) without a running Ollama. Runs must be `python -m pytest` from the
repo root so the root-level `ingest` package resolves.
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
    """Real Session plus a unique namespace; cleans its corpus rows after."""
    from gateway.db.models import Vector
    from gateway.db.session import SessionLocal

    session = SessionLocal()
    try:
        session.execute(select(text("'[1,2,3]'::vector")))
    except Exception as exc:  # noqa: BLE001 - unusable pgvector means skip
        session.close()
        pytest.skip(f"pgvector type unavailable on target Postgres: {exc}")

    ns = f"ingest-{uuid.uuid4().hex[:12]}"
    yield session, ns

    session.execute(delete(Vector).where(Vector.namespace == ns))
    session.commit()
    session.close()


@pytest.fixture
def fake_embed(monkeypatch):
    """Deterministic 384-dim unit vector, no Ollama."""
    import ingest.ingest as ing

    def _emb(texts):
        return [[1.0 / 19.5959] * 384 for _ in texts]

    monkeypatch.setattr(ing, "embed_batch", _emb)
    return _emb


@pytest.mark.integration
def test_authored_pages_load_into_corpus_and_idempotent(db, fake_embed, tmp_path):
    from ingest.ingest import run

    session, ns = db
    (tmp_path / "intro.md").write_text(
        "# Introduction\n\nThis gateway optimizes RAG cost and latency.\n\n"
        "## More\n\nIt caches answers."
    )
    (tmp_path / "cache.md").write_text(
        "# Cache\n\nSemantic cache stores previous answers by embedding similarity."
    )

    first = run("authored", namespace=ns, db=session, authored_dir=tmp_path)

    assert first["ingested"] >= 2
    assert first["skipped"] == 0
    assert first["total_corpus"] == first["ingested"]

    second = run("authored", namespace=ns, db=session, authored_dir=tmp_path)

    assert second["ingested"] == 0
    assert second["skipped"] == first["total_corpus"]
    assert second["total_corpus"] == first["total_corpus"]
