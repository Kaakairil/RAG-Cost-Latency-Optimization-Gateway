"""Integration tests for gateway.rag against real Supabase pgvector.

Inserts corpus vectors (kind='corpus') into a throwaway namespace and checks
that `retrieve` orders by real cosine similarity and that the pipeline
grounds its answer in the retrieved chunk. No Ollama needed: embeddings are
hand-written 384-dim vectors and the LLM is a stub. Gated: marked
`integration` (deselected by default) and skipped unless SUPABASE_DB_URL
points at a real database.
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
    from gateway.db.models import Vector
    from gateway.db.session import SessionLocal

    session = SessionLocal()
    try:
        session.execute(select(text("'[1,2,3]'::vector")))
    except Exception as exc:  # noqa: BLE001 - any failure means unusable pgvector
        session.close()
        pytest.skip(f"pgvector type unavailable on target Postgres: {exc}")

    created: list[str] = []

    def new_ns() -> str:
        ns = f"itest-rag-{uuid.uuid4().hex[:12]}"
        created.append(ns)
        return ns

    yield session, new_ns

    for ns in created:
        session.execute(delete(Vector).where(Vector.namespace == ns))
    session.commit()
    session.close()


def _vec(offset: int) -> list[float]:
    """Unit-ish 384-dim vector pointing along a distinct axis."""
    vec = [0.0] * 384
    vec[offset] = 1.0
    return vec


class StubLLM:
    def __init__(self, text: str = "stubbed answer"):
        self.text = text
        self.calls: list[dict] = []

    def generate(self, prompt, context, model, **kwargs):
        self.calls.append({"prompt": prompt, "context": context, "model": model})
        from gateway.llm.base import LLMOutput

        return LLMOutput(text=self.text, input_tokens=5, output_tokens=3)


def _insert_corpus(session, ns: str, chunks: list[tuple[str, list[float]]]) -> None:
    from gateway.db.models import Vector

    for chunk_text, vec in chunks:
        session.add(
            Vector(
                kind="corpus",
                chunk_text=chunk_text,
                metadata_={},
                namespace=ns,
                embedding=vec,
            )
        )
    session.commit()


@pytest.mark.integration
def test_retrieve_orders_by_real_cosine_similarity(db):
    from gateway.rag.retriever import retrieve

    session, new_ns = db
    ns = new_ns()
    _insert_corpus(
        session,
        ns,
        [("near chunk", _vec(0)), ("far chunk", _vec(1))],
    )

    texts, score = retrieve(_vec(0), session, k=2, ns=ns)

    assert texts[0] == "near chunk"
    assert score == pytest.approx(1.0, abs=1e-6)


@pytest.mark.integration
def test_retrieve_respects_namespace_and_kind(db):
    from gateway.db.models import Vector
    from gateway.rag.retriever import retrieve

    session, new_ns = db
    ns = new_ns()
    _insert_corpus(session, ns, [("corpus chunk", _vec(0))])
    session.add(
        Vector(
            kind="cache",
            chunk_text="cache chunk",
            metadata_={},
            namespace=ns,
            embedding=_vec(0),
        )
    )
    session.commit()

    texts, _ = retrieve(_vec(0), session, k=5, ns=ns)

    assert texts == ["corpus chunk"]


@pytest.mark.integration
def test_pipeline_grounds_answer_in_retrieved_chunk(db):
    from gateway.rag.pipeline import ask

    session, new_ns = db
    ns = new_ns()
    _insert_corpus(session, ns, [("FastAPI runs on ASGI servers", _vec(0))])
    llm = StubLLM()

    result = ask("how does fastapi run?", llm, session, ns=ns, query_vec=_vec(0))

    assert result.chunks == ["FastAPI runs on ASGI servers"]
    assert result.answer == "stubbed answer"
    assert "FastAPI runs on ASGI servers" in llm.calls[0]["context"]
