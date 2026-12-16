"""Unit tests for gateway.rag (fake session and fake LLM; no DB, no Ollama).

Pins the baseline RAG contract: retrieval returns top-k corpus texts with
the top similarity score, generation grounds the answer in the retrieved
context, and the pipeline orchestrates embed -> retrieve -> generate with
the large model as default.
"""

import pytest


@pytest.fixture(autouse=True)
def _cfg_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class FakeSession:
    def __init__(self, rows):
        self.result = FakeResult(rows)
        self.statements = []
        self.rollback_calls = 0

    def execute(self, stmt):
        self.statements.append(stmt)
        return self.result

    def rollback(self):
        """Mirror sqlalchemy.orm.Session: close the current read txn."""
        self.rollback_calls += 1


class FakeLLM:
    def __init__(self, text="answer"):
        self.text = text
        self.calls = []

    def generate(self, prompt, context, model, **kwargs):
        self.calls.append(
            {"prompt": prompt, "context": context, "model": model, **kwargs}
        )
        from gateway.llm.base import LLMOutput

        return LLMOutput(text=self.text, input_tokens=11, output_tokens=7)


def test_retrieve_returns_top_k_texts_and_top_score():
    from gateway.rag.retriever import retrieve

    db = FakeSession([("chunk one", 0.91), ("chunk two", 0.77)])

    texts, score = retrieve([0.1, 0.2], db, k=2, ns="docs")

    assert texts == ["chunk one", "chunk two"]
    assert score == pytest.approx(0.91)
    assert len(db.statements) == 1


def test_retrieve_empty_result_returns_empty_and_zero_score():
    from gateway.rag.retriever import retrieve

    texts, score = retrieve([0.1, 0.2], FakeSession([]))

    assert texts == []
    assert score == 0.0


def test_retrieve_filters_on_corpus_kind_and_namespace():
    from gateway.rag.retriever import CORPUS_KIND, retrieve

    db = FakeSession([("chunk", 0.5)])
    retrieve([0.1], db, k=3, ns="eval")

    stmt = db.statements[0]
    params = stmt.compile().params
    assert CORPUS_KIND in params.values()
    assert "eval" in params.values()
    assert "vectors" in str(stmt)


def test_generate_grounds_prompt_in_context():
    from gateway.rag.generator import generate

    llm = FakeLLM()
    out = generate(llm, "How do I install?", "chunk one\n\nchunk two", "qwen3:8b")

    assert out.text == "answer"
    call = llm.calls[0]
    assert call["prompt"] == "How do I install?"
    assert "ONLY the context" in call["context"]
    assert "chunk one" in call["context"]
    assert call["model"] == "qwen3:8b"


def test_pipeline_uses_large_model_by_default():
    from gateway.config import settings
    from gateway.rag.pipeline import ask

    db = FakeSession([("chunk one", 0.9)])
    llm = FakeLLM(text="grounded")

    result = ask("question?", llm, db, query_vec=[0.1, 0.2])

    assert result.answer == "grounded"
    assert result.model == settings.llm_large_model
    assert result.chunks == ["chunk one"]
    assert result.top_score == pytest.approx(0.9)
    assert llm.calls[0]["model"] == settings.llm_large_model
    assert "chunk one" in llm.calls[0]["context"]


def test_pipeline_model_override_is_used():
    from gateway.rag.pipeline import ask

    llm = FakeLLM()
    result = ask("question?", llm, FakeSession([]), model="qwen3:4b", query_vec=[0.1])

    assert result.model == "qwen3:4b"
    assert llm.calls[0]["model"] == "qwen3:4b"


def test_pipeline_embeds_query_when_no_vector_given(monkeypatch):
    from gateway.rag import pipeline

    seen = {}

    def fake_embed(query):
        seen["query"] = query
        return [0.3, 0.4]

    monkeypatch.setattr(pipeline, "embed", fake_embed)
    llm = FakeLLM()

    pipeline.ask("embed me", llm, FakeSession([]))

    assert seen["query"] == "embed me"
