"""Unit tests for gateway.cache.embedder (HTTP mocked; no network)."""

import math

import pytest


@pytest.fixture(autouse=True)
def _cfg_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")


def _fake_response(embeddings, status_code=200):
    class FakeResponse:
        def __init__(self):
            self.status_code = status_code

        def json(self):
            return {"embeddings": embeddings}

    return FakeResponse()


def test_embed_batch_normalized(monkeypatch):
    from gateway.cache.embedder import embed_batch
    from gateway.config import settings

    vec_a = [0.5] * 384
    vec_b = [1.0 / 16] * 384
    captured = {}

    def fake_post(payload):
        captured["payload"] = payload
        return {"embeddings": [vec_a, vec_b]}

    monkeypatch.setattr("gateway.cache.embedder._httpx_post", fake_post)
    result = embed_batch(["a", "b"])

    assert len(result) == 2
    assert captured["payload"]["model"] == settings.embed_model
    assert captured["payload"]["input"] == ["a", "b"]
    for v in result:
        assert len(v) == 384
        assert abs(sum(x * x for x in v) - 1.0) < 1e-3


def test_embed_single(monkeypatch):
    from gateway.cache.embedder import embed

    def fake_post(payload):
        assert payload["input"] == ["hello"]
        return {"embeddings": [[1.0] * 384]}

    monkeypatch.setattr("gateway.cache.embedder._httpx_post", fake_post)
    v = embed("hello")
    assert len(v) == 384
    assert abs(sum(x * x for x in v) - 1.0) < 1e-3


def test_embed_non_200_raises(monkeypatch):
    from gateway.cache.embedder import EmbedError, embed

    def fake_post(payload):
        raise EmbedError("ollama /api/embed returned 500")

    monkeypatch.setattr("gateway.cache.embedder._httpx_post", fake_post)
    with pytest.raises(EmbedError):
        embed("hello")


def test_missing_embeddings_key_raises(monkeypatch):
    from gateway.cache.embedder import EmbedError, embed_batch

    monkeypatch.setattr(
        "gateway.cache.embedder._httpx_post", lambda payload: {"unexpected": True}
    )
    with pytest.raises(EmbedError):
        embed_batch(["a"])


def test_zero_vector_left_unchanged(monkeypatch):
    from gateway.cache.embedder import embed

    monkeypatch.setattr(
        "gateway.cache.embedder._httpx_post", lambda payload: {"embeddings": [[0.0] * 384]}
    )
    v = embed("empty")
    assert v == [0.0] * 384
    assert all(not math.isnan(x) for x in v)


def test_httpx_post_maps_non_200_to_embed_error(monkeypatch):
    from gateway.cache import embedder
    from gateway.cache.embedder import EmbedError

    class FakeResponse:
        status_code = 500
        text = "internal error"

    monkeypatch.setattr(
        "gateway.cache.embedder._client.post", lambda *args, **kwargs: FakeResponse()
    )
    with pytest.raises(EmbedError, match="500"):
        embedder._httpx_post({"model": "m", "input": ["a"]})


def test_length_mismatch_raises(monkeypatch):
    from gateway.cache.embedder import EmbedError, embed_batch

    monkeypatch.setattr(
        "gateway.cache.embedder._httpx_post",
        lambda payload: {"embeddings": [[0.5] * 384]},  # 1 vector for 2 texts
    )
    with pytest.raises(EmbedError):
        embed_batch(["a", "b"])


@pytest.mark.integration
def test_embed_batch_live():
    from gateway.cache.embedder import embed_batch

    result = embed_batch(["hello", "world"])
    assert len(result) == 2
    for v in result:
        assert len(v) == 384
        assert abs(sum(x * x for x in v) - 1.0) < 1e-3
