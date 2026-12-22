"""Embedding client for local Ollama `/api/embed`.

Pure httpx — no torch / sentence-transformers. Vectors are L2-normalized
before returning so downstream cosine similarity is a plain dot product.
"""

import math

import httpx

from gateway.config import settings

# One shared connection pool for the gateway's lifetime; every embed gets the
# same 60s socket timeout (fix 2.8). httpx.Client is thread-safe once created.
_client = httpx.Client(timeout=60.0)


class EmbedError(Exception):
    """Raised when the Ollama embedding endpoint fails or responds badly."""


def _httpx_post(payload: dict) -> dict:
    """POST `payload` to Ollama /api/embed and return parsed JSON.

    Module-level so tests can monkeypatch it. Raises EmbedError on any
    HTTP, connection, or non-200 failure.
    """
    try:
        response = _client.post(
            f"{settings.ollama_url}/api/embed",
            json=payload,
        )
    except httpx.HTTPError as exc:
        raise EmbedError(f"ollama /api/embed request failed: {exc}") from exc
    if response.status_code != 200:
        raise EmbedError(
            f"ollama /api/embed returned {response.status_code}: {response.text[:200]}"
        )
    return response.json()


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector  # zero vector stays zero — no NaN
    return [x / norm for x in vector]


def embed_batch(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Embed a batch of texts; returns one L2-normalized vector each.

    `model` overrides `settings.embed_model` per call (used by the embedder
    comparison); default keeps the configured model.
    """
    payload = {"model": model or settings.embed_model, "input": texts}
    data = _httpx_post(payload)
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise EmbedError(f"ollama /api/embed bad response shape: {data!r:.200}")
    return [_normalize(list(vector)) for vector in embeddings]


def embed(text: str, model: str | None = None) -> list[float]:
    """Embed a single text; returns an L2-normalized vector."""
    return embed_batch([text], model=model)[0]
