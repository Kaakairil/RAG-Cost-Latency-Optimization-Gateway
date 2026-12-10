"""Baseline RAG pipeline: embed query -> retrieve corpus -> generate."""

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from gateway.cache.embedder import embed
from gateway.config import settings
from gateway.llm.base import LLMClient, LLMOutput
from gateway.rag.generator import generate
from gateway.rag.retriever import retrieve


@dataclass
class RagResult:
    """Baseline answer plus everything the request logger needs."""

    answer: str
    chunks: list[str]
    top_score: float
    model: str
    output: LLMOutput = field(repr=False)


def ask(
    query: str,
    llm: LLMClient,
    db: Session,
    model: str | None = None,
    k: int | None = None,
    ns: str = "default",
    query_vec: list[float] | None = None,
) -> RagResult:
    """Answer `query` with no cache and no router: always the large model.

    This is the baseline arm of the eval harness — identical generation
    settings to the optimized path, minus cache, routing and fallback.
    """
    vec = query_vec if query_vec is not None else embed(query)
    chunks, top_score = retrieve(
        vec, db, k=settings.retrieval_top_k if k is None else k, ns=ns
    )
    chosen = settings.llm_large_model if model is None else model
    output = generate(llm, query, "\n\n".join(chunks), chosen)
    return RagResult(
        answer=output.text,
        chunks=chunks,
        top_score=top_score,
        model=chosen,
        output=output,
    )
