"""POST /ask request flow (spec §Request flow, PRD §13.9).

End-to-end pipeline: embed -> semantic-cache lookup -> retrieval -> heuristic
routing (small/large) -> grounded generation -> fallback on low confidence ->
cache write -> request logging. Returns one answer plus a PRD §13.9 meta block.

`settings` is a module-level singleton; routing, model and threshold knobs are
read off it (PRD §13.9 uses `settings` the same way). The module exposes
`CacheStore`, `retrieve`, `embed`, `get_db` and `settings` as module-level
names so unit tests can monkeypatch each seam.
"""

from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from gateway.cache.embedder import EmbedError, embed
from gateway.cache.store_pgvector import CacheStore
from gateway.config import settings
from gateway.db.session import get_db
from gateway.llm.base import LLMError
from gateway.llm.ollama_client import OllamaClient
from gateway.observability.cost import compute_cost
from gateway.observability.logger import log_request
from gateway.rag.generator import INSTRUCTION
from gateway.rag.retriever import retrieve
from gateway.router.fallback import confidence, should_fallback
from gateway.router.heuristic import decide

_DEFAULT_NS = "default"

router = APIRouter()


class AskRequest(BaseModel):
    query: str
    namespace: str | None = None
    user_id: str | None = None


@router.post("/ask")
def post_ask(body: AskRequest, db: Session = Depends(get_db)) -> dict:
    """FastAPI binding for `ask` (PRD §13.9): deserialize, call, serialize."""
    return ask(
        body.query,
        OllamaClient(),
        db,
        namespace=body.namespace,
        user_id=body.user_id,
    )


def ask(query: str, llm, db, *, namespace: str | None = None, user_id: str | None = None) -> dict:
    """Answer `query` and record one Request row. Return `{answer, meta}` per
    PRD §13.9; meta has exactly the keys `request_id, route, model, cache_hit,
    cache_similarity, fallback, cost_usd, latency_ms, retrieval_ms,
    generation_ms`.

    Sync flow by design: the MVP serves one local Ollama backend, so a plain
    block-call pipeline is the correct shape (PRD §13.9). `db` is a SQLAlchemy
    Session; a row is committed on every call, including the 503-fatal LLMError
    path (spec: log the request, then re-raise).
    """
    ns = namespace or _DEFAULT_NS
    t0 = time.perf_counter()
    rid = uuid.uuid4()
    store = CacheStore()
    try:
        query_vec = embed(query)
    except EmbedError:
        # Ollama down at embed time is the same 503 path as a failed
        # generation: log the request, then re-raise (plan: logger can't be
        # skipped on failure).
        log_request(
            db,
            request_id=rid,
            query=query,
            route="error",
            model=settings.embed_model,
            cache_hit=False,
            cache_similarity=None,
            fallback=False,
            cost_usd=0.0,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            retrieval_ms=None,
            generation_ms=None,
            user_id=user_id,
            namespace=ns,
        )
        raise

    # 1. semantic-cache lookup (R1): find_similarity returns CacheHit + score.
    hit = store.find_similarity(query_vec, ns, db)
    if hit is not None:
        entry, sim = hit
        store.hit(entry.id, db)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        log_request(
            db,
            request_id=rid,
            query=query,
            route="cache",
            model="cache",
            cache_hit=True,
            cache_similarity=sim,
            cost_usd=0.0,
            latency_ms=latency_ms,
            answer=entry.answer,
            user_id=user_id,
            namespace=ns,
        )
        return {
            "answer": entry.answer,
            "meta": {
                "request_id": str(rid),
                "route": "cache",
                "model": "cache",
                "cache_hit": True,
                "cache_similarity": sim,
                "fallback": False,
                "cost_usd": 0.0,
                "latency_ms": latency_ms,
                "retrieval_ms": None,
                "generation_ms": None,
            },
        }

    # 2. retrieval: top-k corpus chunks plus the top similarity score.
    t_ret = time.perf_counter()
    chunks, top_score = retrieve(query_vec, db, k=settings.retrieval_top_k, ns=ns)
    retrieval_ms = int((time.perf_counter() - t_ret) * 1000)
    context = "\n\n".join(chunks)

    # 3. heuristic routing (PRD §13.6): small is the cheap default. Thresholds
    # come from settings so config changes flow through (fix 0.2).
    route = decide(
        query,
        top_score,
        len(query.split()),
        min_retrieval_score=settings.router_min_retrieval_score,
        max_tokens_small=settings.router_max_tokens_small,
    )
    model = settings.llm_small_model if route == "small" else settings.llm_large_model

    # 4. grounded generation (spec: temperature 0, seed 42, top_p 0.9, top_k 40).
    t_gen = time.perf_counter()
    try:
        out = generate(llm, query, context, model)
    except LLMError:
        log_request(
            db,
            request_id=rid,
            query=query,
            route=route,
            model=model,
            cache_hit=False,
            cache_similarity=None,
            fallback=False,
            cost_usd=0.0,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            retrieval_ms=retrieval_ms,
            generation_ms=None,
            user_id=user_id,
            namespace=ns,
        )
        raise

    # 5. fallback (PRD §13.7): weak small-model answer -> re-run on large.
    fell_back = False
    if route == "small" and should_fallback(
        confidence(out.text, top_score), settings.fallback_confidence_threshold
    ):
        model = settings.llm_large_model
        out = generate(llm, query, context, model)
        fell_back = True
    generation_ms = int((time.perf_counter() - t_gen) * 1000)

    cost = compute_cost(model, out.input_tokens, out.output_tokens)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    # 6. cache write, then 7. log (spec order: upsert, log).
    store.upsert_from_generation(query, out.text, ns, db, query_vec=query_vec)
    log_request(
        db,
        request_id=rid,
        query=query,
        route=route,
        model=model,
        cache_hit=False,
        cache_similarity=None,
        fallback=fell_back,
        cost_usd=cost,
        latency_ms=latency_ms,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        answer=out.text,
        user_id=user_id,
        namespace=ns,
    )

    return {
        "answer": out.text,
        "meta": {
            "request_id": str(rid),
            "route": route,
            "model": model,
            "cache_hit": False,
            "cache_similarity": None,
            "fallback": fell_back,
            "cost_usd": cost,
            "latency_ms": latency_ms,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "input_tokens": out.input_tokens,
            "output_tokens": out.output_tokens,
        },
    }


def generate(llm, prompt: str, context: str, model: str):
    """Ground `prompt` and call the LLM with the spec's fixed sampling params."""
    return llm.generate(
        prompt,
        f"{INSTRUCTION}\nContext:\n{context}",
        model,
        temperature=0.0,
        seed=42,
        top_p=0.9,
        top_k=40,
    )
