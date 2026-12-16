"""Corpus retrieval over the pgvector `vectors` table (kind='corpus')."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.db.models import Vector

CORPUS_KIND = "corpus"


def retrieve(
    query_embedding: list[float],
    db: Session,
    k: int = 5,
    ns: str = "default",
) -> tuple[list[str], float]:
    """Return the `k` nearest corpus chunk texts for `ns` plus the top score.

    One SQL round trip: cosine distance ordered ascending, similarity is
    `1 - distance`. An empty result returns `([], 0.0)` so callers can route
    on a score that always exists.
    """
    distance = Vector.embedding.cosine_distance(query_embedding)
    stmt = (
        select(Vector.chunk_text, (1 - distance).label("similarity"))
        .where(Vector.kind == CORPUS_KIND, Vector.namespace == ns)
        .order_by(distance)
        .limit(k)
    )
    rows = db.execute(stmt).all()
    # Read-only pitfall: leave no open SELECT transaction behind — the caller
    # (routes_ask / eval baseline) blocks on a long local-LLM generate next,
    # and an unclosed read txn keeps the pooled connection busy until it is
    # dropped by Supabase's idle timeout.
    db.rollback()
    if not rows:
        return [], 0.0
    return [text for text, _ in rows], float(rows[0][1])
