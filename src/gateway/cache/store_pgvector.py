"""pgvector-backed semantic cache store.

`CacheStore` persists generation results as `CacheEntry` + `Vector`
(kind='cache') rows and performs the R1 lookup: nearest cache vector per
namespace among non-expired entries, with the similarity threshold applied
in Python (not SQL).
"""

from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from gateway.cache.embedder import embed
from gateway.cache.policy import CachePolicy
from gateway.db.models import CacheEntry, Vector


class CacheStore:
    """Semantic-cache persistence and lookup over the pgvector `vectors` table."""

    def __init__(self, policy: CachePolicy | None = None) -> None:
        self.policy = policy or CachePolicy()

    def similarity(
        self,
        query_vec: list[float],
        ns: str,
        db: Session,
        thresh: float | None = None,
    ) -> CacheEntry | None:
        """Return the nearest cached entry for `ns` when its similarity passes
        the threshold, else None.

        Threshold defaults to the policy's `sim_threshold`; per-call `thresh`
        overrides it. The threshold gate is applied in Python, after SQL
        returns the single best non-expired candidate (R1 SQL).
        """
        hit = self.find_similarity(query_vec, ns, db, thresh)
        return hit[0] if hit else None

    def find_similarity(
        self,
        query_vec: list[float],
        ns: str,
        db: Session,
        thresh: float | None = None,
    ) -> tuple[CacheEntry, float] | None:
        """Like ``similarity`` but also returns the winning cosine similarity.

        The score is what the request flow reports as ``cache_similarity``;
        ``similarity`` discards it, so the route calls this on the cache-hit
        path and ``similarity`` elsewhere.
        """
        distance = Vector.embedding.cosine_distance(query_vec)
        stmt = (
            select(CacheEntry, (1 - distance).label("similarity"))
            .join(Vector, Vector.entry_id == CacheEntry.id)
            .where(CacheEntry.namespace == ns, CacheEntry.expires_at > func.now())
            .order_by(distance)
            .limit(1)
        )
        row = db.execute(stmt).first()
        db.rollback()  # no open read txn survives into the long generate below
        if row is None:
            return None
        entry, score = row
        if not self.policy.accepts(score, thresh):
            return None
        return entry, float(score)

    def upsert_from_generation(
        self,
        query: str,
        answer: str,
        ns: str,
        db: Session,
        query_vec: list[float] | None = None,
        ttl_seconds: int | None = None,
    ) -> CacheEntry:
        """Persist a generation result as a new CacheEntry + Vector (kind='cache').

        When `query_vec` is omitted the query is embedded via Ollama. TTL
        defaults to the policy's `ttl_seconds`. Commits the session.
        """
        vec = query_vec if query_vec is not None else embed(query)
        ttl = self.policy.ttl_seconds if ttl_seconds is None else ttl_seconds
        entry = CacheEntry(
            query=query,
            answer=answer,
            namespace=ns,
            expires_at=datetime.now(UTC) + timedelta(seconds=ttl),
        )
        entry.vector = Vector(
            kind=CachePolicy.CACHE_KIND,
            chunk_text=query,
            metadata_={"answer_chars": len(answer)},
            embedding=vec,
            namespace=ns,
        )
        db.add(entry)
        db.commit()
        return entry

    def hit(self, entry: CacheEntry, db: Session) -> None:
        """Increment `entry.hit_count` and commit."""
        entry.hit_count = (entry.hit_count or 0) + 1
        db.commit()

    def purge_kind(self, kind: str, db: Session) -> int:
        """Delete `vectors` rows where kind matches, then the CacheEntry rows
        they orphaned. Each cache vector is its entry's only vector, so for
        kind='cache' every cache entry is orphaned; corpus vectors carry
        entry_id NULL and never orphan entries (Vector.entry_id is a one-way
        FK — deleting the vector without the entry would orphan it)."""
        result = db.execute(delete(Vector).where(Vector.kind == kind))
        if kind == CachePolicy.CACHE_KIND:
            db.execute(delete(CacheEntry))
        db.commit()
        return result.rowcount

    def purge_namespace(self, kind: str, ns: str, db: Session) -> int:
        """Delete `vectors` rows of `kind` scoped to `ns`, then the CacheEntry
        rows in `ns` they orphaned (a cache entry's only vector is kind='cache'
        and lives in the entry's namespace)."""
        result = db.execute(
            delete(Vector).where(Vector.kind == kind, Vector.namespace == ns)
        )
        if kind == CachePolicy.CACHE_KIND:
            db.execute(delete(CacheEntry).where(CacheEntry.namespace == ns))
        db.commit()
        return result.rowcount

    def count_kind(self, kind: str, db: Session) -> int:
        """Count `vectors` rows of `kind`."""
        count = db.execute(
            select(func.count()).select_from(Vector).where(Vector.kind == kind)
        ).scalar()
        return int(count)
