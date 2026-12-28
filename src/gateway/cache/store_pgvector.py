"""pgvector-backed semantic cache store.

`CacheStore` persists generation results as `CacheEntry` + `Vector`
(kind='cache') rows and performs the R1 lookup: nearest cache vector per
namespace among non-expired entries, with the similarity threshold applied
in Python (not SQL).
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from gateway.cache.embedder import embed
from gateway.cache.policy import CachePolicy
from gateway.db.models import CacheEntry, Vector


@dataclass(frozen=True)
class CacheHit:
    """Plain (non-ORM) cache lookup result.

    Carries the columns the request flow needs after the session is closed
    or rolled back. Holding scalars read inside the session means reading
    `query`/`answer`/`namespace` afterwards never raises
    `DetachedInstanceError`, unlike the ORM `CacheEntry` it replaces.
    """

    id: uuid.UUID
    query: str
    answer: str
    namespace: str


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
        return entry

    def find_similarity(
        self,
        query_vec: list[float],
        ns: str,
        db: Session,
        thresh: float | None = None,
    ) -> tuple[CacheHit, float] | None:
        """Like ``similarity`` but returns a plain ``CacheHit`` plus the score.

        Selects only the columns the request flow needs, read into scalars
        inside the session, so the result stays usable after `db.close()` /
        `db.rollback()`. The score is what gets reported as
        ``cache_similarity``; ``similarity`` (ORM entry) is used by callers
        that then mutate or refresh the entry.
        """
        distance = Vector.embedding.cosine_distance(query_vec)
        stmt = (
            select(
                CacheEntry.id,
                CacheEntry.query,
                CacheEntry.answer,
                CacheEntry.namespace,
                (1 - distance).label("similarity"),
            )
            .join(Vector, Vector.entry_id == CacheEntry.id)
            .where(CacheEntry.namespace == ns, CacheEntry.expires_at > func.now())
            .order_by(distance)
            .limit(1)
        )
        row = db.execute(stmt).first()
        db.rollback()  # no open read txn survives into the long generate below
        if row is None:
            return None
        hit_id, query, answer, hit_ns, score = row
        if not self.policy.accepts(score, thresh):
            return None
        return CacheHit(id=hit_id, query=query, answer=answer, namespace=hit_ns), float(score)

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

    def hit(self, hit_id: uuid.UUID, db: Session) -> None:
        """Increment `hit_count` for the cache entry with `hit_id` and commit.

        Id-only: takes the `CacheHit.id` from the lookup path, never a live
        ORM object, so nothing lazy-loads after a rollback. Uses a bulk
        UPDATE so no row is fetched into the session.
        """
        db.execute(
            update(CacheEntry)
            .where(CacheEntry.id == hit_id)
            .values(hit_count=CacheEntry.hit_count + 1)
        )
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

    def purge_query(self, query: str, ns: str, db: Session) -> int:
        """Delete the cache entries stored for this exact query text in `ns`.

        Used by the eval harness before re-attempting a query, so an answer a
        failed earlier attempt already cached is not counted as a cache hit.
        Paraphrases (different text) are untouched.
        """
        result = db.execute(
            delete(Vector).where(
                Vector.kind == CachePolicy.CACHE_KIND,
                Vector.namespace == ns,
                Vector.chunk_text == query,
            )
        )
        db.execute(
            delete(CacheEntry).where(CacheEntry.namespace == ns, CacheEntry.query == query)
        )
        db.commit()
        return result.rowcount

    def count_kind(self, kind: str, db: Session) -> int:
        """Count `vectors` rows of `kind`."""
        count = db.execute(
            select(func.count()).select_from(Vector).where(Vector.kind == kind)
        ).scalar()
        return int(count)
