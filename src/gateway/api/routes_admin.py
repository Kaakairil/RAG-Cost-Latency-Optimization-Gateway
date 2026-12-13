"""POST /admin/cache/invalidate route (Task 11, PRD §10 stretch).

Clears the semantic cache (`kind='cache'` vectors) for one namespace and
returns 204. The request body is `{"namespace": "..."}`; the field is
required so a stray call cannot nuke every namespace by accident.
"""

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from gateway.cache.policy import CachePolicy
from gateway.cache.store_pgvector import CacheStore
from gateway.db.session import get_db

router = APIRouter(prefix="/admin", tags=["admin"])


class InvalidateRequest(BaseModel):
    namespace: str


@router.post("/cache/invalidate", status_code=status.HTTP_204_NO_CONTENT)
def cache_invalidate(body: InvalidateRequest, db: Session = Depends(get_db)) -> None:
    """Delete `kind='cache'` vectors in `body.namespace`; purge the orphaned
    CacheEntries in the same session so the delete is atomic."""
    CacheStore().purge_namespace(CachePolicy.CACHE_KIND, body.namespace, db)
    return None
