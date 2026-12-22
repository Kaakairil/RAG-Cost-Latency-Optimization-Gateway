"""POST /admin/cache/invalidate route (Task 11, PRD §10 stretch).

Clears the semantic cache (`kind='cache'` vectors) for one namespace and
returns 204. The request body is `{"namespace": "..."}`; the field is
required so a stray call cannot nuke every namespace by accident.

The route is guarded by the shared `ADMIN_TOKEN` (fix 2.7): requests must
carry it in the `X-Admin-Token` header. A missing, empty, or mismatched
token is rejected with 401 before any DB work.
"""

from fastapi import APIRouter, Depends, Header, status
from fastapi.exceptions import HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from gateway.cache.policy import CachePolicy
from gateway.cache.store_pgvector import CacheStore
from gateway.config import settings
from gateway.db.session import get_db

router = APIRouter(prefix="/admin", tags=["admin"])


class InvalidateRequest(BaseModel):
    namespace: str


@router.post("/cache/invalidate", status_code=status.HTTP_204_NO_CONTENT)
def cache_invalidate(
    body: InvalidateRequest,
    db: Session = Depends(get_db),
    x_admin_token: str | None = Header(default=None),
) -> None:
    """Delete `kind='cache'` vectors in `body.namespace`; purge the orphaned
    CacheEntries in the same session so the delete is atomic."""

    if not settings.admin_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="admin_token not configured",
        )
    if x_admin_token != settings.admin_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing X-Admin-Token",
        )

    CacheStore().purge_namespace(CachePolicy.CACHE_KIND, body.namespace, db)
    return None
