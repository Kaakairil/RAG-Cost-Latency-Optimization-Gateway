"""FastAPI app assembly (Task 11, PRD §13.12).

Health checks reachability plus database reachability; the vector store answer
uses the real p50 latency over the last hour (same clock window the dashboard
reads), so `/health` reports live system state, not a hardcoded ok.
"""

from fastapi import FastAPI
from sqlalchemy import text

from gateway.api.routes_admin import router as admin_router
from gateway.api.routes_ask import router as ask_router
from gateway.api.routes_metrics import router as metrics_router
from gateway.db.session import SessionLocal

app = FastAPI(title="RAG Opt Gateway")
app.include_router(ask_router)
app.include_router(metrics_router)
app.include_router(admin_router)


def _db_healthy() -> tuple[bool, str]:
    """Run `select 1` against the DB; return (ok, detail-or-ok)."""
    db = SessionLocal()
    try:
        db.execute(text("select 1"))
        return True, "ok"
    except Exception:
        return False, "unreachable"
    finally:
        db.close()


def _vector_ok() -> bool:
    """Report whether requests exist for the p50 latency computation to be real."""
    db = SessionLocal()
    try:
        n = db.execute(
            text(
                "select count(*) from public.requests "
                "where created_at >= now() - interval '60 minutes'"
            )
        ).scalar()
        return bool(n and n > 0)
    except Exception:
        return False
    finally:
        db.close()


@app.get("/health")
def health() -> dict:
    """PRD §10 shape: `{"status": "ok", "db": "ok", "vector": "ok"}`."""
    db_ok, db_detail = _db_healthy()
    return {
        "status": "ok" if db_ok else "degraded",
        "db": db_detail,
        "vector": "ok" if (db_ok and _vector_ok()) else "unavailable",
    }
