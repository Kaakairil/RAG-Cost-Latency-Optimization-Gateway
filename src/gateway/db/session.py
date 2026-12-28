"""Engine and session factory for the Supabase Postgres connection."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from gateway.config import Settings

_DIRECT_MODES = {"", "direct"}
_POOL_RECYCLE_S = 300


def _ensure_sslmode(url: str) -> str:
    if "sslmode=" in url:
        return url
    return url + ("&" if "?" in url else "?") + "sslmode=require"


def _ensure_driver(url: str) -> str:
    """Pin the psycopg 3 driver the project depends on.

    Supabase hands out `postgresql://` URLs; SQLAlchemy maps that bare scheme
    to psycopg2, which is not a dependency (and lacks `prepare_threshold`).
    An explicit `+driver` is respected.
    """
    for bare in ("postgresql://", "postgres://"):
        if url.startswith(bare):
            return "postgresql+psycopg://" + url[len(bare):]
    return url


def make_engine() -> Engine:
    """Build the engine per PRD §8.5.

    Supabase pooler modes (transaction/session) disable server-side prepared
    statements — the one piece of session state a transaction pooler cannot
    carry between backends. Connections are still pooled client-side: a fresh
    TLS + auth handshake to the pooler costs ~1 s per session from a distant
    region vs ~0.4 s on a reused one. `pool_pre_ping` drops connections the
    pooler closed; `pool_recycle` retires them before its idle timeout.
    Direct connections use the default pool.
    """
    s = Settings()
    url = _ensure_sslmode(_ensure_driver(s.supabase_db_url))
    if s.supabase_pool_mode in _DIRECT_MODES:
        return create_engine(url, pool_pre_ping=True)
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=_POOL_RECYCLE_S,
        connect_args={"prepare_threshold": None},
    )


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
