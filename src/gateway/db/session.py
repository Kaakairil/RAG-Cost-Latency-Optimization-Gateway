"""Engine and session factory for the Supabase Postgres connection."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from gateway.config import Settings

_DIRECT_MODES = {"", "direct"}


def _ensure_sslmode(url: str) -> str:
    if "sslmode=" in url:
        return url
    return url + ("&" if "?" in url else "?") + "sslmode=require"


def make_engine() -> Engine:
    """Build the engine per PRD §8.5.

    Supabase pooler modes (transaction/session) get NullPool with server-side
    prepared statements disabled; direct connections use the default pool.
    """
    s = Settings()
    url = _ensure_sslmode(s.supabase_db_url)
    if s.supabase_pool_mode in _DIRECT_MODES:
        return create_engine(url, pool_pre_ping=True)
    return create_engine(
        url,
        pool_pre_ping=True,
        poolclass=NullPool,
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
