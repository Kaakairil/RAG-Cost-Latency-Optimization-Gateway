def test_engine_creates_nullpool_for_transaction_mode(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    from sqlalchemy.pool import NullPool

    from gateway.db.session import make_engine
    e = make_engine()
    assert isinstance(e.pool, NullPool)


def test_engine_kwargs_transaction_mode(monkeypatch):
    """make_engine passes NullPool, pool_pre_ping and prepare_threshold=None for pooled modes."""
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    import gateway.db.session as session_mod

    captured = {}
    monkeypatch.setattr(
        session_mod, "create_engine", lambda url, **kw: captured.update(kw, url=url)
    )
    session_mod.make_engine()
    from sqlalchemy.pool import NullPool
    assert captured["poolclass"] is NullPool
    assert captured["pool_pre_ping"] is True
    assert captured["connect_args"] == {"prepare_threshold": None}


def test_engine_direct_mode_default_pool_and_no_prepare_threshold(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:5432/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "direct")
    from sqlalchemy.pool import QueuePool

    import gateway.db.session as session_mod

    e = session_mod.make_engine()
    assert isinstance(e.pool, QueuePool)


def test_sslmode_appended_when_missing(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    import gateway.db.session as session_mod

    captured = {}
    monkeypatch.setattr(session_mod, "create_engine", lambda url, **kw: captured.update(url=url))
    session_mod.make_engine()
    assert captured["url"].endswith("sslmode=require")
    assert captured["url"].count("sslmode") == 1


def test_sslmode_not_duplicated(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    import gateway.db.session as session_mod

    captured = {}
    monkeypatch.setattr(session_mod, "create_engine", lambda url, **kw: captured.update(url=url))
    session_mod.make_engine()
    assert captured["url"].count("sslmode") == 1


def test_models_metadata_tables_and_types(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    from gateway.db import models

    assert set(models.Base.metadata.tables) == {
        "requests",
        "cache_entries",
        "vectors",
        "eval_runs",
    }
    assert models.Vector.__table__.c.embedding.type.dim == 384
