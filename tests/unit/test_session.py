def test_engine_pools_client_side_for_transaction_mode(monkeypatch):
    """Reusing pooler connections avoids a ~1 s TLS handshake per session."""
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    from sqlalchemy.pool import QueuePool

    from gateway.db.session import make_engine
    e = make_engine()
    assert isinstance(e.pool, QueuePool)


def test_engine_kwargs_transaction_mode(monkeypatch):
    """Pooled modes: pre-ping, recycle before the pooler idles us out, and
    prepare_threshold=None (no server-side prepared statements)."""
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.setenv("SUPABASE_POOL_MODE", "transaction")
    import gateway.db.session as session_mod

    captured = {}
    monkeypatch.setattr(
        session_mod, "create_engine", lambda url, **kw: captured.update(kw, url=url)
    )
    session_mod.make_engine()
    assert "poolclass" not in captured
    assert captured["pool_pre_ping"] is True
    assert captured["pool_recycle"] == 300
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


def test_bare_postgres_scheme_uses_declared_psycopg3_driver(monkeypatch):
    """`postgresql://` (Supabase's copy-paste form) defaults to psycopg2 in
    SQLAlchemy, which is not a project dependency — a fresh install or the
    Docker image would fail to import it. The engine pins psycopg 3."""
    import gateway.db.session as session_mod

    for given in ("postgresql://u:p@h:6543/db", "postgres://u:p@h:6543/db"):
        monkeypatch.setenv("SUPABASE_DB_URL", given)
        captured = {}
        monkeypatch.setattr(
            session_mod, "create_engine", lambda url, c=captured, **kw: c.update(url=url)
        )
        session_mod.make_engine()
        assert captured["url"].startswith("postgresql+psycopg://u:p@h:6543/db")


def test_explicit_driver_is_left_alone(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg2://u:p@h:5432/db")
    import gateway.db.session as session_mod

    captured = {}
    monkeypatch.setattr(session_mod, "create_engine", lambda url, **kw: captured.update(url=url))
    session_mod.make_engine()
    assert captured["url"].startswith("postgresql+psycopg2://")
