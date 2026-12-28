def test_defaults_when_env_partial(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    from gateway.config import Settings

    # _env_file=None so the machine-local .env (model tags, etc.) can't leak
    # into the default-fallback assertions.
    s = Settings(_env_file=None)
    assert s.llm_small_model == "qwen3:4b-instruct"
    assert s.cache_sim_threshold == 0.92
    assert s.router_min_retrieval_score == 0.45

def test_invalid_threshold_fails(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")
    monkeypatch.setenv("CACHE_SIM_THRESHOLD", "1.5")
    import pytest

    from gateway.config import Settings

    with pytest.raises(Exception):  # noqa: B017
        Settings()
