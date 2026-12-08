def test_defaults_when_env_partial(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql+psycopg://u:p@h:6543/db?sslmode=require")
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    from gateway.config import settings
    assert settings.llm_small_model == "qwen3:4b"
    assert settings.cache_sim_threshold == 0.92

def test_invalid_threshold_fails(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "x")
    monkeypatch.setenv("CACHE_SIM_THRESHOLD", "1.5")
    import pytest

    from gateway.config import Settings

    with pytest.raises(Exception):  # noqa: B017
        Settings()
