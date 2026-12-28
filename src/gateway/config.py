"""Application settings loaded from environment and .env file.

`settings` is created at import time and raises loudly when required
configuration (SUPABASE_DB_URL) is missing — intentional fail-fast.
"""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Supabase (external)
    supabase_url: str = "https://your-project.supabase.co"
    supabase_service_role_key: str = ""
    supabase_db_url: str  # required — no default, fails loudly when absent
    supabase_pool_mode: str = "transaction"

    # Ollama
    ollama_url: str = "http://ollama:11434"
    embed_model: str = "all-minilm"
    llm_small_model: str = "qwen3:4b-instruct"
    llm_large_model: str = "qwen3:8b"
    # Per-generation client timeout. CPU-only 8B runs at ~1.5 tok/s, so a
    # long grounded answer can need >60 s; an answer beats a 503.
    llm_timeout_s: float = 120.0

    # Semantic cache
    cache_sim_threshold: float = 0.92
    cache_ttl_seconds: int = 86400

    # Retrieval & routing
    retrieval_top_k: int = 5
    router_max_tokens_small: int = 40
    # Calibrated 2026-12-29 by eval/calibrate_router.py (docs/routing.md):
    # small-model quality holds down to here; below it the large model helps.
    router_min_retrieval_score: float = 0.45
    fallback_confidence_threshold: float = 0.6

    # Eval
    eval_judge_model: str = "qwen3:8b"
    eval_namespace: str = "eval"

    # Admin
    admin_token: str = ""

    @field_validator("cache_sim_threshold")
    @classmethod
    def _validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"cache_sim_threshold must be in [0, 1], got {v}")
        return v

    @field_validator("cache_ttl_seconds")
    @classmethod
    def _validate_ttl(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"cache_ttl_seconds must be > 0, got {v}")
        return v


settings = Settings()
