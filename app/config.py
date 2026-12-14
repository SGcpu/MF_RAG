from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://postgres:postgres@localhost:5432/axis_mf_rag"

    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768

    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_abstention_threshold: float = 0.15

    # Redis & Enterprise Controls
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_threshold: float = 0.96
    semantic_cache_ttl_seconds: int = 86400
    idempotency_ttl_seconds: int = 3600


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
