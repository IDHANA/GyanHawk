"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings (evaluated dynamically from current env)."""

    # LLM settings
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "").strip()
    )
    llm_temperature: float = field(
        default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.1)
    )
    llm_max_tokens: int = field(
        default_factory=lambda: _get_int("LLM_MAX_TOKENS", 1024)
    )
    llm_timeout_seconds: int = field(
        default_factory=lambda: _get_int("LLM_TIMEOUT_SECONDS", 45)
    )

    # Embedding settings
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        ).strip()
    )
    embedding_device: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "cpu").strip()
    )

    # Chunking & Retrieval settings
    chunk_size_tokens: int = field(
        default_factory=lambda: _get_int("CHUNK_SIZE_TOKENS", 400)
    )
    chunk_overlap_tokens: int = field(
        default_factory=lambda: _get_int("CHUNK_OVERLAP_TOKENS", 50)
    )
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 5))
    rrf_k: int = field(default_factory=lambda: _get_int("RRF_K", 60))
    candidate_pool_k: int = field(
        default_factory=lambda: _get_int("CANDIDATE_POOL_K", 20)
    )

    # Storage & Limits
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", "data")).resolve()
    )
    max_file_size_mb: int = field(
        default_factory=lambda: _get_int("MAX_FILE_SIZE_MB", 15)
    )
    max_files_per_session: int = field(
        default_factory=lambda: _get_int("MAX_FILES_PER_SESSION", 20)
    )
    max_questions_per_session: int = field(
        default_factory=lambda: _get_int("MAX_QUESTIONS_PER_SESSION", 50)
    )
    cache_max_size: int = field(
        default_factory=lambda: _get_int("CACHE_MAX_SIZE", 256)
    )
    cache_ttl_seconds: int = field(
        default_factory=lambda: _get_int("CACHE_TTL_SECONDS", 3600)
    )

    # Logging
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper()
    )

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key and not self.gemini_api_key.startswith("your_"))
        if self.llm_provider in {"openai", "openai_compatible"}:
            return bool(self.openai_api_key and not self.openai_api_key.startswith("your_"))
        return False


def get_settings() -> Settings:
    """Return a fresh Settings instance (reads current environment)."""
    return Settings()
