"""Configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    llm_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    data_dir: Path = field(default_factory=lambda: Path("data"))
    persist_dir: Path = field(default_factory=lambda: Path("storage"))
    chunk_size: int = 1024
    chunk_overlap: int = 200
    top_k: int = 4
    similarity_threshold: float = 0.0
    temperature: float = 0.1

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")

    def with_overrides(self, **overrides) -> "Settings":
        """Return a copy with any non-None overrides applied."""
        clean = {k: v for k, v in overrides.items() if v is not None}
        for key in ("data_dir", "persist_dir"):
            if key in clean:
                clean[key] = Path(clean[key])
        return replace(self, **clean)


def load_settings(env_file: str | os.PathLike | None = None) -> Settings:
    """Build Settings from the environment, loading a .env file first if present."""
    load_dotenv(env_file, override=False)
    return Settings(
        llm_model=_env("RAG_LLM_MODEL", Settings.llm_model),
        embed_model=_env("RAG_EMBED_MODEL", Settings.embed_model),
        data_dir=Path(_env("RAG_DATA_DIR", "data")),
        persist_dir=Path(_env("RAG_PERSIST_DIR", "storage")),
        chunk_size=int(_env("RAG_CHUNK_SIZE", str(Settings.chunk_size))),
        chunk_overlap=int(_env("RAG_CHUNK_OVERLAP", str(Settings.chunk_overlap))),
        top_k=int(_env("RAG_TOP_K", str(Settings.top_k))),
        similarity_threshold=float(
            _env("RAG_SIMILARITY_THRESHOLD", str(Settings.similarity_threshold))
        ),
        temperature=float(_env("RAG_TEMPERATURE", str(Settings.temperature))),
    )
