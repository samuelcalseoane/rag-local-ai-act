"""Configuración leída de variables de entorno (y de un fichero .env si existe)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Carga un .env sencillo (CLAVE=valor) sin pisar variables ya definidas."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    database_url: str
    ollama_url: str
    embed_model: str
    embed_dim: int
    llm_provider: str  # "ollama" | "openai_compat"
    llm_model: str
    llm_base_url: str
    llm_api_key: str
    top_k_norm: int
    top_k_recitals: int
    min_similarity: float
    chunk_max_chars: int
    chunk_overlap_chars: int
    traces_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        env = os.environ.get
        return cls(
            database_url=env("DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag"),
            ollama_url=env("OLLAMA_URL", "http://localhost:11434"),
            embed_model=env("EMBED_MODEL", "nomic-embed-text"),
            embed_dim=int(env("EMBED_DIM", "768")),
            llm_provider=env("LLM_PROVIDER", "ollama"),
            llm_model=env("LLM_MODEL", "gpt-oss:20b"),
            llm_base_url=env("LLM_BASE_URL", ""),
            llm_api_key=env("LLM_API_KEY", ""),
            top_k_norm=int(env("TOP_K_NORMA", "4")),
            top_k_recitals=int(env("TOP_K_CONSIDERANDOS", "2")),
            min_similarity=float(env("MIN_SIMILARITY", "0.35")),
            chunk_max_chars=int(env("CHUNK_MAX_CHARS", "1200")),
            chunk_overlap_chars=int(env("CHUNK_OVERLAP_CHARS", "200")),
            traces_dir=Path(env("TRACES_DIR", "traces")),
        )
