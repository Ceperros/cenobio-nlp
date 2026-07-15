from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Variable de entorno requerida no encontrada: {name}")
    return value


def _parse_paises(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


@dataclass(frozen=True)
class Config:
    mongodb_uri: str
    mongodb_db: str
    mongodb_collection: str

    supabase_url: str
    supabase_key: str

    anthropic_api_key: str | None

    ollama_base_url: str
    ollama_model: str

    batch_size: int
    paises_activos: list[str]
    log_level: str

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            mongodb_uri=_require("MONGODB_URI"),
            mongodb_db=_require("MONGODB_DB"),
            mongodb_collection=_require("MONGODB_COLLECTION"),
            supabase_url=_require("SUPABASE_URL"),
            supabase_key=_require("SUPABASE_KEY"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            ollama_model=os.getenv("OLLAMA_MODEL", "mistral:7b"),
            batch_size=int(os.getenv("BATCH_SIZE", "20")),
            paises_activos=_parse_paises(os.getenv("PAISES_ACTIVOS")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


# Instancia global — se carga una sola vez al importar el módulo
settings = Config.from_env()
