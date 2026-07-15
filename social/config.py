from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class SocialConfig:
    mongodb_uri: str
    mongodb_db: str
    mongodb_collection: str

    supabase_url: str
    supabase_key: str
    supabase_table: str

    ollama_base_url: str
    ollama_chat_model: str
    ollama_embedding_model: str
    embedding_dim: int

    batch_size: int
    poll_interval_sin_pendientes: int
    confidence_threshold: float
    log_level: str

    @classmethod
    def from_env(cls) -> "SocialConfig":
        return cls(
            mongodb_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017/cenobio"),
            mongodb_db=os.getenv("MONGODB_DB", "cenobio"),
            mongodb_collection=os.getenv("SOCIAL_MONGODB_COLLECTION", "social_posts"),
            supabase_url=os.environ["SUPABASE_URL"],
            supabase_key=os.environ["SUPABASE_KEY"],
            supabase_table=os.getenv("SOCIAL_SUPABASE_TABLE", "trending_embeddings"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            ollama_chat_model=os.getenv("OLLAMA_SOCIAL_MODEL") or os.getenv("OLLAMA_MODEL", "llama2:latest"),
            ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            embedding_dim=int(os.getenv("SOCIAL_EMBEDDING_DIM", "768")),
            batch_size=int(os.getenv("SOCIAL_BATCH_SIZE", "50")),
            poll_interval_sin_pendientes=int(os.getenv("SOCIAL_POLL_INTERVAL", "300")),
            confidence_threshold=float(os.getenv("SOCIAL_CONFIDENCE_THRESHOLD", "0.65")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


# Instancia global — se carga una sola vez al importar el módulo
settings = SocialConfig.from_env()
