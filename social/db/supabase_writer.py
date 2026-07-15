from __future__ import annotations

from loguru import logger
from supabase import Client, create_client

from social.config import settings
from social.models import PostAnalizado

_client: Client | None = None

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {settings.supabase_table} (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id TEXT UNIQUE NOT NULL,
    source TEXT,
    content TEXT,
    embedding VECTOR({settings.embedding_dim}),
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
"""

CREATE_INDEX_SQL = f"""
CREATE INDEX IF NOT EXISTS {settings.supabase_table}_embedding_idx
ON {settings.supabase_table} USING hnsw (embedding vector_cosine_ops);
"""


def _get_client() -> Client:
    global _client
    if _client is None:
        _client = create_client(settings.supabase_url, settings.supabase_key)
    return _client


def setup_tabla() -> None:
    """Crea la tabla trending_embeddings si no existe. Requiere extensión pgvector activa."""
    client = _get_client()
    try:
        client.rpc("exec_sql", {"sql": CREATE_TABLE_SQL}).execute()
        client.rpc("exec_sql", {"sql": CREATE_INDEX_SQL}).execute()
        logger.info(f"Tabla {settings.supabase_table} verificada/creada")
    except Exception as exc:
        logger.warning(f"No se pudo ejecutar setup_tabla via RPC: {exc}")
        logger.warning(f"Crea la tabla manualmente en Supabase:\n{CREATE_TABLE_SQL}\n{CREATE_INDEX_SQL}")


def guardar(post: PostAnalizado) -> bool:
    """Upsert del post en Supabase usando post_id como clave de conflicto."""
    client = _get_client()
    data = post.to_supabase_dict()

    try:
        client.table(settings.supabase_table).upsert(data, on_conflict="post_id").execute()
        logger.debug(f"Guardado en Supabase: {post.post_id}")
        return True
    except Exception as exc:
        logger.error(f"Error guardando {post.post_id} en Supabase: {exc}")
        return False
