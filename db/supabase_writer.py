from __future__ import annotations

from loguru import logger
from supabase import Client, create_client

from config import settings
from models import ArticuloAnalizado

_client: Client | None = None

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS articulos_analizados (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    mongo_id TEXT UNIQUE NOT NULL,
    url TEXT,
    fuente TEXT,
    pais TEXT,
    titulo TEXT,
    autor TEXT,
    fecha_publicacion TIMESTAMPTZ,
    sentimiento TEXT,
    score_sentimiento FLOAT,
    emocion_dominante TEXT,
    score_emocion FLOAT,
    sesgo_politico FLOAT,
    posicion_politica TEXT,
    score_objetividad FLOAT,
    razon_sesgo TEXT,
    entidades JSONB,
    embedding VECTOR(768),
    error_modulos JSONB,
    proveedor_sesgo TEXT,
    analizado_en TIMESTAMPTZ DEFAULT NOW()
);
"""

ALTER_TABLE_SQL = """
ALTER TABLE articulos_analizados ADD COLUMN IF NOT EXISTS proveedor_sesgo TEXT;
"""


def _get_client() -> Client:
    global _client
    if _client is None:
        _client = create_client(settings.supabase_url, settings.supabase_key)
    return _client


def setup_tabla() -> None:
    """Crea la tabla articulos_analizados si no existe. Requiere extensión pgvector activa."""
    client = _get_client()
    try:
        client.rpc("exec_sql", {"sql": CREATE_TABLE_SQL}).execute()
        client.rpc("exec_sql", {"sql": ALTER_TABLE_SQL}).execute()
        logger.info("Tabla articulos_analizados verificada/creada")
    except Exception as exc:
        # Algunos proyectos Supabase no exponen exec_sql; loguear y continuar.
        # La tabla debe existir previamente en ese caso.
        logger.warning(f"No se pudo ejecutar setup_tabla via RPC: {exc}")
        logger.warning("Asegúrate de que la tabla articulos_analizados existe en Supabase")
        logger.warning(f"Si la tabla ya existe, ejecuta manualmente: {ALTER_TABLE_SQL.strip()}")


def guardar(articulo: ArticuloAnalizado) -> bool:
    """
    Upsert del artículo en Supabase usando mongo_id como clave de conflicto.
    Retorna True si tuvo éxito, False si falló.
    """
    client = _get_client()
    data = articulo.to_supabase_dict()

    try:
        (
            client.table("articulos_analizados")
            .upsert(data, on_conflict="mongo_id")
            .execute()
        )
        logger.debug(f"Guardado en Supabase: {articulo.mongo_id}")
        return True
    except Exception as exc:
        logger.error(f"Error guardando {articulo.mongo_id} en Supabase: {exc}")
        return False
