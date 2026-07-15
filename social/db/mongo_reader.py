from __future__ import annotations

from bson import ObjectId
from loguru import logger
from pymongo import MongoClient
from pymongo.collection import Collection

from social.config import settings


def _get_collection() -> Collection:
    client: MongoClient = MongoClient(settings.mongodb_uri)
    return client[settings.mongodb_db][settings.mongodb_collection]


def get_pendientes(batch_size: int | None = None) -> list[dict]:
    """Devuelve posts con status='pending_nlp', hasta batch_size documentos."""
    limit = batch_size if batch_size is not None else settings.batch_size
    col = _get_collection()
    documentos = list(col.find({"status": "pending_nlp"}).limit(limit))
    logger.debug(f"Posts pendientes obtenidos: {len(documentos)}")
    return documentos


def marcar_procesando(mongo_id: str) -> None:
    """Marca un post como status='processing' para evitar reprocesamiento concurrente."""
    col = _get_collection()
    col.update_one({"_id": ObjectId(mongo_id)}, {"$set": {"status": "processing"}})


def marcar_procesado(mongo_id: str, nlp_results: dict) -> None:
    """Guarda los resultados NLP y marca el post como status='processed'."""
    col = _get_collection()
    result = col.update_one(
        {"_id": ObjectId(mongo_id)},
        {"$set": {"nlp_results": nlp_results, "status": "processed"}},
    )
    if result.matched_count == 0:
        logger.warning(f"No se encontró documento con _id={mongo_id} para marcar procesado")
    else:
        logger.debug(f"Marcado procesado: {mongo_id}")


def marcar_error(mongo_id: str, error_log: str) -> None:
    """Marca un post como status='error' con el detalle del fallo."""
    col = _get_collection()
    col.update_one(
        {"_id": ObjectId(mongo_id)},
        {"$set": {"status": "error", "error_log": error_log}},
    )


def get_stats() -> dict:
    """Retorna conteos de posts por estado."""
    col = _get_collection()
    return {
        "total": col.count_documents({}),
        "pendientes": col.count_documents({"status": "pending_nlp"}),
        "procesando": col.count_documents({"status": "processing"}),
        "procesados": col.count_documents({"status": "processed"}),
        "errores": col.count_documents({"status": "error"}),
    }
