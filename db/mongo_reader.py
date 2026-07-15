from __future__ import annotations

from bson import ObjectId
from loguru import logger
from pymongo import MongoClient
from pymongo.collection import Collection

from config import settings


def _get_collection() -> Collection:
    client: MongoClient = MongoClient(settings.mongodb_uri)
    return client[settings.mongodb_db][settings.mongodb_collection]


def get_pendientes(
    batch_size: int | None = None,
    paises: list[str] | None = None,
) -> list[dict]:
    """Devuelve artículos con procesado=false, hasta batch_size documentos."""
    limit = batch_size if batch_size is not None else settings.batch_size
    col = _get_collection()

    filtro: dict = {"procesado": False}
    if paises:
        filtro["pais"] = {"$in": paises}

    documentos = list(col.find(filtro).limit(limit))
    logger.debug(f"Artículos pendientes obtenidos: {len(documentos)}")
    return documentos


def marcar_procesado(mongo_id: str) -> None:
    """Marca un artículo como procesado=true en MongoDB."""
    col = _get_collection()
    result = col.update_one(
        {"_id": ObjectId(mongo_id)},
        {"$set": {"procesado": True}},
    )
    if result.matched_count == 0:
        logger.warning(f"No se encontró documento con _id={mongo_id} para marcar procesado")
    else:
        logger.debug(f"Marcado procesado: {mongo_id}")


def get_stats() -> dict:
    """Retorna conteos de artículos por estado y país."""
    col = _get_collection()
    total = col.count_documents({})
    pendientes = col.count_documents({"procesado": False})
    procesados = col.count_documents({"procesado": True})

    pipeline = [
        {"$group": {"_id": "$pais", "total": {"$sum": 1}, "pendientes": {"$sum": {"$cond": [{"$eq": ["$procesado", False]}, 1, 0]}}}},
        {"$sort": {"total": -1}},
    ]
    por_pais = list(col.aggregate(pipeline))

    return {
        "total": total,
        "pendientes": pendientes,
        "procesados": procesados,
        "por_pais": por_pais,
    }
