from __future__ import annotations

from loguru import logger
from sentence_transformers import SentenceTransformer

_modelo: SentenceTransformer | None = None

_MODELO_ID = "paraphrase-multilingual-mpnet-base-v2"
_MAX_TOKENS = 512


def _get_modelo() -> SentenceTransformer:
    global _modelo
    if _modelo is None:
        logger.info(f"Cargando modelo de embeddings {_MODELO_ID}...")
        _modelo = SentenceTransformer(_MODELO_ID)
        logger.info("Modelo de embeddings cargado")
    return _modelo


def _truncar(texto: str, max_tokens: int = _MAX_TOKENS) -> str:
    palabras = texto.split()
    if len(palabras) <= max_tokens:
        return texto
    return " ".join(palabras[:max_tokens])


def generar(texto: str) -> list[float]:
    """
    Genera embedding de 768 dimensiones para el texto dado.
    Trunca a 512 tokens si es necesario.
    """
    modelo = _get_modelo()
    texto_truncado = _truncar(texto)
    vector = modelo.encode(texto_truncado, normalize_embeddings=True)
    return vector.tolist()
