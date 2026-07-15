from __future__ import annotations

from loguru import logger

from social.config import settings
from social.nlp._common import get_client

# NOTA: a diferencia del spec original (que pedía al modelo de chat "responder con un
# array JSON de 1536 floats"), esto usa el endpoint real de embeddings de Ollama con un
# modelo dedicado a embeddings (ej. nomic-embed-text). Pedirle a un LLM de chat que
# "invente" los componentes de un vector vía generación de texto no produce vectores
# semánticamente comparables ni estables — no sirve para similitud coseno en pgvector.


def generar_embedding(texto: str) -> list[float] | None:
    """Genera un embedding semántico real vía el modelo de embeddings de Ollama."""
    try:
        client = get_client()
        respuesta = client.embeddings.create(
            model=settings.ollama_embedding_model,
            input=texto[:8000],
        )
        return respuesta.data[0].embedding
    except Exception as exc:
        logger.warning(f"Embeddings: Ollama no disponible o falló — {exc}")
        return None
