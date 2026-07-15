from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ArticuloAnalizado:
    # Identidad
    mongo_id: str
    url: str
    fuente: str
    pais: str
    titulo: str
    autor: str | None
    fecha_publicacion: datetime | None

    # Sentimiento
    sentimiento: str
    score_sentimiento: float
    emocion_dominante: str
    score_emocion: float

    # Sesgo político (puede fallar → None)
    sesgo_politico: float | None
    posicion_politica: str | None
    score_objetividad: float | None
    razon_sesgo: str | None

    # NLP estructurado
    entidades: dict
    embedding: list[float]

    # Trazabilidad de errores por módulo
    error_modulos: list[str] = field(default_factory=list)
    proveedor_sesgo: str = "desconocido"  # "ollama" | "claude" | "error"

    def to_supabase_dict(self) -> dict:
        """Serializa el objeto a un dict listo para upsert en Supabase."""
        return {
            "mongo_id": self.mongo_id,
            "url": self.url,
            "fuente": self.fuente,
            "pais": self.pais,
            "titulo": self.titulo,
            "autor": self.autor,
            "fecha_publicacion": (
                self.fecha_publicacion.isoformat() if self.fecha_publicacion else None
            ),
            "sentimiento": self.sentimiento,
            "score_sentimiento": self.score_sentimiento,
            "emocion_dominante": self.emocion_dominante,
            "score_emocion": self.score_emocion,
            "sesgo_politico": self.sesgo_politico,
            "posicion_politica": self.posicion_politica,
            "score_objetividad": self.score_objetividad,
            "razon_sesgo": self.razon_sesgo,
            "entidades": self.entidades,
            "embedding": self.embedding,
            "error_modulos": self.error_modulos,
            "proveedor_sesgo": self.proveedor_sesgo,
        }
