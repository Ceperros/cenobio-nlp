from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class PostAnalizado:
    post_id: str
    source: str
    content: str
    country: str | None
    author_username: str | None

    # Sentimiento
    sentimiento: str | None
    score_sentimiento: float | None
    tone_agresivo: bool | None
    tone_sarcasm: bool | None
    emociones_detectadas: list[str]

    # Sesgo político
    sesgo_politico: str | None
    score_sesgo: float | None
    tipo_narrativa: str | None

    # NER
    entidades: list[dict]
    relaciones: list[dict]

    # Embedding semántico real (vía modelo de embeddings de Ollama, no el modelo de chat)
    embedding: list[float] | None

    confianza: float
    requiere_revision: bool
    error_modulos: list[str] = field(default_factory=list)
    procesado_en: datetime | None = None

    def to_mongo_nlp_results(self) -> dict:
        """Estructura para el campo nlp_results en MongoDB (social_posts)."""
        return {
            "sentiment": {
                "sentimiento": self.sentimiento,
                "score_sentimiento": self.score_sentimiento,
                "tone_agresivo": self.tone_agresivo,
                "tone_sarcasm": self.tone_sarcasm,
                "emociones_detectadas": self.emociones_detectadas,
            },
            "bias": {
                "sesgo_politico": self.sesgo_politico,
                "score_sesgo": self.score_sesgo,
                "tipo_narrativa": self.tipo_narrativa,
            },
            "ner": {
                "entidades": self.entidades,
                "relaciones": self.relaciones,
            },
            "embedding_generado": self.embedding is not None,
            "confianza": self.confianza,
            "requiere_revision": self.requiere_revision,
            "error_modulos": self.error_modulos,
            "processed_at": (self.procesado_en or datetime.utcnow()).isoformat(),
        }

    def to_supabase_dict(self) -> dict:
        """Fila para la tabla trending_embeddings (pgvector) en Supabase."""
        return {
            "post_id": self.post_id,
            "source": self.source,
            "content": self.content,
            "embedding": self.embedding,
            "metadata": {
                "country": self.country,
                "author_username": self.author_username,
                "sentimiento": self.sentimiento,
                "sesgo_politico": self.sesgo_politico,
                "confianza": self.confianza,
                "requiere_revision": self.requiere_revision,
            },
        }
