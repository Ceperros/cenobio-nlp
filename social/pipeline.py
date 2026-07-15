from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from loguru import logger

from social.config import settings
from social.models import PostAnalizado
from social.nlp import embeddings, ner, sentimiento, sesgo


def _calcular_confianza(sent: dict | None, bias: dict | None, ner_data: dict | None) -> float:
    """Combina confianza de sentimiento, sesgo y densidad de entidades NER."""
    peso_sent, peso_bias, peso_ner = 0.3, 0.4, 0.3
    conf_sent = sent.get("confianza", 0.0) if sent else 0.0
    conf_bias = bias.get("confianza", 0.0) if bias else 0.0
    n_entidades = len(ner_data.get("entidades", [])) if ner_data else 0
    conf_ner = min(n_entidades / 10, 1.0)
    return round(min(conf_sent * peso_sent + conf_bias * peso_bias + conf_ner * peso_ner, 1.0), 3)


def analizar_post(post: dict) -> PostAnalizado:
    """
    Ejecuta sentimiento, sesgo y NER (vía Ollama) en paralelo, luego genera el embedding.
    Un módulo que falla no detiene el proceso; se registra en error_modulos.
    """
    post_id = post.get("post_id") or str(post["_id"])
    source = post.get("source", "") or ""
    texto = post.get("content", "") or ""
    country = post.get("country")
    author_username = (post.get("author") or {}).get("username")

    error_modulos: list[str] = []

    resultado_sent: dict | None = None
    resultado_bias: dict | None = None
    resultado_ner: dict | None = None

    tareas = {
        "sentimiento": lambda: sentimiento.analizar(texto),
        "sesgo": lambda: sesgo.analizar(texto),
        "ner": lambda: ner.analizar(texto),
    }

    with ThreadPoolExecutor(max_workers=3) as executor:
        futuros = {executor.submit(fn): nombre for nombre, fn in tareas.items()}
        for futuro in as_completed(futuros):
            nombre = futuros[futuro]
            try:
                resultado = futuro.result()
                if resultado is None:
                    error_modulos.append(nombre)
                elif nombre == "sentimiento":
                    resultado_sent = resultado
                elif nombre == "sesgo":
                    resultado_bias = resultado
                elif nombre == "ner":
                    resultado_ner = resultado
            except Exception as exc:
                logger.error(f"Módulo {nombre} falló para {post_id}: {exc}")
                error_modulos.append(nombre)

    try:
        vector = embeddings.generar_embedding(texto)
        if vector is None:
            error_modulos.append("embeddings")
    except Exception as exc:
        logger.error(f"Módulo embeddings falló para {post_id}: {exc}")
        vector = None
        error_modulos.append("embeddings")

    confianza = _calcular_confianza(resultado_sent, resultado_bias, resultado_ner)

    return PostAnalizado(
        post_id=post_id,
        source=source,
        content=texto,
        country=country,
        author_username=author_username,
        sentimiento=(resultado_sent or {}).get("sentimiento"),
        score_sentimiento=(resultado_sent or {}).get("score_sentimiento"),
        tone_agresivo=(resultado_sent or {}).get("tone_agresivo"),
        tone_sarcasm=(resultado_sent or {}).get("tone_sarcasm"),
        emociones_detectadas=(resultado_sent or {}).get("emociones_detectadas", []),
        sesgo_politico=(resultado_bias or {}).get("sesgo_politico"),
        score_sesgo=(resultado_bias or {}).get("score_sesgo"),
        tipo_narrativa=(resultado_bias or {}).get("tipo_narrativa"),
        entidades=(resultado_ner or {}).get("entidades", []),
        relaciones=(resultado_ner or {}).get("relaciones", []),
        embedding=vector,
        confianza=confianza,
        requiere_revision=confianza < settings.confidence_threshold,
        error_modulos=error_modulos,
        procesado_en=datetime.utcnow(),
    )
