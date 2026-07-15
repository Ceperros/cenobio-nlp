from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from loguru import logger

from models import ArticuloAnalizado
from nlp import ner, sentimiento, sesgo, embeddings


def _texto_principal(articulo: dict) -> str:
    """Combina título + cuerpo del artículo para análisis."""
    titulo = articulo.get("titulo", "") or ""
    cuerpo = articulo.get("cuerpo", "") or ""
    return f"{titulo}\n\n{cuerpo}".strip()


def _parse_fecha(articulo: dict) -> datetime | None:
    valor = articulo.get("fecha_publicacion")
    if isinstance(valor, datetime):
        return valor
    if isinstance(valor, str):
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(valor, fmt)
            except ValueError:
                continue
    return None


def analizar_articulo(articulo: dict) -> ArticuloAnalizado:
    """
    Ejecuta todos los módulos NLP sobre un artículo crudo de MongoDB.

    - NER, sentimiento y embeddings corren en paralelo (ThreadPoolExecutor).
    - Sesgo corre aparte por su rate limiting propio.
    - Un módulo que falla no detiene el proceso; se registra en error_modulos.
    """
    mongo_id = str(articulo["_id"])
    texto = _texto_principal(articulo)
    titulo = articulo.get("titulo", "") or ""
    fuente = articulo.get("fuente", "") or ""
    pais = articulo.get("pais", "") or ""

    error_modulos: list[str] = []

    # Valores por defecto para cada módulo
    resultado_ner: dict = {"personas": [], "organizaciones": [], "lugares": [], "cargos": []}
    resultado_sent: dict = {"sentimiento": "neutral", "score_sentimiento": 0.0, "emocion_dominante": "neutral", "score_emocion": 0.0}
    resultado_emb: list[float] = []
    resultado_sesgo: dict = {"sesgo_politico": None, "posicion": None, "score_objetividad": None, "razon": None, "proveedor": "desconocido"}

    # --- Paralelo: NER + sentimiento + embeddings ---
    tareas = {
        "ner": lambda: ner.extraer_entidades(texto),
        "sentimiento": lambda: sentimiento.analizar(texto),
        "embeddings": lambda: embeddings.generar(texto),
    }

    with ThreadPoolExecutor(max_workers=3) as executor:
        futuros = {executor.submit(fn): nombre for nombre, fn in tareas.items()}
        for futuro in as_completed(futuros):
            nombre = futuros[futuro]
            try:
                resultado = futuro.result()
                if nombre == "ner":
                    resultado_ner = resultado
                elif nombre == "sentimiento":
                    resultado_sent = resultado
                elif nombre == "embeddings":
                    resultado_emb = resultado
            except Exception as exc:
                logger.error(f"Módulo {nombre} falló para {mongo_id}: {exc}")
                error_modulos.append(nombre)

    # --- Secuencial: sesgo (rate limiting propio) ---
    try:
        raw_sesgo = sesgo.analizar_sesgo(titulo, fuente, pais, texto)
        if not raw_sesgo.get("error"):
            resultado_sesgo = raw_sesgo
        else:
            error_modulos.append("sesgo")
    except Exception as exc:
        logger.error(f"Módulo sesgo falló para {mongo_id}: {exc}")
        error_modulos.append("sesgo")

    return ArticuloAnalizado(
        mongo_id=mongo_id,
        url=articulo.get("url", "") or "",
        fuente=fuente,
        pais=pais,
        titulo=titulo,
        autor=articulo.get("autor"),
        fecha_publicacion=_parse_fecha(articulo),
        sentimiento=resultado_sent["sentimiento"],
        score_sentimiento=resultado_sent["score_sentimiento"],
        emocion_dominante=resultado_sent["emocion_dominante"],
        score_emocion=resultado_sent["score_emocion"],
        sesgo_politico=resultado_sesgo.get("sesgo_politico"),
        posicion_politica=resultado_sesgo.get("posicion"),
        score_objetividad=resultado_sesgo.get("score_objetividad"),
        razon_sesgo=resultado_sesgo.get("razon"),
        entidades=resultado_ner,
        embedding=resultado_emb,
        error_modulos=error_modulos,
        proveedor_sesgo=resultado_sesgo.get("proveedor", "desconocido"),
    )
