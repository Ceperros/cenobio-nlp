from __future__ import annotations

import spacy
from loguru import logger
from pysentimiento import create_analyzer

_analyzer_sentimiento = None
_analyzer_emocion = None
_nlp_sentences = None


def _get_analyzers():
    global _analyzer_sentimiento, _analyzer_emocion, _nlp_sentences
    if _analyzer_sentimiento is None:
        logger.info("Cargando analyzers de pysentimiento...")
        _analyzer_sentimiento = create_analyzer(task="sentiment", lang="es")
        _analyzer_emocion = create_analyzer(task="emotion", lang="es")
        _nlp_sentences = spacy.blank("es")
        _nlp_sentences.add_pipe("sentencizer")
        logger.info("Analyzers de pysentimiento cargados")
    return _analyzer_sentimiento, _analyzer_emocion, _nlp_sentences


def _truncar_por_oraciones(texto: str, max_tokens: int = 512) -> str:
    """Trunca el texto respetando oraciones completas hasta max_tokens palabras."""
    _, _, nlp = _get_analyzers()
    doc = nlp(texto)
    oraciones = [sent.text for sent in doc.sents]

    acumulado: list[str] = []
    tokens = 0
    for oracion in oraciones:
        n = len(oracion.split())
        if tokens + n > max_tokens:
            break
        acumulado.append(oracion)
        tokens += n

    return " ".join(acumulado) if acumulado else texto[:2000]


def analizar(texto: str) -> dict:
    """
    Analiza sentimiento y emoción del texto.

    Retorna:
        {
            "sentimiento": str,
            "score_sentimiento": float,
            "emocion_dominante": str,
            "score_emocion": float
        }
    """
    analizador_sent, analizador_emoc, _ = _get_analyzers()

    texto_procesado = _truncar_por_oraciones(texto) if len(texto.split()) > 512 else texto

    resultado_sent = analizador_sent.predict(texto_procesado)
    resultado_emoc = analizador_emoc.predict(texto_procesado)

    sentimiento = resultado_sent.output.lower()
    score_sentimiento = float(resultado_sent.probas.get(resultado_sent.output, 0.0))

    emocion_dominante = resultado_emoc.output.lower()
    score_emocion = float(resultado_emoc.probas.get(resultado_emoc.output, 0.0))

    return {
        "sentimiento": sentimiento,
        "score_sentimiento": score_sentimiento,
        "emocion_dominante": emocion_dominante,
        "score_emocion": score_emocion,
    }
