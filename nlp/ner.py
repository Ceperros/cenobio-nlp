from __future__ import annotations

import re
from collections import Counter

import spacy
from loguru import logger

_nlp = None

_REGEX_CARGOS = re.compile(
    r"\b(presidente|ministro|senador|diputado|gobernador|alcalde)\b",
    re.IGNORECASE,
)


def _get_nlp():
    global _nlp
    if _nlp is None:
        logger.info("Cargando modelo spaCy es_core_news_lg...")
        _nlp = spacy.load("es_core_news_lg")
        logger.info("Modelo spaCy cargado")
    return _nlp


def extraer_entidades(texto: str) -> dict:
    """
    Extrae personas, organizaciones, lugares y cargos del texto.

    Retorna:
        {
            "personas":       [{"nombre": str, "frecuencia": int}, ...],
            "organizaciones": [{"nombre": str, "frecuencia": int}, ...],
            "lugares":        [{"nombre": str, "frecuencia": int}, ...],
            "cargos":         [str, ...]
        }
    """
    nlp = _get_nlp()
    doc = nlp(texto[:100_000])  # spaCy tiene límite interno; recortar textos extremos

    personas: Counter = Counter()
    organizaciones: Counter = Counter()
    lugares: Counter = Counter()

    _LABEL_MAP = {
        "PER": personas,
        "ORG": organizaciones,
        "LOC": lugares,
        "GPE": lugares,
    }

    for ent in doc.ents:
        counter = _LABEL_MAP.get(ent.label_)
        if counter is not None:
            counter[ent.text.strip()] += 1

    cargos_encontrados = _REGEX_CARGOS.findall(texto)
    cargos_unicos = list({c.lower() for c in cargos_encontrados})

    def _serializar(counter: Counter) -> list[dict]:
        return [
            {"nombre": nombre, "frecuencia": freq}
            for nombre, freq in counter.most_common()
        ]

    return {
        "personas": _serializar(personas),
        "organizaciones": _serializar(organizaciones),
        "lugares": _serializar(lugares),
        "cargos": cargos_unicos,
    }
