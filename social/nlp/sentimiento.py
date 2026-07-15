from __future__ import annotations

from social.nlp._common import chat_json

_SYSTEM_PROMPT = (
    "Analiza el siguiente texto político en español. Extrae el sentimiento general del autor. "
    "Responde SOLO en JSON válido, sin markdown backticks. "
    "Sé objetivo: no asumas que sesgo político equivale a sentimiento negativo. "
    "El tono agresivo no es lo mismo que negativo (puede ser crítica constructiva). "
    "Detecta sarcasmo y marca 'tone_sarcasm': true si corresponde."
)

_USER_TEMPLATE = """\
TEXTO:
{texto}

Responde con este JSON exacto:
{{
  "sentimiento": "positivo|negativo|neutral",
  "score_sentimiento": <float entre -1.0 y 1.0>,
  "confianza": <float entre 0.0 y 1.0>,
  "justificacion": "<razón breve>",
  "tone_agresivo": <true|false>,
  "tone_sarcasm": <true|false>,
  "emociones_detectadas": ["<emocion>", "..."]
}}"""


def analizar(texto: str) -> dict | None:
    prompt = _USER_TEMPLATE.format(texto=texto[:3000])
    return chat_json(_SYSTEM_PROMPT, prompt)
