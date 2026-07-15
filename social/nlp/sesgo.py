from __future__ import annotations

from social.nlp._common import chat_json

_SYSTEM_PROMPT = (
    "Analiza el sesgo político implícito en el siguiente contenido en español, en el espectro "
    "político latinoamericano: izquierda (-1.0, socialismo/comunismo/progresismo radical), "
    "centro-izquierda (-0.5, social democracia/progresismo moderado), centro (0.0, centrismo/"
    "neutralidad), centro-derecha (0.5, conservadurismo moderado/liberalismo), derecha (1.0, "
    "conservadurismo radical/ultraliberalismo). El sesgo no es lo mismo que el sentimiento: una "
    "crítica de izquierda hacia la izquierda sigue siendo sesgo izquierda. Ignora la "
    "auto-identificación del autor, mira los argumentos. Detecta si hay ataque o defensa de "
    "grupos (trabajadores, empresarios, etc). Responde SOLO en JSON válido, sin markdown "
    "backticks."
)

_USER_TEMPLATE = """\
TEXTO:
{texto}

Responde con este JSON exacto:
{{
  "sesgo_politico": "izquierda|centro_izquierda|centro|centro_derecha|derecha",
  "score_sesgo": <float entre -1.0 y 1.0>,
  "confianza": <float entre 0.0 y 1.0>,
  "justificacion": "<razón breve>",
  "argumentos_clave": ["<argumento>", "..."],
  "grupos_mencionados": {{"beneficiarios": ["..."], "afectados": ["..."]}},
  "tipo_narrativa": "<crítica_gobierno|promoción_candidato|ataque_oposición|reforma_política|reporte_factual|otro>"
}}"""


def analizar(texto: str) -> dict | None:
    prompt = _USER_TEMPLATE.format(texto=texto[:3000])
    return chat_json(_SYSTEM_PROMPT, prompt)
