from __future__ import annotations

from social.nlp._common import chat_json

_SYSTEM_PROMPT = (
    "Extrae TODAS las entidades políticas del siguiente texto en español. Categorías: "
    "POLÍTICO (persona con cargo político o candidato), PARTIDO (organización política), "
    "INSTITUCIÓN (organismo de gobierno), GEOPOLÍTICO (país o región), "
    "TEMA (tema político clave), EVENTO (elección, votación, protesta). "
    "Incluye solo entidades relevantes políticamente. Si el texto menciona un cargo sin nombre "
    "propio (ej. 'el presidente'), identifica a la persona si el contexto lo permite. "
    "Responde SOLO en JSON válido, sin markdown backticks."
)

_USER_TEMPLATE = """\
TEXTO:
{texto}

Responde con este JSON exacto:
{{
  "entidades": [
    {{"texto": "<nombre>", "tipo": "POLÍTICO|PARTIDO|INSTITUCIÓN|GEOPOLÍTICO|TEMA|EVENTO", "contexto": "<breve>"}}
  ],
  "relaciones": [
    {{"entidad_1": "<nombre>", "relacion": "<verbo>", "entidad_2": "<nombre>"}}
  ],
  "entidades_totales": <int>,
  "entidades_politicos": <int>
}}"""


def analizar(texto: str) -> dict | None:
    prompt = _USER_TEMPLATE.format(texto=texto[:3000])
    return chat_json(_SYSTEM_PROMPT, prompt)
