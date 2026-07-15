from __future__ import annotations

import json
import time

from loguru import logger
from openai import OpenAI

from social.config import settings

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        # max_retries=0: el reintento lo maneja chat_json() — el SDK de OpenAI reintenta
        # internamente por su cuenta (default 2) y eso triplica el tiempo de cada intento
        # cuando el host está completamente inalcanzable.
        _client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama", max_retries=0)
    return _client


def chat_json(system_prompt: str, user_prompt: str, *, intentos: int = 3) -> dict | None:
    """
    Llama al modelo de chat de Ollama y parsea la respuesta como JSON.
    Reintenta con backoff si la respuesta no es JSON válido o Ollama no responde.
    Retorna None si todos los intentos fallan.
    """
    client = get_client()
    for intento in range(1, intentos + 1):
        try:
            respuesta = client.chat.completions.create(
                model=settings.ollama_chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=30,
            )
            contenido = respuesta.choices[0].message.content.strip()
            return json.loads(contenido)
        except json.JSONDecodeError as exc:
            logger.warning(f"Ollama intento {intento}/{intentos}: JSON inválido — {exc}")
        except Exception as exc:
            logger.warning(f"Ollama intento {intento}/{intentos}: error — {exc}")

        if intento < intentos:
            time.sleep(2 * intento)

    return None
