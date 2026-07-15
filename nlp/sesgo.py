from __future__ import annotations

import json
import time

import anthropic
from loguru import logger
from openai import OpenAI

from config import settings

_anthropic_client: anthropic.Anthropic | None = None
_ollama_client: OpenAI | None = None

_SYSTEM_PROMPT = (
    "Eres un analista político especializado en medios latinoamericanos. "
    "Analiza el artículo y responde ÚNICAMENTE con JSON válido, sin texto adicional."
)

_USER_TEMPLATE = """\
Título: {titulo}
Fuente: {fuente}
País: {pais}
Texto: {texto}

Responde con este JSON exacto:
{{
  "sesgo_politico": <float entre -1.0 (izquierda) y 1.0 (derecha)>,
  "posicion": "<izquierda|centro-izquierda|centro|centro-derecha|derecha>",
  "confianza": <float entre 0.0 y 1.0>,
  "score_objetividad": <float entre 0.0 y 1.0>,
  "razon": "<explicación breve>"
}}"""

_RESULTADO_VACIO = {
    "sesgo_politico": None,
    "posicion": None,
    "confianza": None,
    "score_objetividad": None,
    "razon": None,
    "error": True,
    "proveedor": "error",
}


def _get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return _anthropic_client


def _get_ollama_client() -> OpenAI:
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
    return _ollama_client


def _build_prompt(titulo: str, fuente: str, pais: str, texto: str) -> str:
    return _USER_TEMPLATE.format(
        titulo=titulo,
        fuente=fuente,
        pais=pais,
        texto=texto[:3000],
    )


def _intentar_ollama(prompt: str) -> dict | None:
    """Intenta análisis de sesgo con Ollama. Retorna None si falla o no está disponible."""
    try:
        client = _get_ollama_client()
        respuesta = client.chat.completions.create(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            timeout=30,
        )
        contenido = respuesta.choices[0].message.content.strip()
        resultado = json.loads(contenido)
        resultado["error"] = False
        resultado["proveedor"] = "ollama"
        return resultado
    except json.JSONDecodeError as exc:
        logger.warning(f"Ollama: JSON inválido — {exc}")
    except Exception as exc:
        logger.warning(f"Ollama no disponible o falló: {exc}")
    return None


def _intentar_claude(prompt: str, titulo: str) -> dict:
    """
    Fallback con Claude API. Reintenta hasta 3 veces con backoff exponencial (2, 4, 8 s).
    Si falla o no hay API key configurada: retorna dict con valores en None y error=True.
    """
    if not settings.anthropic_api_key:
        logger.warning("Sin ANTHROPIC_API_KEY configurada, no hay fallback disponible")
        return _RESULTADO_VACIO

    client = _get_anthropic_client()

    delays = [2, 4, 8]
    for intento, delay in enumerate(delays, start=1):
        try:
            mensaje = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=512,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            contenido = mensaje.content[0].text.strip()
            resultado = json.loads(contenido)
            resultado["error"] = False
            resultado["proveedor"] = "claude"
            logger.info(f"Sesgo resuelto con Claude (fallback) para '{titulo[:60]}'")
            return resultado

        except json.JSONDecodeError as exc:
            logger.warning(f"Claude intento {intento}: JSON inválido — {exc}")
        except anthropic.RateLimitError:
            logger.warning(f"Claude intento {intento}: Rate limit, esperando {delay}s...")
        except anthropic.APIError as exc:
            logger.warning(f"Claude intento {intento}: Error API — {exc}")
        except Exception as exc:
            logger.warning(f"Claude intento {intento}: Error inesperado — {exc}")

        if intento < len(delays):
            time.sleep(delay)

    logger.error(f"sesgo.py: Claude falló tras {len(delays)} intentos para '{titulo[:60]}'")
    return _RESULTADO_VACIO


def analizar_sesgo(titulo: str, fuente: str, pais: str, texto: str) -> dict:
    """
    Analiza sesgo político del artículo.

    Orden:
    1. Ollama (local, primario)
    2. Claude API (fallback, solo si ANTHROPIC_API_KEY está configurada)
    3. Si ambos fallan: dict con valores None y error=True

    El dict resultante incluye "proveedor": "ollama" | "claude" | "error".
    """
    prompt = _build_prompt(titulo, fuente, pais, texto)

    resultado = _intentar_ollama(prompt)
    if resultado is not None:
        return resultado

    return _intentar_claude(prompt, titulo)
