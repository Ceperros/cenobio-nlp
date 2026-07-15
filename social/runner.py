from __future__ import annotations

import sys
import time

from loguru import logger
from tqdm import tqdm

from social.config import settings
from social.db.mongo_reader import (
    get_pendientes,
    get_stats,
    marcar_error,
    marcar_procesado,
    marcar_procesando,
)
from social.db.supabase_writer import guardar, setup_tabla
from social.pipeline import analizar_post


def _configurar_logger() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format="<cyan>{time:YYYY-MM-DD HH:mm:ss}</cyan> | <level>{level}</level> | {message}",
    )
    logger.add(
        "logs/social_nlp_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",
        retention="7 days",
    )


def procesar_pendientes(batch_size: int | None = None) -> dict:
    """Procesa un batch de posts pendientes. Retorna resumen: {procesados, errores, tiempo_total}."""
    limite = batch_size or settings.batch_size
    posts = get_pendientes(batch_size=limite)
    if not posts:
        return {"procesados": 0, "errores": 0, "tiempo_total": 0.0}

    procesados = 0
    errores = 0
    inicio = time.time()

    for post in tqdm(posts, desc="Analizando posts", unit="post"):
        mongo_id = str(post["_id"])
        try:
            marcar_procesando(mongo_id)
            analizado = analizar_post(post)
            guardado = guardar(analizado)

            if guardado:
                marcar_procesado(mongo_id, analizado.to_mongo_nlp_results())
                procesados += 1
                if analizado.error_modulos:
                    logger.warning(f"{mongo_id} procesado con errores en: {analizado.error_modulos}")
                if analizado.requiere_revision:
                    logger.info(f"{mongo_id} marcado para revisión humana (confianza={analizado.confianza})")
            else:
                errores += 1
                marcar_error(mongo_id, "fallo al guardar en Supabase")

        except Exception as exc:
            errores += 1
            marcar_error(mongo_id, str(exc))
            logger.error(f"{mongo_id}: error inesperado en pipeline — {exc}")

    tiempo_total = round(time.time() - inicio, 2)
    resumen = {"procesados": procesados, "errores": errores, "tiempo_total": tiempo_total}
    logger.info(f"Batch completado: {resumen}")
    return resumen


def run_loop() -> None:
    """Loop infinito: procesa batches con pausa de 60s; pausa configurable si no hay pendientes."""
    _configurar_logger()
    logger.info("Cenobio Social NLP Agent iniciado")

    setup_tabla()
    logger.info(f"Estado inicial MongoDB: {get_stats()}")

    PAUSA_NORMAL = 60
    PAUSA_SIN_PENDIENTES = settings.poll_interval_sin_pendientes

    while True:
        try:
            resumen = procesar_pendientes()

            if resumen["procesados"] == 0 and resumen["errores"] == 0:
                logger.info(f"Sin posts pendientes. Próxima revisión en {PAUSA_SIN_PENDIENTES}s")
                time.sleep(PAUSA_SIN_PENDIENTES)
            else:
                time.sleep(PAUSA_NORMAL)

        except KeyboardInterrupt:
            logger.info("Agente detenido manualmente")
            break
        except Exception as exc:
            logger.error(f"Error en loop principal: {exc}. Reintentando en {PAUSA_NORMAL}s")
            time.sleep(PAUSA_NORMAL)


if __name__ == "__main__":
    run_loop()
