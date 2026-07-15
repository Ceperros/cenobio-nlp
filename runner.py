from __future__ import annotations

import sys
import time
from datetime import datetime

from loguru import logger
from tqdm import tqdm

from config import settings
from db.mongo_reader import get_pendientes, get_stats, marcar_procesado
from db.supabase_writer import guardar, setup_tabla
from pipeline import analizar_articulo


def _configurar_logger() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | {message}",
    )
    logger.add(
        "logs/nlp_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",
        retention="7 days",
    )


def procesar_pendientes(
    batch_size: int | None = None,
    paises: list[str] | None = None,
) -> dict:
    """
    Procesa un batch de artículos pendientes.
    Retorna resumen: {procesados, errores, tiempo_total}.
    """
    limite = batch_size or settings.batch_size
    paises_filtro = paises or (settings.paises_activos or None)

    articulos = get_pendientes(batch_size=limite, paises=paises_filtro)
    if not articulos:
        return {"procesados": 0, "errores": 0, "tiempo_total": 0.0}

    procesados = 0
    errores = 0
    inicio = time.time()

    for articulo in tqdm(articulos, desc="Analizando artículos", unit="art"):
        mongo_id = str(articulo["_id"])
        try:
            analizado = analizar_articulo(articulo)
            guardado = guardar(analizado)

            if guardado:
                marcar_procesado(mongo_id)
                procesados += 1
                if analizado.error_modulos:
                    logger.warning(
                        f"{mongo_id} procesado con errores en: {analizado.error_modulos}"
                    )
            else:
                errores += 1
                logger.error(f"{mongo_id}: fallo al guardar en Supabase, no se marca procesado")

        except Exception as exc:
            errores += 1
            logger.error(f"{mongo_id}: error inesperado en pipeline — {exc}")

    tiempo_total = round(time.time() - inicio, 2)
    resumen = {"procesados": procesados, "errores": errores, "tiempo_total": tiempo_total}
    logger.info(f"Batch completado: {resumen}")
    return resumen


def run_loop() -> None:
    """Loop infinito: procesa batches con pausa de 60s; 5 min si no hay pendientes."""
    _configurar_logger()
    logger.info("Cenobio NLP Agent iniciado")

    setup_tabla()
    stats = get_stats()
    logger.info(f"Estado inicial MongoDB: {stats}")

    PAUSA_NORMAL = 60
    PAUSA_SIN_PENDIENTES = 300

    while True:
        try:
            resumen = procesar_pendientes()

            if resumen["procesados"] == 0 and resumen["errores"] == 0:
                logger.info(f"Sin artículos pendientes. Próxima revisión en {PAUSA_SIN_PENDIENTES}s")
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
