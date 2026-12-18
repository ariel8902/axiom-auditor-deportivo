from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import sys

# 1) Intenta importar cerebro_aleia desde la misma carpeta src (ideal para Streamlit Cloud)
# 2) Si no existe ahí, usa la ruta absoluta local de Aleia en Windows
RUTA_LOCAL_SRC = os.path.dirname(os.path.abspath(__file__))
if RUTA_LOCAL_SRC not in sys.path:
    sys.path.insert(0, RUTA_LOCAL_SRC)

RUTA_ALEIA = r"D:\Proyectos\Aleia"
ERROR_IMPORT_ALEIA = ""

try:
    from cerebro_aleia import ejecutar_consejo_aleia
    ALEIA_DISPONIBLE = True
    ORIGEN_ALEIA = "local src (nube/repo)"
except Exception as _err_src:
    try:
        if os.path.isdir(RUTA_ALEIA) and RUTA_ALEIA not in sys.path:
            sys.path.insert(0, RUTA_ALEIA)
        from cerebro_aleia import ejecutar_consejo_aleia
        ALEIA_DISPONIBLE = True
        ORIGEN_ALEIA = RUTA_ALEIA
    except Exception as _err_local:
        ALEIA_DISPONIBLE = False
        ORIGEN_ALEIA = ""
        ERROR_IMPORT_ALEIA = f"src: {_err_src} | {RUTA_ALEIA}: {_err_local}"

ARCHIVO_CACHE_PUENTE = os.path.join(
    RUTA_LOCAL_SRC,
    "puente_aleia_axiom.json",
)
ZONA_COLOMBIA = timezone(timedelta(hours=-5))
TTL_CACHE_MINUTOS = 120  # 2 horas de vigencia por partido


def _clave_partido(deporte: str, local: str, visitante: str, fecha_str: str) -> str:
    raw = f"{deporte.strip().lower()}|{local.strip().lower()}|{visitante.strip().lower()}|{fecha_str.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _leer_cache() -> dict:
    if not os.path.exists(ARCHIVO_CACHE_PUENTE):
        return {}
    try:
        with open(ARCHIVO_CACHE_PUENTE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _guardar_cache(data: dict) -> None:
    try:
        with open(ARCHIVO_CACHE_PUENTE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def consultar_parte_oficial_aleia(
    deporte: str,
    competicion: str,
    equipo_local: str,
    equipo_visitante: str,
    fecha_partido: str = "",
    forzar_actualizacion: bool = False,
) -> dict:
    """
    Paso 1 del flujo AXIOM v2.1:
    Consulta en Aleia (vía rápida directa sin Streamlit 8502) la existencia real
    del partido, la instancia/sede oficial y las bajas/lesiones o sanciones por equipo.
    Si es fútbol y ESPN no publica parte oficial, activa respaldo web filtrado con Aleia.
    """
    ahora = datetime.now(ZONA_COLOMBIA)
    fecha_ref = fecha_partido.strip() or ahora.strftime("%Y-%m-%d")
    clave = _clave_partido(deporte, equipo_local, equipo_visitante, fecha_ref)

    cache = _leer_cache()
    if not forzar_actualizacion and clave in cache:
        registro = cache[clave]
        try:
            ts_guardado = datetime.fromisoformat(registro.get("timestamp", ""))
            if (ahora - ts_guardado) <= timedelta(minutes=TTL_CACHE_MINUTOS):
                registro["desde_cache"] = True
                return registro
        except Exception:
            pass

    if not ALEIA_DISPONIBLE:
        return {
            "ok": False,
            "alerta_critica": True,
            "mensaje_estado": f"No se pudo importar cerebro_aleia.py ({ERROR_IMPORT_ALEIA})",
            "reporte_tactico": "",
            "ruta_usada": "Error de importación",
            "timestamp": ahora.isoformat(),
            "desde_cache": False,
        }

    es_nba = "nba" in deporte.lower() or "baloncesto" in deporte.lower()
    if es_nba:
        prompt_sensor = (
            f"Verifica el partido oficial de {competicion or 'NBA'} entre {equipo_local} (Local) y "
            f"{equipo_visitante} (Visitante) para la fecha {fecha_ref}. "
            "1) Confirma primero si el partido existe hoy y cuál es la sede oficial exacta (si no se enfrentan entre sí hoy o la localía está invertida, adviértelo en la primera línea). "
            "2) Entrega el reporte oficial de lesiones/bajas (Out, Doubtful, Questionable, Day-To-Day) separado estrictamente por equipo, sin mezclar plantillas."
        )
    else:
        prompt_sensor = (
            f"Verifica el partido oficial de {competicion or 'Fútbol'} entre {equipo_local} (Local) y "
            f"{equipo_visitante} (Visitante) para la fecha {fecha_ref}. "
            "1) Confirma primero si el encuentro está programado en esa fecha, la competición exacta, la instancia (si es final ida/vuelta, eliminación directa o fase regular) y la sede/estadio oficial. "
            "2) Lista únicamente las bajas confirmadas por lesión, sanción o novedades oficiales de convocados/plantilla separadas por equipo (si no hay parte oficial publicado aún, decláralo sin inventar nombres)."
        )

    resultado_aleia = ejecutar_consejo_aleia(
        consulta=prompt_sensor,
        forzar_web=True,
        modo_rapido_axiom=True,
    )

    veredicto = (resultado_aleia.get("veredicto") or "").strip()
    veredicto_low = veredicto.lower()

    frases_espn_vacio = [
        "sin parte oficial publicado",
        "no hay parte oficial disponible",
        "aún no publica una lista nominal",
        "no publica una lista nominal",
        "sin novedades oficiales de convocados",
        "no ha publicado la lista nominal",
    ]
    es_vacio_espn = any(f in veredicto_low for f in frases_espn_vacio)

    # Si es FÚTBOL y ESPN no publicó parte oficial, activamos respaldo web filtrado (sin basura)
    if (not es_nba) and es_vacio_espn:
        try:
            from duckduckgo_search import DDGS

            dominios = (
                "site:flashscore.com OR site:sofascore.com OR site:whoscored.com "
                "OR site:sports.yahoo.com OR site:espn.com OR site:transfermarkt.com"
            )
            query = (
                f'"{equipo_local}" "{equipo_visitante}" '
                f'(injuries OR lineups OR bajas OR lesiones) {fecha_ref} ({dominios})'
            )
            with DDGS() as ddgs:
                resultados_web = list(ddgs.text(query, max_results=6))

            if resultados_web:
                fragmentos = "\n\n".join(
                    f"- Fuente: {r.get('href', '')}\n  {r.get('title', '')}: {r.get('body', '')}"
                    for r in resultados_web
                )
                prompt_filtro = (
                    f"Actúa como filtro estricto de datos deportivos.\n"
                    f"Partido: {equipo_local} (Local) vs {equipo_visitante} (Visitante) | Fecha: {fecha_ref}\n\n"
                    "A partir ÚNICAMENTE de los siguientes fragmentos de portales confiables, extrae:\n"
                    f"1. Bajas confirmadas por lesión o sanción de {equipo_local}.\n"
                    f"2. Bajas confirmadas por lesión o sanción de {equipo_visitante}.\n"
                    "3. Dudas o alineación confirmada si aparece.\n\n"
                    "REGLAS: Ignora blogs, apuestas, cuotas o noticias viejas. No inventes nombres.\n"
                    "Si no hay bajas confirmadas en los fragmentos, indícalo claramente.\n\n"
                    f"Fragmentos:\n{fragmentos}"
                )
                res_filtrado = ejecutar_consejo_aleia(
                    consulta=prompt_filtro,
                    forzar_web=False,
                    modo_rapido_axiom=True,
                )
                veredicto_web = (res_filtrado.get("veredicto") or "").strip()
                if veredicto_web:
                    veredicto = (
                        f"{veredicto}\n\n"
                        f"--- RESPALDO WEB FILTRADO POR ALEIA (ESPN vacío) ---\n"
                        f"{veredicto_web}"
                    )
                    veredicto_low = veredicto.lower()
        except Exception as _err_ddg:
            veredicto += f"\n\n[Aviso: no se pudo ejecutar respaldo web: {_err_ddg}]"

    # Detección automática de alertas críticas para frenar cuotas antes de digitarlas
    marcadores_alerta = [
        "no se enfrentan entre sí",
        "no disputan un partido",
        "localía está invertida",
        "no existe ningún partido",
        "no está programado",
    ]
    # Solo mantenemos la alerta roja por falta de parte si NO se encontró nada ni en el respaldo web
    if "respaldo web filtrado por aleia" not in veredicto_low:
        marcadores_alerta.extend(frases_espn_vacio)

    alerta_critica = any(m in veredicto_low for m in marcadores_alerta)

    registro_salida = {
        "ok": True,
        "alerta_critica": alerta_critica,
        "partido": f"{equipo_local} vs {equipo_visitante}",
        "deporte": deporte,
        "competicion": competicion,
        "fecha_partido": fecha_ref,
        "reporte_tactico": veredicto,
        "ruta_usada": resultado_aleia.get("ruta_usada", ORIGEN_ALEIA),
        "datos_crudos_espn": (resultado_aleia.get("datos_vivos") or "")[:3000],
        "timestamp": ahora.isoformat(),
        "desde_cache": False,
    }

    cache[clave] = registro_salida
    _guardar_cache(cache)
    return registro_salida