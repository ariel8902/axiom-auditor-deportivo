from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import re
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


def _obtener_tavily_api_key() -> str:
    """Busca TAVILY_API_KEY en variables de entorno o en st.secrets (Streamlit Cloud)."""
    key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if key:
        return key
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "TAVILY_API_KEY" in st.secrets:
            return str(st.secrets["TAVILY_API_KEY"]).strip()
    except Exception:
        pass
    return ""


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


def _instruccion_bloque_hechos_json(
    deporte: str,
    competicion: str,
    equipo_local: str,
    equipo_visitante: str,
    fecha_ref: str,
) -> str:
    """Instrucción delimitada para anexar el bloque JSON estricto tras el reporte libre."""
    return (
        "\n\nDESPUÉS de tu reporte en texto libre, agrega un bloque delimitado EXACTAMENTE así:\n"
        "===HECHOS_JSON===\n"
        "{\n"
        '  "partido_verificado": false,\n'
        '  "partido_ya_arranco": false,\n'
        '  "meta_partido": {\n'
        f'    "fecha": "{fecha_ref}",\n'
        f'    "torneo": "{competicion or deporte}",\n'
        f'    "local": "{equipo_local}",\n'
        f'    "visita": "{equipo_visitante}"\n'
        "  },\n"
        '  "hechos": [\n'
        "    {\n"
        '      "id_hecho": "H-001",\n'
        '      "descripcion": "",\n'
        '      "equipo": "LOCAL",\n'
        '      "jugador": "",\n'
        '      "rol": "sin_dato",\n'
        '      "es_defensivo": false,\n'
        '      "estado": "confirmado",\n'
        '      "fuente_tipo": "oficial_club",\n'
        '      "hora_hecho_utc": null,\n'
        '      "mercado_afectado": "todos"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "===FIN_HECHOS_JSON===\n"
        "REGLAS ESTRICTAS DEL JSON: Usa ÚNICAMENTE esas claves y tipos (no inventes campos). "
        "Si un dato no está confirmado en las fuentes, usa null o lista vacía [] (nunca inventes para llenar el JSON). "
        "Valores permitidos: equipo en [\"LOCAL\", \"VISITA\"], rol en [\"titular_sensible\", \"titular\", \"suplente\", \"sin_dato\"], "
        "estado en [\"confirmado\", \"dudoso\"], fuente_tipo en [\"oficial_club\", \"liga_oficial\", \"periodista_identificado\"], "
        "mercado_afectado en [\"ambos_marcan\", \"handicap\", \"total\", \"resultado\", \"todos\"]."
    )


def _extraer_hechos_json_del_texto(texto: str) -> tuple[str, dict | None, str | None]:
    """
    Separa ===HECHOS_JSON===...===FIN_HECHOS_JSON=== del reporte libre.
    Retorna (texto_limpio, hechos_json_o_none, error_o_none).
    """
    raw = texto or ""
    patron = re.compile(
        r"===HECHOS_JSON===\s*(.*?)\s*===FIN_HECHOS_JSON===",
        flags=re.DOTALL | re.IGNORECASE,
    )
    match = patron.search(raw)
    if not match:
        return raw.strip(), None, "Bloque ===HECHOS_JSON=== ausente o sin delimitador de cierre."

    texto_limpio = patron.sub("", raw).strip()
    bloque_json = (match.group(1) or "").strip()
    if bloque_json.startswith("```"):
        bloque_json = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            bloque_json,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()

    try:
        parsed = json.loads(bloque_json)
    except Exception as exc:
        return texto_limpio, None, f"JSON inválido en ===HECHOS_JSON===: {exc}"

    if not isinstance(parsed, dict):
        return texto_limpio, None, "El contenido de ===HECHOS_JSON=== no es un objeto JSON."

    claves_permitidas = {"partido_verificado", "partido_ya_arranco", "meta_partido", "hechos"}
    if not claves_permitidas.issubset(set(parsed.keys())):
        faltantes = sorted(claves_permitidas - set(parsed.keys()))
        return texto_limpio, None, f"Faltan claves requeridas en hechos_json: {', '.join(faltantes)}."

    meta_raw = parsed.get("meta_partido")
    meta_limpia = meta_raw if isinstance(meta_raw, dict) else {}

    hechos_raw = parsed.get("hechos")
    hechos_limpios = []
    if isinstance(hechos_raw, list):
        claves_hecho = {
            "id_hecho",
            "descripcion",
            "equipo",
            "jugador",
            "rol",
            "es_defensivo",
            "estado",
            "fuente_tipo",
            "hora_hecho_utc",
            "mercado_afectado",
        }
        for item in hechos_raw:
            if isinstance(item, dict):
                hechos_limpios.append({k: item.get(k) for k in claves_hecho})

    normalizado = {
        "partido_verificado": bool(parsed.get("partido_verificado", False)),
        "partido_ya_arranco": bool(parsed.get("partido_ya_arranco", False)),
        "meta_partido": meta_limpia,
        "hechos": hechos_limpios,
    }
    return texto_limpio, normalizado, None


def extraer_bajas_estructuradas_aleia(
    texto_reporte: str,
    equipo_local: str,
    equipo_visitante: str,
) -> dict:
    """
    Extrae listas estructuradas de bajas (OUT, DOUBTFUL, QUESTIONABLE, DAY-TO-DAY)
    a partir del reporte táctico de Aleia y estima un ajuste de puntos sugerido.
    """
    loc_low = (equipo_local or "").strip().lower()
    vis_low = (equipo_visitante or "").strip().lower()
    tok_loc = [t for t in re.findall(r"[a-z0-9]+", loc_low) if len(t) > 3]
    tok_vis = [t for t in re.findall(r"[a-z0-9]+", vis_low) if len(t) > 3]

    bajas_local: list[str] = []
    bajas_visita: list[str] = []
    bajas_sin_asignar: list[str] = []

    patron_estado = re.compile(
        r"\b(out|doubtful|questionable|day[-\s]?to[-\s]?day)\b",
        flags=re.IGNORECASE,
    )

    equipo_actual = None  # "local" | "visita" | None
    for linea_raw in (texto_reporte or "").splitlines():
        linea = linea_raw.strip()
        if not linea:
            continue
        low = linea.lower()

        match_loc = any(re.search(rf"\b{re.escape(t)}\b", low) for t in tok_loc)
        match_vis = any(re.search(rf"\b{re.escape(t)}\b", low) for t in tok_vis)
        if match_loc and not match_vis:
            equipo_actual = "local"
        elif match_vis and not match_loc:
            equipo_actual = "visita"

        m_est = patron_estado.search(linea)
        if not m_est:
            continue

        estado = m_est.group(1).upper().replace(" ", "-")
        limpia = re.sub(r"^[\-\*\•\d\.\)\s]+", "", linea).strip()
        item = limpia if estado in limpia.upper() else f"{limpia} ({estado})"

        if equipo_actual == "local":
            if item not in bajas_local:
                bajas_local.append(item)
        elif equipo_actual == "visita":
            if item not in bajas_visita:
                bajas_visita.append(item)
        else:
            if item not in bajas_sin_asignar:
                bajas_sin_asignar.append(item)

    def _penalizacion(lista: list[str]) -> float:
        pts = 0.0
        for it in lista:
            l = it.lower()
            if "out" in l:
                pts += 3.0
            elif "doubtful" in l:
                pts += 1.5
            elif "questionable" in l or "day-to-day" in l or "day to day" in l:
                pts += 0.5
        return round(min(12.0, pts), 1)

    pen_loc = _penalizacion(bajas_local)
    pen_vis = _penalizacion(bajas_visita)

    return {
        "bajas_local": bajas_local,
        "bajas_visita": bajas_visita,
        "bajas_sin_asignar": bajas_sin_asignar,
        "ajuste_ataque_local_sugerido": -pen_loc,
        "ajuste_ataque_visita_sugerido": -pen_vis,
    }


def _buscar_web_tavily(
    competicion: str,
    equipo_local: str,
    equipo_visitante: str,
    fecha_ref: str,
    max_resultados: int = 6,
) -> tuple[list[dict], str]:
    """Consulta la web en vivo usando Tavily API (diseñada para agentes IA, sin bloqueos)."""
    api_key = _obtener_tavily_api_key()
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY no encontrada en entorno ni en st.secrets.")

    import requests

    query = f"{equipo_local} vs {equipo_visitante} confirmed lineups injuries team news {competicion}".strip()
    url = "https://api.tavily.com/search"    
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "advanced",
        "max_results": max_resultados,
        "include_answer": True,
        "include_raw_content": False,
        "days": 3,
    }

    resp = requests.post(url, json=payload, timeout=25)
    if resp.status_code != 200:
        raise RuntimeError(f"Tavily HTTP {resp.status_code}: {resp.text[:250]}")

    data = resp.json()
    resultados = []
    respuesta_directa = (data.get("answer") or "").strip()
    if respuesta_directa:
        resultados.append({
            "title": "Resumen directo Tavily",
            "body": respuesta_directa,
            "url": "",
        })

    for item in data.get("results") or []:
        resultados.append({
            "title": item.get("title") or "",
            "body": item.get("content") or "",
            "url": item.get("url") or "",
        })

    return resultados, query


def _construir_queries_respaldo(
    competicion: str,
    equipo_local: str,
    equipo_visitante: str,
) -> list[str]:
    """Genera 3 consultas en orden de prioridad según el idioma de la liga (sin fecha ISO rígida)."""
    comp_low = (competicion or "").lower()
    loc = equipo_local.strip()
    vis = equipo_visitante.strip()

    if any(k in comp_low for k in ("serie a", "italia", "coppa italia")):
        return [
            f"{loc} {vis} formazioni ufficiali infortunati squalificati",
            f"{loc} {vis} convocati probabili formazioni",
            f"{loc} {vis} lineups injuries",
        ]
    if any(k in comp_low for k in ("laliga", "la liga", "españa", "espana", "copa del rey", "colombia", "betplay", "libertadores", "sudamericana", "liga mx", "argentina")):
        return [
            f"{loc} {vis} alineaciones confirmadas bajas lesionados",
            f"{loc} {vis} convocatoria parte medico sanciones",
            f"{loc} {vis} lineups injuries",
        ]
    if any(k in comp_low for k in ("bundesliga", "alemania")):
        return [
            f"{loc} {vis} aufstellung verletzte sperren",
            f"{loc} {vis} lineups injuries",
            f"{loc} {vis} team news",
        ]
    if any(k in comp_low for k in ("ligue 1", "francia")):
        return [
            f"{loc} {vis} compositions probables blesses suspendus",
            f"{loc} {vis} lineups injuries",
            f"{loc} {vis} team news",
        ]
    return [
        f"{loc} {vis} confirmed lineups injuries team news",
        f"{loc} {vis} injury news starting xi",
        f"{loc} {vis} alineaciones bajas lesionados",
    ]


def _buscar_web_ddgs_multiquery(
    competicion: str,
    equipo_local: str,
    equipo_visitante: str,
    max_resultados: int = 6,
) -> tuple[list[dict], str]:
    """Respaldo secundario en cascada con ddgs."""
    from ddgs import DDGS

    queries = _construir_queries_respaldo(competicion, equipo_local, equipo_visitante)
    ultimo_error = ""

    with DDGS() as ddgs:
        for q in queries:
            try:
                res = list(ddgs.text(q, max_results=max_resultados))
                if res:
                    return res, q
            except Exception as exc:
                ultimo_error = str(exc)
                continue

    if ultimo_error:
        raise RuntimeError(ultimo_error)
    return [], queries[-1]


def consultar_parte_oficial_aleia(
    deporte: str,
    competicion: str,
    equipo_local: str,
    equipo_visitante: str,
    fecha_partido: str = "",
    forzar_actualizacion: bool = False,
) -> dict:
    """
    Paso 2 del nuevo flujo AXIOM v2.2:
    1) Consulta ESPN vía Aleia (sede, competición, existencia y bajas NBA).
    2) Si es fútbol y ESPN no publica parte oficial, activa:
- Respaldo Principal: Tavily API + filtro multiagente de Aleia.
- Respaldo Secundario: ddgs multi-idioma.
    """
    ahora = datetime.now(ZONA_COLOMBIA)
    fecha_ref = fecha_partido.strip() or ahora.strftime("%Y-%m-%d")
    clave = _clave_partido(deporte, equipo_local, equipo_visitante, fecha_ref)

    cache = _leer_cache()
    if not forzar_actualizacion and clave in cache:
        registro = dict(cache[clave])
        try:
            ts_guardado = datetime.fromisoformat(registro.get("timestamp", ""))
            if (ahora - ts_guardado) <= timedelta(minutes=TTL_CACHE_MINUTOS):
                registro["desde_cache"] = True
                if "bajas_estructuradas" not in registro:
                    registro["bajas_estructuradas"] = extraer_bajas_estructuradas_aleia(
                        registro.get("reporte_tactico", ""),
                        equipo_local,
                        equipo_visitante,
                    )
                if "hechos_json" not in registro:
                    registro["hechos_json"] = None
                if "error_hechos_json" not in registro:
                    registro["error_hechos_json"] = "Registro antiguo en caché sin hechos_json."
                return registro
        except Exception:
            pass

    if not ALEIA_DISPONIBLE:
        return {
            "ok": False,
            "alerta_critica": True,
            "mensaje_estado": f"No se pudo importar cerebro_aleia.py ({ERROR_IMPORT_ALEIA})",
            "reporte_tactico": "",
            "hechos_json": None,
            "error_hechos_json": "Aleia no disponible.",
            "bajas_estructuradas": extraer_bajas_estructuradas_aleia("", equipo_local, equipo_visitante),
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
            + _instruccion_bloque_hechos_json(
                deporte=deporte,
                competicion=competicion,
                equipo_local=equipo_local,
                equipo_visitante=equipo_visitante,
                fecha_ref=fecha_ref,
            )
        )
    else:
        prompt_sensor = (
            f"Verifica el partido oficial de {competicion or 'Fútbol'} entre {equipo_local} (Local) y "
            f"{equipo_visitante} (Visitante) para la fecha {fecha_ref}. "
            "1) Confirma primero si el encuentro está programado en esa fecha, la competición exacta, la instancia (si es final ida/vuelta, eliminación directa o fase regular) y la sede/estadio oficial. "
            "2) Lista únicamente las bajas confirmadas por lesión, sanción o novedades oficiales de convocados/plantilla separadas por equipo (si no hay parte oficial publicado aún, decláralo sin inventar nombres)."
            + _instruccion_bloque_hechos_json(
                deporte=deporte,
                competicion=competicion,
                equipo_local=equipo_local,
                equipo_visitante=equipo_visitante,
                fecha_ref=fecha_ref,
            )
        )

    resultado_aleia = ejecutar_consejo_aleia(
        consulta=prompt_sensor,
        forzar_web=True,
        modo_rapido_axiom=True,
    )

    veredicto_raw = (resultado_aleia.get("veredicto") or "").strip()
    veredicto, hechos_json_sensor, err_hechos_sensor = _extraer_hechos_json_del_texto(veredicto_raw)
    veredicto_low = veredicto.lower()

    frases_espn_vacio = [
        "sin parte oficial publicado",
        "no hay parte oficial disponible",
        "aún no publica",
        "no publica una lista nominal",
        "no publica la lista nominal",
        "sin novedades oficiales de convocados",
        "no ha publicado la lista nominal",
        "ninguno de los dos equipos",
        "sin bajas reportadas",
    ]
    es_vacio_espn = any(f in veredicto_low for f in frases_espn_vacio)
    respaldo_web_exitoso = False
    hechos_json_final = hechos_json_sensor
    error_hechos_final = err_hechos_sensor

    # Si es FÚTBOL y ESPN no publicó parte oficial, vamos directo a la web real
    if (not es_nba) and es_vacio_espn:
        # 1) INTENTO PRINCIPAL: Tavily API (web real sin bloqueos)
        try:
            resultados_tav, query_tav = _buscar_web_tavily(
                competicion=competicion,
                equipo_local=equipo_local,
                equipo_visitante=equipo_visitante,
                fecha_ref=fecha_ref,
                max_resultados=6,
            )
            if resultados_tav:
                fragmentos_tav = "\n\n".join(
                    f"- Título: {r.get('title', '')}\n  Resumen: {r.get('body', '')}\n  URL: {r.get('url', '')}"
                    for r in resultados_tav
                )
                prompt_filtro_tav = (
                    f"Actúa como filtro estricto de datos deportivos.\n"
                    f"Partido: {equipo_local} (Local) vs {equipo_visitante} (Visitante) | Fecha: {fecha_ref}\n\n"
                    "A partir ÚNICAMENTE de los siguientes resultados web en vivo, extrae:\n"
                    f"1. Bajas confirmadas por lesión o sanción y dudas de {equipo_local}.\n"
                    f"2. Bajas confirmadas por lesión o sanción y dudas de {equipo_visitante}.\n"
                    "3. Alineaciones confirmadas o probables (indicando si algún titular clave va al banco).\n\n"
                    "REGLAS: Ignora blogs de apuestas, cuotas, pronósticos o noticias viejas. No inventes nombres.\n"
                    "Si no hay bajas confirmadas en los fragmentos, indícalo claramente.\n\n"
                    f"Resultados:\n{fragmentos_tav}"
                    + _instruccion_bloque_hechos_json(
                        deporte=deporte,
                        competicion=competicion,
                        equipo_local=equipo_local,
                        equipo_visitante=equipo_visitante,
                        fecha_ref=fecha_ref,
                    )
                )
                res_filtrado_tav = ejecutar_consejo_aleia(
                    consulta=prompt_filtro_tav,
                    forzar_web=False,
                    modo_rapido_axiom=True,
                )
                veredicto_web_raw = (res_filtrado_tav.get("veredicto") or "").strip()
                veredicto_web, hechos_json_tav, err_hechos_tav = _extraer_hechos_json_del_texto(veredicto_web_raw)
                if veredicto_web:
                    veredicto = (
                        f"{veredicto}\n\n"
                        f"--- RESPALDO WEB EN VIVO (TAVILY + FILTRO ALEIA | query: {query_tav}) ---\n"
                        f"{veredicto_web}"
                    )
                    veredicto_low = veredicto.lower()
                    respaldo_web_exitoso = True
                    if hechos_json_tav is not None:
                        hechos_json_final = hechos_json_tav
                        error_hechos_final = None
                    elif err_hechos_tav:
                        error_hechos_final = err_hechos_tav
        except Exception as _err_tav:
            veredicto += f"\n\n[Aviso Tavily Search: {_err_tav}]"

        # 2) RESPALDO SECUNDARIO: ddgs (solo si Tavily no devolvió datos)
        if not respaldo_web_exitoso:
            try:
                resultados_web, query_usada = _buscar_web_ddgs_multiquery(
                    competicion=competicion,
                    equipo_local=equipo_local,
                    equipo_visitante=equipo_visitante,
                    max_resultados=6,
                )

                if resultados_web:
                    fragmentos = "\n\n".join(
                        f"- Título: {r.get('title', '')}\n  Resumen: {r.get('body', '')}"
                        for r in resultados_web
                    )
                    prompt_filtro = (
                        f"Actúa como filtro estricto de datos deportivos.\n"
                        f"Partido: {equipo_local} (Local) vs {equipo_visitante} (Visitante) | Fecha: {fecha_ref}\n\n"
                        "A partir ÚNICAMENTE de los siguientes fragmentos web, extrae:\n"
                        f"1. Bajas confirmadas por lesión o sanción de {equipo_local}.\n"
                        f"2. Bajas confirmadas por lesión o sanción de {equipo_visitante}.\n"
                        "3. Alineaciones confirmadas o probables y dudas si aparecen.\n\n"
                        "REGLAS: Ignora blogs de apuestas, cuotas, pronósticos o noticias viejas. No inventes nombres.\n"
                        "Si no hay bajas confirmadas en los fragmentos, indícalo claramente.\n\n"
                        f"Fragmentos:\n{fragmentos}"
                        + _instruccion_bloque_hechos_json(
                            deporte=deporte,
                            competicion=competicion,
                            equipo_local=equipo_local,
                            equipo_visitante=equipo_visitante,
                            fecha_ref=fecha_ref,
                        )
                    )
                    res_filtrado = ejecutar_consejo_aleia(
                        consulta=prompt_filtro,
                        forzar_web=False,
                        modo_rapido_axiom=True,
                    )
                    veredicto_web_raw = (res_filtrado.get("veredicto") or "").strip()
                    veredicto_web, hechos_json_ddgs, err_hechos_ddgs = _extraer_hechos_json_del_texto(veredicto_web_raw)
                    if veredicto_web:
                        veredicto = (
                            f"{veredicto}\n\n"
                            f"--- RESPALDO WEB FILTRADO POR ALEIA (ddgs | query: {query_usada}) ---\n"
                            f"{veredicto_web}"
                        )
                        veredicto_low = veredicto.lower()
                        respaldo_web_exitoso = True
                        if hechos_json_ddgs is not None:
                            hechos_json_final = hechos_json_ddgs
                            error_hechos_final = None
                        elif err_hechos_ddgs:
                            error_hechos_final = err_hechos_ddgs
                else:
                    veredicto += "\n\n[Aviso: Neither Tavily nor ddgs returned results. Pega el parte oficial manualmente arriba antes de pasar al Paso 3.]"
            except Exception as _err_ddg:
                veredicto += f"\n\n[Aviso: no se pudo ejecutar respaldo web con ddgs: {_err_ddg}]"

    # Alerta crítica SOLO si el partido no existe, no está programado hoy o la localía está invertida
    marcadores_alerta = [
        "no se enfrentan entre sí",
        "no disputan un partido",
        "localía está invertida",
        "no existe ningún partido",
        "no está programado",
    ]
    alerta_critica = any(m in veredicto_low for m in marcadores_alerta)
    bajas_estructuradas = extraer_bajas_estructuradas_aleia(
        veredicto,
        equipo_local,
        equipo_visitante,
    )

    registro_salida = {
        "ok": True,
        "alerta_critica": alerta_critica,
        "partido": f"{equipo_local} vs {equipo_visitante}",
        "deporte": deporte,
        "competicion": competicion,
        "fecha_partido": fecha_ref,
        "reporte_tactico": veredicto,
        "hechos_json": hechos_json_final,
        "error_hechos_json": error_hechos_final,
        "bajas_estructuradas": bajas_estructuradas,
        "ruta_usada": resultado_aleia.get("ruta_usada", ORIGEN_ALEIA),
        "datos_crudos_espn": (resultado_aleia.get("datos_vivos") or "")[:3000],
        "timestamp": ahora.isoformat(),
        "desde_cache": False,
    }

    # No guardar en caché si ESPN estaba vacío y el respaldo web también falló
    if not (es_vacio_espn and not respaldo_web_exitoso):
        cache[clave] = registro_salida
        _guardar_cache(cache)

    return registro_salida