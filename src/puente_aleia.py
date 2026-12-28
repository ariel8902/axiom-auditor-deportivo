from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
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
TTL_CACHE_MINUTOS = 30  # Bajado de 120 a 30 min para no servir alineaciones viejas

# ==============================================================================
# FILTRO DE FUENTES, VIGENCIA, ANTI-BASURA Y ANTI-CONTRADICCIÓN
# ==============================================================================
DOMINIOS_NIVEL_1 = (
    "premierleague.com",
    "laliga.com",
    "uefa.com",
    "legaseriea.it",
    "bundesliga.com",
    "ligue1.com",
    "fifa.com",
    "conmebol.com",
    "dimayor.com.co",
    "nba.com",
    "euroleaguebasketball.net",
    "fiba.basketball",
    "acb.com",
    # Portales oficiales de clubes más frecuentes (ampliable según liga)
    "manutd.com",
    "nottinghamforest.co.uk",
    "realmadrid.com",
    "fcbarcelona.com",
    "atleticodemadrid.com",
    "arsenal.com",
    "liverpoolfc.com",
    "mancity.com",
    "chelseafc.com",
    "tottenhamhotspur.com",
    "fcbayern.com",
    "bvb.de",
    "psg.fr",
    "acmilan.com",
    "inter.it",
    "juventus.com",
)

DOMINIOS_NIVEL_2 = (
    "bbc.com",
    "bbc.co.uk",
    "skysports.com",
    "espn.com",
    "espn.com.co",
    "espndeportes.espn.com",
    "theathletic.com",
    "nytimes.com",
    "reuters.com",
    "apnews.com",
    "theguardian.com",
    "marca.com",
    "as.com",
    "gazzetta.it",
    "lequipe.fr",
    "kicker.de",
    "transfermarkt.com",
    "transfermarkt.es",
    "cbssports.com",
    "rotowire.com",
    "winsports.co",
    "futbolred.com",
    "antena2.com",
)

# Solo dominios reales válidos para exclude_domains en Tavily API
DOMINIOS_LISTA_NEGRA_TAVILY = (
    "x.com",
    "twitter.com",
    "tiktok.com",
    "instagram.com",
    "facebook.com",
    "reddit.com",
    "blogspot.com",
    "wordpress.com",
    "medium.com",
    "substack.com",
    "sportsgambler.com",
    "forebet.com",
    "windrawwin.com",
    "predictz.com",
    "fansided.com",
    "sbnation.com",
)

# Palabras basura de URL/host: se aplican SOLO en Python (_clasificar_fuente_url)
PALABRAS_BLOQUEO_URL = (
    "tipster",
    "betting",
    "pronostico",
    "pronósticos",
    "apuestas",
    "odds",
    "picks",
    "freebets",
    "whoscored.com/articles",
)

TERMINOS_BASURA_TITULO = re.compile(
    r"\b(transfer|rumour|rumor|gossip|prediction|predictions|betting\s+tip|betting\s+tips|"
    r"fantasy|odds|preview\s+&\s+prediction|pron[oó]stico|apuesta|cuotas|fichaje|rumores)\b",
    flags=re.IGNORECASE,
)

TERMINOS_ALINEACION = re.compile(
    r"\b(starting\s+xi|lineup|line-up|confirmed\s+xi|alineaci[oó]n\s+confirmada|"
    r"once\s+titular|formazioni\s+ufficiali|aufstellung|compositions)\b",
    flags=re.IGNORECASE,
)

MAX_HORAS_LESIONES = 48
MAX_HORAS_ALINEACIONES = 6


def _extraer_host(url: str) -> str:
    try:
        netloc = urlparse((url or "").strip()).netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc
    except Exception:
        return ""


def _clasificar_fuente_url(url: str) -> tuple[int, str]:
    """
    Retorna (nivel, motivo):
      1 = Nivel 1 (oficial competición/club)
      2 = Nivel 2 (prensa verificada)
      0 = Bloqueada o fuera de lista blanca (no apta para bajas confirmadas)
    """
    if not url:
        return 0, "sin_url"
    u_low = url.lower()
    host = _extraer_host(u_low)
    if not host:
        return 0, "url_invalida"

    for dom_negro in DOMINIOS_LISTA_NEGRA_TAVILY:
        if host == dom_negro or host.endswith("." + dom_negro):
            return 0, f"lista_negra:{dom_negro}"

    for palabra in PALABRAS_BLOQUEO_URL:
        if palabra in host or palabra in u_low:
            return 0, f"palabra_bloqueada:{palabra}"

    for dom in DOMINIOS_NIVEL_1:
        if host == dom or host.endswith("." + dom):
            return 1, f"nivel_1:{dom}"

    for dom in DOMINIOS_NIVEL_2:
        if host == dom or host.endswith("." + dom):
            return 2, f"nivel_2:{dom}"

    return 0, f"fuera_lista_blanca:{host}"


def _parsear_fecha_publicacion(valor: str | None) -> datetime | None:
    if not valor:
        return None
    s = str(valor).strip()
    if not s:
        return None
    try:
        s_iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(s_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        dt = parsedate_to_datetime(s)
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _filtrar_resultados_web(
    resultados: list[dict],
    ahora_utc: datetime | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    Aplica en Python:
      1) Lista blanca Nivel 1/2 y lista negra estricta (dominios + palabras basura).
      2) Filtro anti-basura por título.
      3) Filtro temporal: >48h para lesiones, >6h para alineaciones confirmadas.
         Si NO trae fecha de publicación, se marca fecha_verificada=False y baja su prioridad.
    """
    ref_utc = ahora_utc or datetime.now(timezone.utc)
    aprobados: list[dict] = []
    descartados: list[dict] = []

    for item in resultados or []:
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or item.get("content") or "").strip()
        url = str(item.get("url") or item.get("href") or "").strip()
        pub_raw = item.get("published_date") or item.get("date")

        nivel, razon_fuente = _clasificar_fuente_url(url)
        if nivel == 0:
            descartados.append({"url": url, "title": title, "motivo": razon_fuente})
            continue

        if TERMINOS_BASURA_TITULO.search(title):
            descartados.append({"url": url, "title": title, "motivo": "titulo_basura"})
            continue

        dt_pub = _parsear_fecha_publicacion(pub_raw)
        fecha_verificada = False
        if dt_pub is not None:
            fecha_verificada = True
            edad_horas = (ref_utc - dt_pub).total_seconds() / 3600.0
            es_alineacion = bool(TERMINOS_ALINEACION.search(f"{title} {body}"))
            limite = MAX_HORAS_ALINEACIONES if es_alineacion else MAX_HORAS_LESIONES
            if edad_horas > limite:
                descartados.append({
                    "url": url,
                    "title": title,
                    "motivo": f"vencida_{round(edad_horas, 1)}h_max_{limite}h",
                })
                continue

        aprobado = dict(item)
        aprobado["nivel_fuente"] = nivel
        aprobado["fuente_clasificacion"] = razon_fuente
        aprobado["fecha_verificada"] = fecha_verificada
        aprobados.append(aprobado)

    # Prioriza: 1) con fecha verificada, 2) Nivel 1 sobre Nivel 2
    aprobados.sort(key=lambda r: (0 if r.get("fecha_verificada") else 1, r.get("nivel_fuente", 9)))
    return aprobados, descartados


def _norm_nombre_jugador(nombre: str) -> str:
    txt = (nombre or "").strip().lower()
    txt = re.sub(r"[^a-záéíóúñü0-9\s]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _extraer_alineacion_confirmada(texto_reporte: str) -> set[str]:
    """
    Respaldo por texto si ===HECHOS_JSON=== no trajo alineacion_confirmada.
    """
    jugadores: set[str] = set()
    en_bloque_xi = False
    patron_inicio = re.compile(
        r"(alineaci[oó]n\s+confirmada|once\s+titular\s+confirmado|starting\s+xi\s+confirmed|confirmed\s+lineup)",
        flags=re.IGNORECASE,
    )
    patron_fin = re.compile(r"^\s*(bajas|lesionados|dudas|resumen|aviso|---|\Z)", flags=re.IGNORECASE)

    for linea_raw in (texto_reporte or "").splitlines():
        linea = linea_raw.strip()
        if not linea:
            if en_bloque_xi:
                en_bloque_xi = False
            continue
        _neg = bool(re.search(r"\b(no|sin|pendiente|aun no|todavia no|no hay)\b", linea, flags=re.IGNORECASE))
        _es_encabezado = linea.startswith("#") or linea.startswith("**") or bool(patron_inicio.match(linea.lstrip("#* ")))
        if patron_inicio.search(linea) and _es_encabezado and not _neg:
            en_bloque_xi = True
            cola = linea.split(":", 1)[1] if ":" in linea else ""
            if cola:
                for tok in re.split(r"[,;/|]", cola):
                    n = _norm_nombre_jugador(tok)
                    if len(n) >= 4:
                        jugadores.add(n)
            continue
        if en_bloque_xi:
            if patron_fin.search(linea):
                en_bloque_xi = False
                continue
            limpia = re.sub(r"^[\-\*\•\d\.\)\s]+", "", linea)
            for tok in re.split(r"[,;/|]", limpia):
                n = _norm_nombre_jugador(tok)
                if len(n) >= 4:
                    jugadores.add(n)
    return jugadores


def _aplicar_reglas_anti_contradiccion(
    hechos_json: dict | None,
    texto_reporte: str,
) -> tuple[dict | None, list[dict]]:
    """
    Regla anti-contradicción determinista en Python:
      1) Usa primero alineacion_confirmada del JSON; solo si está vacía usa el parser de texto.
      2) Si un jugador está en alineacion_confirmada, se elimina de bajas confirmadas
         y se registra en conflictos_resueltos con 'prevalece_alineacion_confirmada'.
      3) Si hay conflicto sobre el mismo jugador SIN alineación confirmada,
         se degrada a 'dudoso' (bajas_dudosas), nunca a confirmada.
    """
    if not isinstance(hechos_json, dict):
        return hechos_json, []

    conflictos_resueltos: list[dict] = list(hechos_json.get("conflictos_resueltos") or [])

    alin_set: set[str] = set()
    alin_json = hechos_json.get("alineacion_confirmada")
    if isinstance(alin_json, dict):
        for lado in ("local", "visita"):
            for j in alin_json.get(lado) or []:
                n = _norm_nombre_jugador(str(j))
                if n:
                    alin_set.add(n)
    elif isinstance(alin_json, list):
        for j in alin_json:
            n = _norm_nombre_jugador(str(j))
            if n:
                alin_set.add(n)

    # Respaldo de texto únicamente si el JSON no trajo alineación confirmada
    if not alin_set:
        alin_set = _extraer_alineacion_confirmada(texto_reporte)

    hechos_in = list(hechos_json.get("hechos") or [])
    por_jugador: dict[str, list[dict]] = {}
    sin_jugador: list[dict] = []

    for h in hechos_in:
        if not isinstance(h, dict):
            continue
        jug = _norm_nombre_jugador(str(h.get("jugador") or ""))
        if not jug:
            sin_jugador.append(h)
            continue
        por_jugador.setdefault(jug, []).append(dict(h))

    hechos_out: list[dict] = list(sin_jugador)
    for jug_norm, items in por_jugador.items():
        # 1) Si el jugador aparece en alineacion_confirmada -> pisa cualquier baja confirmada
        en_xi = any(jug_norm == a or jug_norm in a or a in jug_norm for a in alin_set)
        if en_xi:
            nombre_orig = items[0].get("jugador") or jug_norm
            conflictos_resueltos.append({
                "jugador": nombre_orig,
                "motivo": "prevalece_alineacion_confirmada",
                "accion": "eliminado_de_bajas_confirmadas",
            })
            continue

        # 2) Sin alineación confirmada: detectar conflicto entre estados
        estados = {str(it.get("estado") or "").strip().lower() for it in items if it.get("estado")}
        if len(estados) > 1 or ("confirmado" in estados and "dudoso" in estados):
            nombre_orig = items[0].get("jugador") or jug_norm
            for it in items:
                it["estado"] = "dudoso"
                hechos_out.append(it)
            conflictos_resueltos.append({
                "jugador": nombre_orig,
                "motivo": "conflicto_sin_alineacion_confirmada",
                "accion": "degradado_a_bajas_dudosas",
            })
        else:
            hechos_out.extend(items)

    hechos_json["hechos"] = hechos_out
    hechos_json["conflictos_resueltos"] = conflictos_resueltos
    return hechos_json, conflictos_resueltos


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
        '  "alineacion_confirmada": {\n'
        '    "local": [],\n'
        '    "visita": []\n'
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
        "hora_hecho_utc: si la fuente indica fecha/hora de publicacion, ponla en formato ISO UTC (ej. 2026-01-01T15:30:00Z); si no la indica, dejala en null, nunca la inventes ni uses la hora actual. "
        "Valores permitidos: equipo en [\"LOCAL\", \"VISITA\"], rol en [\"titular_sensible\", \"titular\", \"suplente\", \"sin_dato\"], "
        "estado en [\"confirmado\", \"dudoso\"], fuente_tipo en [\"oficial_club\", \"liga_oficial\", \"periodista_identificado\"], "
        "mercado_afectado en [\"ambos_marcan\", \"handicap\", \"total\", \"resultado\", \"todos\"]. "
        "OBLIGATORIO: cada baja, duda o ausencia que menciones en tu reporte libre DEBE aparecer como un elemento de hechos, con jugador, equipo y estado confirmado o dudoso segun corresponda. "
        "hechos solo puede ser [] si tu reporte no menciona ninguna baja ni duda en ningun equipo. "
        "Si mencionas una baja en texto y no la incluyes en hechos, el JSON se considera invalido."
    )


def _extraer_hechos_json_del_texto(texto: str) -> tuple[str, dict | None, str | None]:
    """
    Separa ===HECHOS_JSON===...===FIN_HECHOS_JSON=== del reporte libre.
    Conserva alineacion_confirmada y conflictos_resueltos sin romper JSONs viejos.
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

    claves_requeridas = {"partido_verificado", "partido_ya_arranco", "meta_partido", "hechos"}
    if not claves_requeridas.issubset(set(parsed.keys())):
        faltantes = sorted(claves_requeridas - set(parsed.keys()))
        return texto_limpio, None, f"Faltan claves requeridas en hechos_json: {', '.join(faltantes)}."

    meta_raw = parsed.get("meta_partido")
    meta_limpia = meta_raw if isinstance(meta_raw, dict) else {}

    alin_raw = parsed.get("alineacion_confirmada")
    if isinstance(alin_raw, dict):
        alin_limpia = {
            "local": [str(x).strip() for x in (alin_raw.get("local") or []) if str(x).strip()],
            "visita": [str(x).strip() for x in (alin_raw.get("visita") or []) if str(x).strip()],
        }
    else:
        alin_limpia = {"local": [], "visita": []}

    conflictos_raw = parsed.get("conflictos_resueltos")
    conflictos_limpios = list(conflictos_raw) if isinstance(conflictos_raw, list) else []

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
        "alineacion_confirmada": alin_limpia,
        "conflictos_resueltos": conflictos_limpios,
        "hechos": hechos_limpios,
    }
    return texto_limpio, normalizado, None


def _hechos_json_es_util(hechos_obj: dict | None) -> bool:
    if not isinstance(hechos_obj, dict):
        return False
    if bool(hechos_obj.get("partido_verificado", False)):
        return True
    if hechos_obj.get("hechos"):
        return True
    alin = hechos_obj.get("alineacion_confirmada")
    if isinstance(alin, dict) and (alin.get("local") or alin.get("visita")):
        return True
    if isinstance(alin, list) and len(alin) > 0:
        return True
    return False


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
    max_resultados: int = 8,
) -> tuple[list[dict], list[dict], str]:
    """Consulta la web en vivo usando Tavily API en modo news con lista blanca/negra y filtro temporal."""
    api_key = _obtener_tavily_api_key()
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY no encontrada en entorno ni en st.secrets.")

    import requests

    query = f"{equipo_local} vs {equipo_visitante} confirmed lineups injuries team news {competicion}".strip()
    url = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "topic": "news",
        "search_depth": "advanced",
        "max_results": max_resultados,
        "include_answer": False,
        "include_raw_content": False,
        "include_domains": list(DOMINIOS_NIVEL_1 + DOMINIOS_NIVEL_2),
        "exclude_domains": list(DOMINIOS_LISTA_NEGRA_TAVILY),
        "days": 2,
    }

    resp = requests.post(url, json=payload, timeout=25)
    if resp.status_code != 200:
        raise RuntimeError(f"Tavily HTTP {resp.status_code}: {resp.text[:250]}")

    data = resp.json()
    crudos = []
    for item in data.get("results") or []:
        crudos.append({
            "title": item.get("title") or "",
            "body": item.get("content") or "",
            "url": item.get("url") or "",
            "published_date": item.get("published_date"),
        })

    aprobados, descartados = _filtrar_resultados_web(crudos)
    return aprobados, descartados, query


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
    max_resultados: int = 8,
) -> tuple[list[dict], list[dict], str]:
    """Respaldo secundario en cascada con ddgs filtrado por lista blanca/negra y anti-basura."""
    from ddgs import DDGS

    queries = _construir_queries_respaldo(competicion, equipo_local, equipo_visitante)
    ultimo_error = ""
    ultimo_descartados: list[dict] = []

    with DDGS() as ddgs:
        for q in queries:
            try:
                res_crudos = list(ddgs.text(q, max_results=max_resultados))
                if not res_crudos:
                    continue
                normalizados = [
                    {
                        "title": r.get("title") or "",
                        "body": r.get("body") or "",
                        "url": r.get("href") or r.get("url") or "",
                        "published_date": r.get("date"),
                    }
                    for r in res_crudos
                ]
                aprobados, descartados = _filtrar_resultados_web(normalizados)
                ultimo_descartados = descartados
                if aprobados:
                    return aprobados, descartados, q
            except Exception as exc:
                ultimo_error = str(exc)
                continue

    if ultimo_error:
        raise RuntimeError(ultimo_error)
    return [], ultimo_descartados, queries[-1]


def _resumir_hechos_diag(hechos_obj: dict | None) -> str:
    if not isinstance(hechos_obj, dict):
        return "None (sin bloque ===HECHOS_JSON=== válido)"
    pv = bool(hechos_obj.get("partido_verificado", False))
    n_hechos = len(hechos_obj.get("hechos") or [])
    alin = hechos_obj.get("alineacion_confirmada")
    if isinstance(alin, dict):
        n_loc = len(alin.get("local") or [])
        n_vis = len(alin.get("visita") or [])
    elif isinstance(alin, list):
        n_loc = len(alin)
        n_vis = 0
    else:
        n_loc = 0
        n_vis = 0
    return f"partido_verificado={str(pv).lower()}, hechos={n_hechos}, alineacion_local={n_loc}, alineacion_visita={n_vis}"


def _construir_bloque_diagnostico(
    tav_aprobadas: list[dict],
    tav_descartadas: list[dict],
    ddgs_usado: bool,
    hechos_sensor: dict | None,
    hechos_final: dict | None,
    conflictos_resueltos: list[dict],
) -> tuple[str, dict]:
    n_ap = len(tav_aprobadas or [])
    n_desc = len(tav_descartadas or [])

    lineas = [
        "--- DIAGNÓSTICO ALEIA ---",
        f"Tavily: {n_ap} aprobadas, {n_desc} descartadas"
        + (" (ALERTA: Tavily aprobó 0 fuentes)" if n_ap == 0 else ""),
    ]

    if n_ap > 0:
        lineas.append("Aprobadas:")
        for r in (tav_aprobadas or [])[:8]:
            dom = _extraer_host(str(r.get("url") or "")) or "sin_dominio"
            niv = r.get("nivel_fuente", "?")
            fv = str(bool(r.get("fecha_verificada", False))).lower()
            tit = str(r.get("title") or "").strip().replace("\n", " ")[:80]
            lineas.append(f"  - {dom} | nivel {niv} | fecha_verificada={fv} | {tit}")
    else:
        lineas.append("Aprobadas: ninguna (0 fuentes aprobadas por lista blanca/filtros)")

    if n_desc > 0:
        lineas.append("Descartadas:")
        for d in (tav_descartadas or [])[:8]:
            dom = _extraer_host(str(d.get("url") or "")) or "sin_dominio"
            mot = str(d.get("motivo") or "desconocido")
            lineas.append(f"  - {dom} | {mot}")
    else:
        lineas.append("Descartadas: ninguna")

    lineas.append(f"DDGS usado: {'sí' if ddgs_usado else 'no'}")
    lineas.append(f"Hechos JSON sensor: {_resumir_hechos_diag(hechos_sensor)}")
    lineas.append(f"Hechos JSON final: {_resumir_hechos_diag(hechos_final)}")
    lineas.append(f"Conflictos resueltos: {len(conflictos_resueltos or [])}")

    texto_diag = "\n".join(lineas)
    dict_diag = {
        "tavily_aprobadas": n_ap,
        "tavily_descartadas": n_desc,
        "ddgs_usado": ddgs_usado,
        "hechos_json_sensor": _resumir_hechos_diag(hechos_sensor),
        "hechos_json_final": _resumir_hechos_diag(hechos_final),
        "conflictos_resueltos": len(conflictos_resueltos or []),
    }
    return texto_diag, dict_diag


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
    2) En FÚTBOL, el respaldo web filtrado con lista blanca (Tavily -> ddgs) se ejecuta SIEMPRE
       (no solo cuando ESPN está vacío) para evitar contradicciones o ruido del primer reporte.
       Si el respaldo web devuelve hechos_json útil, sus hechos y alineación pisan al reporte libre.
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
                _hj = registro.get("hechos_json") or {}
                _sin_hechos = not (_hj.get("hechos") if isinstance(_hj, dict) else None)
                if registro.get("bajas_estructuradas") and _sin_hechos:
                    pass  # cache invalida: bajas sin hechos, refetch
                else:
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
            "2) Lista únicamente las bajas confirmadas por lesión, sanción o novedades oficiales de convocados/plantilla separadas por equipo (si no hay parte oficial publicado aún, decláralo sin inventar nombres). "
            "3) Ignora redes sociales (X/Twitter, TikTok, Instagram, Facebook, Reddit), blogs de fans, tipsters y rumores."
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

    # Variables de diagnóstico
    diag_tav_aprobadas: list[dict] = []
    diag_tav_descartadas: list[dict] = []
    diag_ddgs_usado = False

    # OPCIÓN A: En FÚTBOL el respaldo web filtrado con lista blanca se ejecuta SIEMPRE
    if True:  # respaldo lista blanca tambien en NBA
        fuentes_descartadas_resumen: list[str] = []

        # 1) INTENTO PRINCIPAL: Tavily API con lista blanca/negra
        try:
            resultados_tav, descartados_tav, query_tav = _buscar_web_tavily(
                competicion=competicion,
                equipo_local=equipo_local,
                equipo_visitante=equipo_visitante,
                fecha_ref=fecha_ref,
                max_resultados=8,
            )
            diag_tav_aprobadas = list(resultados_tav or [])
            diag_tav_descartadas = list(descartados_tav or [])

            fuentes_descartadas_resumen.extend(
                f"{d.get('motivo')} ({_extraer_host(d.get('url', ''))})"
                for d in (descartados_tav or [])
                if str(d.get("motivo", "")).startswith("fuera_lista_blanca:")
            )
            if resultados_tav:
                fragmentos_tav = "\n\n".join(
                    f"- [Nivel {r.get('nivel_fuente', 2)} | fecha_verificada={r.get('fecha_verificada', False)}] "
                    f"Título: {r.get('title', '')}\n"
                    f"  Resumen: {r.get('body', '')}\n  URL: {r.get('url', '')}"
                    for r in resultados_tav
                )
                prompt_filtro_tav = (
                    f"Actúa como filtro estricto de datos deportivos.\n"
                    f"Partido: {equipo_local} (Local) vs {equipo_visitante} (Visitante) | Fecha: {fecha_ref}\n\n"
                    "A partir ÚNICAMENTE de los siguientes resultados web verificados (Nivel 1 oficial > Nivel 2 prensa), extrae:\n"
                    f"1. Bajas confirmadas por lesión o sanción y dudas de {equipo_local}.\n"
                    f"2. Bajas confirmadas por lesión o sanción y dudas de {equipo_visitante}.\n"
                    "3. Alineaciones confirmadas o probables (indicando si algún titular clave va al banco).\n\n"
                    "REGLAS: Ignora blogs de apuestas, cuotas, pronósticos o noticias viejas. No inventes nombres.\n"
                    "Si un resultado tiene fecha_verificada=false, no lo uses para confirmar bajas ni suspensiones.\n"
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
                        f"--- RESPALDO WEB EN VIVO (TAVILY + LISTA BLANCA + FILTRO ALEIA | query: {query_tav}) ---\n"
                        f"{veredicto_web}"
                    )
                    veredicto_low = veredicto.lower()
                    respaldo_web_exitoso = True
                    # Solo pisa hechos_json_final si el nuevo JSON es útil o el actual no lo es
                    if hechos_json_tav is not None:
                        if (not es_nba and _hechos_json_es_util(hechos_json_tav)) or not _hechos_json_es_util(hechos_json_final):
                            hechos_json_final = hechos_json_tav
                            error_hechos_final = None
                    elif err_hechos_tav and not _hechos_json_es_util(hechos_json_final):
                        error_hechos_final = err_hechos_tav
        except Exception as _err_tav:
            veredicto += f"\n\n[Aviso Tavily Search: {_err_tav}]"

        # 2) RESPALDO SECUNDARIO: ddgs filtrado (solo si Tavily no devolvió datos)
        if not respaldo_web_exitoso:
            try:
                resultados_web, descartados_ddgs, query_usada = _buscar_web_ddgs_multiquery(
                    competicion=competicion,
                    equipo_local=equipo_local,
                    equipo_visitante=equipo_visitante,
                    max_resultados=8,
                )
                fuentes_descartadas_resumen.extend(
                    f"{d.get('motivo')} ({_extraer_host(d.get('url', ''))})"
                    for d in (descartados_ddgs or [])
                    if str(d.get("motivo", "")).startswith("fuera_lista_blanca:")
                )
                if resultados_web:
                    diag_ddgs_usado = True
                    fragmentos = "\n\n".join(
                        f"- [Nivel {r.get('nivel_fuente', 2)} | fecha_verificada={r.get('fecha_verificada', False)}] "
                        f"Título: {r.get('title', '')}\n"
                        f"  Resumen: {r.get('body', '')}\n  URL: {r.get('url', '')}"
                        for r in resultados_web
                    )
                    prompt_filtro = (
                        f"Actúa como filtro estricto de datos deportivos.\n"
                        f"Partido: {equipo_local} (Local) vs {equipo_visitante} (Visitante) | Fecha: {fecha_ref}\n\n"
                        "A partir ÚNICAMENTE de los siguientes fragmentos web verificados (Nivel 1 oficial > Nivel 2 prensa), extrae:\n"
                        f"1. Bajas confirmadas por lesión o sanción de {equipo_local}.\n"
                        f"2. Bajas confirmadas por lesión o sanción de {equipo_visitante}.\n"
                        "3. Alineaciones confirmadas o probables y dudas si aparecen.\n\n"
                        "REGLAS: Ignora blogs de apuestas, cuotas, pronósticos o noticias viejas. No inventes nombres.\n"
                        "Si un resultado tiene fecha_verificada=false, no lo uses para confirmar bajas ni suspensiones.\n"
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
                            f"--- RESPALDO WEB FILTRADO POR ALEIA (ddgs + LISTA BLANCA | query: {query_usada}) ---\n"
                            f"{veredicto_web}"
                        )
                        veredicto_low = veredicto.lower()
                        respaldo_web_exitoso = True
                        if hechos_json_ddgs is not None:
                            if (not es_nba and _hechos_json_es_util(hechos_json_ddgs)) or not _hechos_json_es_util(hechos_json_final):
                                hechos_json_final = hechos_json_ddgs
                                error_hechos_final = None
                        elif err_hechos_ddgs and not _hechos_json_es_util(hechos_json_final):
                            error_hechos_final = err_hechos_ddgs
                else:
                    veredicto += "\n\n[Aviso: Neither Tavily nor ddgs returned verified results from whitelist. Pega el parte oficial manualmente arriba antes de pasar al Paso 3.]"
            except Exception as _err_ddg:
                veredicto += f"\n\n[Aviso: no se pudo ejecutar respaldo web con ddgs: {_err_ddg}]"

        if not respaldo_web_exitoso and fuentes_descartadas_resumen:
            unicos = sorted(set(fuentes_descartadas_resumen))[:6]
            veredicto += (
                "\n\n[Aviso fuentes: se descartaron dominios fuera de lista blanca para bajas confirmadas "
                "(revisar si alguno es web oficial de club): " + ", ".join(unicos) + "]"
            )

    # Regla anti-contradicción determinista en Python antes de devolver hechos_json
    hechos_json_final, conflictos_resueltos = _aplicar_reglas_anti_contradiccion(
        hechos_json_final,
        veredicto,
    )

    # Diagnóstico visible al final de reporte_tactico
    texto_diag, dict_diag = _construir_bloque_diagnostico(
        tav_aprobadas=diag_tav_aprobadas,
        tav_descartadas=diag_tav_descartadas,
        ddgs_usado=diag_ddgs_usado,
        hechos_sensor=hechos_json_sensor,
        hechos_final=hechos_json_final,
        conflictos_resueltos=conflictos_resueltos,
    )
    veredicto = f"{veredicto}\n\n{texto_diag}"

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
        "diagnostico_aleia": dict_diag,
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