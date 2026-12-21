import os
import re
import json
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pathlib
import base64
from pathlib import Path
from typing import Dict, Any, Tuple, List
from rapidocr_onnxruntime import RapidOCR

DIR_BASE = Path(__file__).resolve().parent.parent
ARCHIVO_ENV = DIR_BASE / ".env"

# Caché en memoria para evitar consultar GET /models en cada partido
_CACHE_MODELO_GROQ = {"modelo": None, "ts": 0.0}

# Única fuente de verdad para AXIOM v2.2 (importada directamente por panel_control.py)
REGLA_AUDITORIA_DISCIPLINA = (
    "En Baloncesto (NBA) NO existe empate (X) ni doble oportunidad (1X, X2, 12); prohibido evaluarlos o mencionarlos. "
    "En Bitácora (BetPlay) aprueba MÁXIMO 1 OPCIÓN ÚNICA por partido (la de mayor probabilidad y estabilidad) "
    "ÚNICAMENTE si supera Probabilidad >= 66.5% en NBA (o >= 65.0% en Fútbol), "
    "Cuota >= 1.50 en Fútbol (sin techo) o Cuota entre 1.45 y 1.64 en NBA, "
    "0% < EV <= 18% y Divergencia <= 25 pts; "
    "PROHIBIDO aprobar 'Más de / Over' (ni total partido ni total equipo) en NBA si la cuota es >= 1.65. "
    "En modo AXIOM_Quant | Bet2Invest se permite MÁXIMO 2 PICKS INDEPENDIENTES por partido en NBA "
    "(1 por familia de mercado: ej. Resultado/Hándicap + Total de puntos) y MÁXIMO 1 PICK en Fútbol, "
    "con Probabilidad >= 62.5%, Cuota >= 1.65, 3.0% <= EV <= 16.0% y Divergencia <= 20 pts. "
    "Si ninguna cumple, dicta NO OPERAR. "
    "No inventes bajas, lesiones ni noticias no verificadas."
)

# Patrones dinámicos para clasificar severidad e impacto de bajas (sin hardcodear equipos ni jugadores)
_PAT_BAJA_CONFIRMADA = re.compile(
    r"\b(out|fuera|descartad[oa]|baja confirmada|ruled out|suspendid[oa]|suspended|"
    r"sancionad[oa]|lesionad[oa]|injured|season[- ]ending|no disponible|ausente|ausencia)\b",
    re.IGNORECASE,
)
_PAT_BAJA_DUDA = re.compile(
    r"\b(questionable|doubtful|probable|day[- ]to[- ]day|gtd|en duda|evaluaci[oó]n|duda|molestias)\b",
    re.IGNORECASE,
)
_PAT_IMPACTO_ALTO = re.compile(
    r"\b(titular|starter|estrella|star|figura|clave|principal|franquicia|goleador|"
    r"m[aá]ximo anotador|leading scorer|mvp|all[- ]star|capit[aá]n|captain|primary|core|eje|referente)\b",
    re.IGNORECASE,
)
_PAT_IMPACTO_BAJO = re.compile(
    r"\b(suplente|rotaci[oó]n|rotation|bench|reserva|two[- ]way|g[- ]league|juvenil|"
    r"no habitual|tercer arquero|minor|banca|profundidad|descarte t[eé]cnico)\b",
    re.IGNORECASE,
)


def _es_deporte_nba(competicion: str) -> bool:
    comp_low = str(competicion or "").lower()
    return any(k in comp_low for k in ("nba", "baloncesto", "basket"))


def _es_mercado_over(nombre_mercado: str) -> bool:
    m = (nombre_mercado or "").lower().replace("á", "a")
    return any(k in m for k in ("mas de", "over"))


def _es_mercado_under(nombre_mercado: str) -> bool:
    m = (nombre_mercado or "").lower().replace("á", "a")
    return any(k in m for k in ("menos de", "under"))


def _limpiar_negaciones_bajas(texto: str) -> str:
    """Elimina frases que niegan bajas antes de evaluar palabras clave."""
    t = (texto or "").lower()
    patrones_negacion = [
        r"\bno\s+(?:hay|existen|tiene|tienen|reporta|reportan|presenta|presentan|registra|registran)\s+(?:bajas|lesiones|ausencias|lesionados|sancionados)(?:\s+defensiv[ao]s?)?",
        r"\bsin\s+(?:bajas|lesiones|ausencias|lesionados|sancionados)(?:\s+(?:oficiales|confirmadas|reportadas|sensibles|defensiv[ao]s?|en\s+defensa))?",
        r"\bdefensa\s+(?:completa|titular|sana|al\s+100%|sin\s+bajas)",
        r"\bplantilla\s+(?:completa|sana|al\s+100%)",
        r"\bno\s+hay\s+parte\s+oficial\s+publicado",
    ]
    for p in patrones_negacion:
        t = re.sub(p, " ", t)
    return t


def _extraer_lineas_equipo(contexto_usuario: str, nombre_equipo: str) -> List[str]:
    """Extrae solo las oraciones/líneas de contexto_usuario que mencionan al equipo evaluado."""
    if not contexto_usuario or not nombre_equipo:
        return []
    tokens = [
        w.lower()
        for w in re.sub(r"[^a-zA-Z0-9\s]", " ", nombre_equipo).split()
        if len(w) >= 4 and w.lower() not in {"club", "real", "city", "deportivo", "atletico", "sporting", "united"}
    ]
    if not tokens:
        tokens = [nombre_equipo.strip().lower()]

    fragmentos = re.split(r"[\n\r.;]+", contexto_usuario)
    return [
        frag.strip()
        for frag in fragmentos
        if frag.strip() and any(tk in frag.lower() for tk in tokens)
    ]


def _clasificar_baja_linea(linea: str) -> Dict[str, str] | None:
    """Clasifica una línea de baja por estado ('out'/'duda') e impacto ('alto'/'medio'/'bajo')."""
    txt_limpio = _limpiar_negaciones_bajas(str(linea or "").strip())
    if not txt_limpio.strip():
        return None

    es_confirmada = bool(_PAT_BAJA_CONFIRMADA.search(txt_limpio)) or ("out (" in txt_limpio) or ("out |" in txt_limpio)
    es_duda = bool(_PAT_BAJA_DUDA.search(txt_limpio))

    if not (es_confirmada or es_duda):
        return None

    if _PAT_IMPACTO_ALTO.search(txt_limpio):
        impacto = "alto"
    elif _PAT_IMPACTO_BAJO.search(txt_limpio):
        impacto = "bajo"
    else:
        impacto = "medio"

    estado = "out" if es_confirmada else "duda"
    return {"texto": str(linea).strip(), "estado": estado, "impacto": impacto}


def _resumir_bajas_equipo(bajas_lista: List[str], lineas_ctx: List[str]) -> Dict[str, Any]:
    """Resume la severidad real de las bajas de un equipo."""
    items: List[Dict[str, str]] = []
    for fuente in list(bajas_lista or []) + list(lineas_ctx or []):
        c = _clasificar_baja_linea(str(fuente))
        if c:
            items.append(c)

    altas_out = [i for i in items if i["estado"] == "out" and i["impacto"] == "alto"]
    medias_out = [i for i in items if i["estado"] == "out" and i["impacto"] == "medio"]
    bajas_out = [i for i in items if i["estado"] == "out" and i["impacto"] == "bajo"]
    dudas = [i for i in items if i["estado"] == "duda"]

    total_out_relevantes = len(altas_out) + len(medias_out)
    es_relevante = bool(altas_out) or total_out_relevantes >= 2 or (
        len(medias_out) == 1 and not bajas_out
    )

    if altas_out or total_out_relevantes >= 2:
        nivel = "alto"
    elif len(medias_out) == 1:
        nivel = "medio"
    elif bajas_out or dudas:
        nivel = "bajo"
    else:
        nivel = "ninguno"

    return {
        "nivel": nivel,
        "es_relevante": es_relevante,
        "altas_out": len(altas_out),
        "medias_out": len(medias_out),
        "bajas_out": len(bajas_out),
        "dudas": len(dudas),
    }


def _tiene_baja_defensiva(texto_estructurado: str) -> bool:
    """Evalúa únicamente texto ya filtrado por equipo y limpio de negaciones."""
    t = _limpiar_negaciones_bajas(texto_estructurado)
    if not t.strip():
        return False

    keywords_baja = (
        "baja", "bajas", "lesionado", "lesionada", "lesion", "lesión",
        "descartado", "descartada", "fuera por", "ausencia", "ausente",
        "no disponible", "out (", "out |", "injured", "sancionado", "suspendido",
        "duda", "molestias",
    )
    keywords_defensa = (
        "defensa", "defensas", "defensor", "defensivo", "defensiva",
        "zaga", "central", "lateral", "carrilero", "portero", "arquero",
        "guardameta", "goalkeeper", "defender", "center back", "fullback",
        "cb", "lb", "rb", "gk",
    )
    return any(k in t for k in keywords_baja) and any(k in t for k in keywords_defensa)


def _evaluar_riesgo_cruzado_under(
    aprobados: List[Dict[str, Any]],
    equipo_local: str,
    equipo_visita: str,
    bajas_loc: List[str],
    bajas_vis: List[str],
    contexto_usuario: str,
) -> Tuple[bool, str]:
    """
    FUSIÓN REAL POR EQUIPO (sin auditoria_txt ni nombres quemados):
    - Visita Under -> revisa SOLO bajas_loc + líneas de contexto que mencionen al local.
    - Local Under  -> revisa SOLO bajas_vis + líneas de contexto que mencionen a la visita.
    - Under partido -> revisa ambos por separado.
    """
    picks_under = [p for p in (aprobados or []) if _es_mercado_under(str(p.get("Mercado", "")))]
    if not picks_under:
        return False, ""

    txt_bajas_loc = " | ".join(str(x) for x in (bajas_loc or []))
    txt_bajas_vis = " | ".join(str(x) for x in (bajas_vis or []))
    ctx_loc = " | ".join(_extraer_lineas_equipo(contexto_usuario, equipo_local))
    ctx_vis = " | ".join(_extraer_lineas_equipo(contexto_usuario, equipo_visita))

    fuente_local = f"{txt_bajas_loc} | {ctx_loc}"
    fuente_visita = f"{txt_bajas_vis} | {ctx_vis}"

    el_low = (equipo_local or "").strip().lower()
    ev_low = (equipo_visita or "").strip().lower()

    for p in picks_under:
        nom_m = str(p.get("Mercado", "")).strip()
        nom_low = nom_m.lower()
        eq_pick = str(p.get("Equipo", "")).strip().lower()

        es_under_visita = "visita" in nom_low or (ev_low and ev_low in nom_low) or (eq_pick and eq_pick == ev_low)
        es_under_local = "local" in nom_low or (el_low and el_low in nom_low) or (eq_pick and eq_pick == el_low)

        if es_under_visita:
            if _tiene_baja_defensiva(fuente_local):
                return (
                    True,
                    f"Riesgo cruzado en '{nom_m}': el equipo que debe defender ({equipo_local}) reporta bajas/dudas defensivas o de portería.",
                )
        elif es_under_local:
            if _tiene_baja_defensiva(fuente_visita):
                return (
                    True,
                    f"Riesgo cruzado en '{nom_m}': el equipo que debe defender ({equipo_visita}) reporta bajas/dudas defensivas o de portería.",
                )
        else:
            loc_afectado = _tiene_baja_defensiva(fuente_local)
            vis_afectado = _tiene_baja_defensiva(fuente_visita)
            if loc_afectado or vis_afectado:
                quienes = []
                if loc_afectado:
                    quienes.append(equipo_local)
                if vis_afectado:
                    quienes.append(equipo_visita)
                return (
                    True,
                    f"Riesgo cruzado en '{nom_m}' (total partido): bajas/dudas defensivas o de portería en {', '.join(quienes)}.",
                )

    return False, ""


def _evaluar_direccion_bajas_equipo(
    aprobados: List[Dict[str, Any]],
    eq_loc: str,
    eq_vis: str,
    b_loc: List[str],
    b_vis: List[str],
    ctx_usuario: str,
) -> Tuple[str, str]:
    """
    Evalúa si las bajas RELEVANTES contradicen la dirección de cada pick (sin leer auditoria_txt).
    Distingue bajas de impacto alto/acumuladas vs. rotación/duda aislada.
    Cubre: Over/Under de equipo, Total de partido, Ganador (ML) y Hándicap.
    """
    ctx_loc = _extraer_lineas_equipo(ctx_usuario, eq_loc)
    ctx_vis = _extraer_lineas_equipo(ctx_usuario, eq_vis)

    res_loc = _resumir_bajas_equipo(b_loc, ctx_loc)
    res_vis = _resumir_bajas_equipo(b_vis, ctx_vis)

    el_low = (eq_loc or "").strip().lower()
    ev_low = (eq_vis or "").strip().lower()

    for p in aprobados or []:
        nom_m = str(p.get("Mercado", "")).strip()
        nom_low = nom_m.lower()
        eq_pick = str(p.get("Equipo", "")).strip().lower()

        es_over = _es_mercado_over(nom_m)
        es_under = _es_mercado_under(nom_m)
        es_loc = "local" in nom_low or (el_low and el_low in nom_low) or (eq_pick and eq_pick == el_low)
        es_vis = "visita" in nom_low or (ev_low and ev_low in nom_low) or (eq_pick and eq_pick == ev_low)
        es_ml_o_hcp = (not es_over and not es_under) and (es_loc or es_vis)

        # 1. Total del partido (Over/Under): alerta solo si hay bajas de impacto ALTO o acumuladas (>=2 Out)
        if (es_over or es_under) and not es_loc and not es_vis:
            if res_loc["nivel"] == "alto" or res_vis["nivel"] == "alto":
                detalles = []
                if res_loc["nivel"] == "alto":
                    detalles.append(f"{eq_loc} (altas={res_loc['altas_out']}, out={res_loc['medias_out']})")
                if res_vis["nivel"] == "alto":
                    detalles.append(f"{eq_vis} (altas={res_vis['altas_out']}, out={res_vis['medias_out']})")
                return (
                    "RIESGO",
                    f"'{nom_m}' es total de partido y hay bajas relevantes en {', '.join(detalles)} (efecto neto incierto).",
                )
            continue

        # 2. Over de equipo propio: alerta solo si el PROPIO equipo tiene bajas relevantes
        if es_over and es_loc and res_loc["es_relevante"]:
            return (
                "RIESGO",
                f"'{nom_m}' es Over de {eq_loc} y reporta bajas propias de impacto ({res_loc['nivel']}).",
            )
        if es_over and es_vis and res_vis["es_relevante"]:
            return (
                "RIESGO",
                f"'{nom_m}' es Over de {eq_vis} y reporta bajas propias de impacto ({res_vis['nivel']}).",
            )

        # 3. Ganador (ML) o Hándicap: alerta solo si el equipo respaldado tiene bajas relevantes
        if es_ml_o_hcp and es_loc and res_loc["es_relevante"]:
            return (
                "RIESGO",
                f"'{nom_m}' respalda a {eq_loc} y reporta bajas propias de impacto ({res_loc['nivel']}).",
            )
        if es_ml_o_hcp and es_vis and res_vis["es_relevante"]:
            return (
                "RIESGO",
                f"'{nom_m}' respalda a {eq_vis} y reporta bajas propias de impacto ({res_vis['nivel']}).",
            )

    return "OK", ""


def _crear_sesion_robusta() -> requests.Session:
    s = requests.Session()
    reintentos = Retry(
        total=2,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=reintentos)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _cargar_env() -> Dict[str, str]:
    cfg = {}
    if ARCHIVO_ENV.exists():
        for linea in ARCHIVO_ENV.read_text(encoding="utf-8", errors="ignore").splitlines():
            linea = linea.strip()
            if linea and not linea.startswith("#") and "=" in linea:
                k, v = linea.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def _buscar_llave(cfg: Dict[str, str], palabras: List[str], prefijo: str = "") -> str:
    for k, v in cfg.items():
        if v and any(p in k.upper() for p in palabras):
            if not prefijo or v.startswith(prefijo):
                return v
    for k, v in os.environ.items():
        if v and any(p in k.upper() for p in palabras):
            if not prefijo or v.startswith(prefijo):
                return v
    return ""


def _obtener_modelo_groq_activo(sesion: requests.Session, groq_key: str) -> str:
    ahora = time.time()
    if _CACHE_MODELO_GROQ["modelo"] and (ahora - _CACHE_MODELO_GROQ["ts"] < 3600):
        return _CACHE_MODELO_GROQ["modelo"]
    try:
        r = sesion.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {groq_key}"},
            timeout=15,
        )
        if r.status_code == 200:
            modelos = [m.get("id", "") for m in r.json().get("data", [])]
            preferidos = [
                "openai/gpt-oss-120b",
                "qwen/qwen3-32b",
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
                "gemma2-9b-it",
            ]
            for p in preferidos:
                if p in modelos:
                    _CACHE_MODELO_GROQ["modelo"] = p
                    _CACHE_MODELO_GROQ["ts"] = ahora
                    return p
            for m in modelos:
                if not any(x in m for x in ["whisper", "guard", "tts", "safeguard"]):
                    _CACHE_MODELO_GROQ["modelo"] = m
                    _CACHE_MODELO_GROQ["ts"] = ahora
                    return m
    except Exception:
        pass
    return _CACHE_MODELO_GROQ["modelo"] or "llama-3.1-8b-instant"


def _llamar_groq(sesion: requests.Session, groq_key: str, prompt: str, temp: float = 0.2) -> Tuple[bool, str]:
    if len(prompt) > 6000:
        cfg_g = _cargar_env()
        g_key = _buscar_llave(cfg_g, ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
        if g_key:
            ok_g, txt_g = _llamar_gemini_gratis(sesion, g_key, prompt)
            if ok_g and txt_g:
                return True, txt_g

    modelo = _obtener_modelo_groq_activo(sesion, groq_key)
    ultimo_err = ""
    for intento in range(3):
        try:
            r = sesion.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": modelo,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temp,
                },
                timeout=15,
            )
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"].strip()
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                return True, f"[Modelo: {modelo}]\n{txt}"
            if r.status_code == 429 and intento < 2:
                time.sleep(3 * (intento + 1))
                continue
            ultimo_err = f"Error HTTP Groq ({r.status_code}) con {modelo}: {r.text[:160]}"
            break
        except Exception as e:
            ultimo_err = f"Error conexión Groq: {e}"
            if intento < 2:
                time.sleep(2)
    return False, ultimo_err


def _llamar_gemini_gratis(sesion, api_key: str, prompt: str) -> Tuple[bool, str]:
    if not api_key:
        return False, "Sin clave Gemini"
    ultimo_err = "Sin respuesta"
    for modelo in ["gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
        for intento in range(2):
            try:
                r = sesion.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                    timeout=15,
                )
                if r.status_code == 200:
                    return True, r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if r.status_code == 429 and intento == 0:
                    time.sleep(4)
                    continue
                ultimo_err = f"HTTP {r.status_code} ({modelo}): {r.text[:140]}"
                break
            except Exception as e:
                ultimo_err = f"{modelo}: {e}"
                break
    return False, ultimo_err


def _extraer_cuotas_ocr_respaldo(
    ruta_imagen: str,
    equipo_local: str = "",
    equipo_visita: str = ""
) -> Tuple[Dict[str, float], Dict[str, str], str]:
    ocr = RapidOCR()
    resultado, _ = ocr(ruta_imagen)
    if not resultado:
        return {}, {}, "Sin texto detectado en la captura."

    items = []
    for box, texto, conf in resultado:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({
            "texto": str(texto).strip(),
            "x_min": min(xs),
            "x_max": max(xs),
            "y_mid": sum(ys) / 4.0,
        })

    items.sort(key=lambda i: (round(i["y_mid"] / 18.0), i["x_min"]))

    filas: List[List[Dict[str, Any]]] = []
    for it in items:
        if not filas:
            filas.append([it])
            continue
        y_ref = sum(x["y_mid"] for x in filas[-1]) / len(filas[-1])
        if abs(it["y_mid"] - y_ref) <= 22.0:
            filas[-1].append(it)
        else:
            filas.append([it])

    for f in filas:
        f.sort(key=lambda x: x["x_min"])

    cuotas: Dict[str, float] = {}
    movimientos: Dict[str, str] = {}
    seccion = "RESULTADO"
    lineas_debug = []

    def _nums_fila(f: List[Dict[str, Any]]) -> List[float]:
        nums = []
        for token in f:
            for m in re.findall(r"\b\d{1,2}[.,]\d{2}\b", token["texto"]):
                val = float(m.replace(",", "."))
                if 1.05 <= val <= 35.0:
                    nums.append(val)
        return nums

    for f in filas:
        txt_fila = " ".join(x["texto"] for x in f)
        txt_low = txt_fila.lower()
        lineas_debug.append(txt_fila)

        if "resultado final" in txt_low or "1x2" in txt_low:
            seccion = "RESULTADO"
            continue
        if "total de goles" in txt_low or "total goles" in txt_low:
            seccion = "GOLES"
            continue
        if "doble oportunidad" in txt_low:
            seccion = "DOBLE"
            continue
        if "ambos equipos" in txt_low or "ambos marcan" in txt_low or "marcarán" in txt_low or "marcaran" in txt_low:
            seccion = "AMBOS"
            continue
        if "resultado correcto" in txt_low or "hándicap" in txt_low or "handicap" in txt_low:
            seccion = "OTROS"
            continue

        nums = _nums_fila(f)
        if not nums:
            continue

        if seccion == "RESULTADO" and len(nums) >= 3:
            cuotas["Local (1)"] = nums[0]
            cuotas["Empate (X)"] = nums[1]
            cuotas["Visita (2)"] = nums[-1]
            if len(nums) >= 4:
                movimientos["Visita (2)"] = f"Bajó cuota ({nums[-2]} -> {nums[-1]})"

        elif seccion == "GOLES":
            for linea in ["1.5", "2.5", "3.5"]:
                if linea in txt_low:
                    c_validas = [n for n in nums if abs(n - float(linea)) > 0.01]
                    if len(c_validas) >= 2:
                        cuotas[f"Over {linea} Goles"] = c_validas[0]
                        cuotas[f"Under {linea} Goles"] = c_validas[1]
                    elif len(c_validas) == 1:
                        if "más" in txt_low or "mas" in txt_low or "over" in txt_low:
                            cuotas[f"Over {linea} Goles"] = c_validas[0]
                        elif "menos" in txt_low or "under" in txt_low:
                            cuotas[f"Under {linea} Goles"] = c_validas[0]

        elif seccion == "DOBLE":
            if re.search(r"(^|\s)[1il]x(\s|\d|$)", txt_low):
                cuotas["1X (Local o Empate)"] = nums[-1]
            elif re.search(r"(^|\s)[1il]2(\s|\d|$)", txt_low):
                cuotas["12 (Cualquiera Gana)"] = nums[-1]
            elif re.search(r"(^|\s)x2(\s|\d|$)", txt_low):
                cuotas["X2 (Visita o Empate)"] = nums[-1]

        elif seccion == "AMBOS":
            if len(nums) >= 2:
                cuotas["Ambos Marcan (SI)"] = nums[0]
                cuotas["Ambos Marcan (NO)"] = nums[-1]
            elif len(nums) == 1:
                if "sí" in txt_low or "si" in txt_low:
                    cuotas["Ambos Marcan (SI)"] = nums[0]
                elif "no" in txt_low:
                    cuotas["Ambos Marcan (NO)"] = nums[0]

    texto_completo = " ".join(lineas_debug).lower()
    if any(k in texto_completo for k in ["prórroga", "prorroga", "puntos", "210.5", "215.5", "220.5", "225.5", "230.5", "235.5"]):
        for f in filas:
            t_f = " ".join(x["texto"] for x in f)
            t_l = t_f.lower()
            nums_f = _nums_fila(f)
            if not nums_f:
                continue
            if ("ganador" in t_l or "prórroga" in t_l or "prorroga" in t_l) and len(nums_f) >= 2:
                cuotas["Ganador Local (incl. Prórroga)"] = nums_f[0]
                cuotas["Ganador Visita (incl. Prórroga)"] = nums_f[-1]
            m_tot = re.search(r"\b(2[0-5]\d\.[50]|1[89]\d\.[50])\b", t_l)
            if m_tot:
                linea_pts = m_tot.group(1)
                c_v = [n for n in nums_f if abs(n - float(linea_pts)) > 0.05]
                if len(c_v) >= 2:
                    cuotas[f"Total Más de {linea_pts} Pts"] = c_v[0]
                    cuotas[f"Total Menos de {linea_pts} Pts"] = c_v[1]
            m_hc = re.search(r"([+-]\d{1,2}\.5)", t_l)
            if m_hc and len(nums_f) >= 1:
                hc = m_hc.group(1)
                if "Ganador Local (incl. Prórroga)" in cuotas and f"Hándicap Local ({hc})" not in cuotas:
                    cuotas[f"Hándicap Local ({hc})"] = nums_f[-1]

    return cuotas, movimientos, "\n".join(lineas_debug)


def _sanitizar_texto_veredicto(texto: str, max_picks: int = 1) -> str:
    """Corrige 'Problema:' -> 'Probabilidad:' y limita a max_picks únicamente dentro del bloque de opciones aprobadas."""
    if not texto:
        return texto

    texto = re.sub(r"(\*{0,2})\b[Pp]roblema\b(\*{0,2})(\s*:?)", r"\1Probabilidad\2\3", texto)
    texto = re.sub(r"(\*{0,2})\b[Pp]rob\.?\b(\*{0,2})\s*:", r"\1Probabilidad\2:", texto)

    lineas = texto.splitlines()
    filtradas: List[str] = []
    en_bloque_opciones = False

    for ln in lineas:
        ln_up = ln.strip().upper()
        if "OPCIONES DE APUESTA APROBADAS" in ln_up:
            en_bloque_opciones = True
            filtradas.append(ln)
            continue
        if any(sec in ln_up for sec in ("LECTURA CONTEXTUAL", "CONFIANZA Y RIESGO", "OPERACIÓN BLOQUEADA", "OPERACION BLOQUEADA")):
            en_bloque_opciones = False

        if en_bloque_opciones:
            m_num = re.match(r"^\s*(\d+)\.\s+", ln)
            if m_num and int(m_num.group(1)) > max_picks:
                continue

        filtradas.append(ln)

    return "\n".join(filtradas).strip()


def _normalizar_familia_freno(mercado: str) -> str:
    """Agrupa mercados en familias independientes: 'GOLES' vs 'RESULTADO' usando límites de palabra."""
    m = (mercado or "").strip().lower()
    m_sin_acento = (
        m.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace(",", ".")
    )
    if re.search(r"\b(total|over|under|mas\s+de|menos\s+de|pts|goles|ambos|btts)\b", m_sin_acento):
        return "GOLES"
    if (
        re.search(r"\b(handicap|spread|doble\s+oportunidad|1x|x2|12|sin\s+empate|dnb|draw\s+no\s+bet|ganador|moneyline|1x2|ml)\b", m_sin_acento)
        or any(k in m_sin_acento for k in ("local (1)", "visita (2)", "empate (x)"))
    ):
        return "RESULTADO"
    return re.sub(r"\s+", " ", re.sub(r"[+-]?\d+(?:\.\d+)?", "#", m_sin_acento)).strip().upper()


def _extraer_numero_freno(data: Dict[str, Any], claves: List[str], default: float = 0.0) -> float:
    for clave in claves:
        if clave in data and data[clave] is not None:
            try:
                return float(str(data[clave]).replace(",", "."))
            except (TypeError, ValueError):
                continue
    return default


def mapear_picks_a_frenos(picks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Adapta las claves reales de la tabla/dict al formato esperado por filtrar_picks_seguros."""
    normalizados: List[Dict[str, Any]] = []
    for p in picks or []:
        if not isinstance(p, dict):
            continue
        prob_raw = _extraer_numero_freno(p, ["Prob_Modelo_%", "prob_modelo_%", "prob_modelo", "prob"], 0.0)
        ev_raw = _extraer_numero_freno(p, ["EV_%", "ev_%", "ev"], 0.0)
        cuota_val = _extraer_numero_freno(p, ["Cuota_BetPlay", "Cuota", "cuota", "odd"], 0.0)

        prob_dec = prob_raw / 100.0 if prob_raw > 1.0 else prob_raw
        ev_dec = ev_raw / 100.0

        equipo_txt = str(p.get("Equipo") or p.get("equipo") or "").strip()
        mercado_txt = str(p.get("Mercado") or p.get("mercado") or "").strip()

        normalizados.append({
            **p,
            "equipo": equipo_txt,
            "mercado_raw": mercado_txt,
            "mercado": _normalizar_familia_freno(mercado_txt),
            "cuota": cuota_val,
            "prob_modelo": prob_dec,
            "ev": ev_dec,
        })
    return normalizados


def filtrar_picks_seguros(
    picks: List[Dict[str, Any]],
    max_picks: int = 1,
    max_divergencia: float = 0.25,
    max_ev: float = 0.18,
    permitir_misma_familia: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Aplica frenos de seguridad AXIOM v2.2 sobre candidatos:
      1) Divergencia máxima |prob_modelo - (1/cuota)| <= max_divergencia.
      2) Tope de EV <= max_ev; si supera el tope, pasa a 'sospechosos'.
      3) Independencia de familia de mercado a nivel de partido ('GOLES' vs 'RESULTADO').
      4) Límite de picks por partido según modo activo.
    """
    aprobados: List[Dict[str, Any]] = []
    bloqueados: List[Dict[str, Any]] = []
    sospechosos: List[Dict[str, Any]] = []
    familias_vistas = set()

    for pick in mapear_picks_a_frenos(picks):
        familia = pick["mercado"].upper()
        cuota = pick["cuota"]
        prob = pick["prob_modelo"]
        ev_eval = pick["ev"]

        if cuota > 1.0:
            prob_implicita = 1.0 / cuota
            divergencia = abs(prob - prob_implicita)
            if divergencia > max_divergencia:
                bloqueados.append({
                    **pick,
                    "motivo": f"BLOQUEADO_DIVERGENCIA ({divergencia * 100:.1f} pts > {max_divergencia * 100:.1f} pts)",
                })
                continue

        if ev_eval > max_ev:
            sospechosos.append({
                **pick,
                "motivo": f"SOSPECHOSO_EV ({ev_eval * 100:.1f}% > {max_ev * 100:.1f}%)",
            })
            continue

        if (not permitir_misma_familia) and familia and familia in familias_vistas:
            bloqueados.append({
                **pick,
                "motivo": f"MISMA_FAMILIA_PARTIDO ({familia})",
            })
            continue

        if len(aprobados) >= max_picks:
            bloqueados.append({
                **pick,
                "motivo": f"LIMITE_MAX_PICKS ({max_picks})",
            })
            continue

        if familia:
            familias_vistas.add(familia)
        aprobados.append(pick)

    return {
        "aprobados": aprobados,
        "sospechosos": sospechosos,
        "bloqueados": bloqueados,
    }


def _inferir_equipo_pick(nombre_mercado: str, eq_loc: str, eq_vis: str) -> str:
    nl = (nombre_mercado or "").lower()
    el = (eq_loc or "").strip()
    ev = (eq_vis or "").strip()
    if el and el.lower() in nl:
        return el
    if ev and ev.lower() in nl:
        return ev
    toks_l = [w for w in re.sub(r"[^a-zA-Z0-9\s]", " ", el).lower().split() if len(w) >= 4]
    toks_v = [w for w in re.sub(r"[^a-zA-Z0-9\s]", " ", ev).lower().split() if len(w) >= 4]
    if any(t in nl for t in toks_l):
        return el
    if any(t in nl for t in toks_v):
        return ev
    if any(k in nl for k in ("más de", "mas de", "menos de", "total", "ambos")):
        return "PARTIDO"
    return ""


def consultar_consejo_ia(
    competicion: str,
    equipo_local: str,
    equipo_visita: str,
    meta: Dict[str, Any],
    inteligencia: Dict[str, Any],
    tabla_mercados: List[Dict[str, Any]],
    contexto_usuario: str = "",
    regla_disciplina: str = REGLA_AUDITORIA_DISCIPLINA,
    modo_perfil: str = "Bitácora (BetPlay)",
) -> Tuple[str, str]:
    cfg = _cargar_env()
    groq_key = _buscar_llave(cfg, ["GROQ"], "gsk_") or _buscar_llave(cfg, ["GROQ"])
    gemini_key = _buscar_llave(cfg, ["GEMINI", "GOOGLE"], "AIza") or _buscar_llave(cfg, ["GEMINI", "GOOGLE"])
    sesion = _crear_sesion_robusta()

    es_nba = _es_deporte_nba(competicion)
    es_b2i = "AXIOM_Quant" in str(modo_perfil)

    if es_b2i:
        prob_minima = 62.5
        cuota_min = 1.65
        cuota_max = 999.0
        ev_minimo = 3.0
        ev_maximo = 0.16
        div_maxima = 0.20
        max_picks_deporte = 2 if es_nba else 1
        permitir_misma_familia = False
        regla_activa = (
            f"MODO ACTIVO: {modo_perfil}. "
            "En Baloncesto (NBA) NO existe empate (X) ni doble oportunidad (1X, X2, 12); prohibido evaluarlos o mencionarlos. "
            f"Aprueba MÁXIMO {max_picks_deporte} PICK(S) INDEPENDIENTE(S) por partido "
            "(1 por familia de mercado: ej. Resultado/Hándicap + Total de puntos) "
            "si cumple Probabilidad >= 62.5%, Cuota >= 1.65, 3.0% <= EV <= 16.0% y Divergencia <= 20 pts. "
            "Si ninguna cumple, dicta NO OPERAR. No inventes bajas, lesiones ni noticias no verificadas."
        )
    else:
        prob_minima = 66.5 if es_nba else 65.0
        cuota_min = 1.45 if es_nba else 1.50
        cuota_max = 1.64 if es_nba else 999.0
        ev_minimo = 0.0
        ev_maximo = 0.18
        div_maxima = 0.25
        max_picks_deporte = 1
        permitir_misma_familia = False
        regla_activa = regla_disciplina

    bajas_loc = inteligencia.get("local", {}).get("bajas", []) or []
    bajas_vis = inteligencia.get("visita", {}).get("bajas", []) or []

    bajas_loc_txt = (
        ", ".join(bajas_loc)
        if bajas_loc
        else "SIN PARTE OFICIAL PUBLICADO (NO asumir que la plantilla está al 100%; incertidumbre de plantilla)"
    )
    bajas_vis_txt = (
        ", ".join(bajas_vis)
        if bajas_vis
        else "SIN PARTE OFICIAL PUBLICADO (NO asumir que la plantilla está al 100%; incertidumbre de plantilla)"
    )

    candidatos_brutos: List[Dict[str, Any]] = []
    mercados_descartados: List[str] = []

    for m in tabla_mercados:
        c_bp = m.get("Cuota_BetPlay")
        prob_m = m.get("Prob_Modelo_%")
        ev_m = m.get("EV_%")
        nom_m = str(m.get("Mercado", ""))

        if isinstance(c_bp, (int, float)) and isinstance(prob_m, (int, float)) and isinstance(ev_m, (int, float)):
            linea_m = f"- {nom_m}: Probabilidad={prob_m}% | CuotaBetPlay={c_bp} | CuotaJusta={m.get('Cuota_Justa')} | EV={ev_m}% | Mov={m.get('Señal_Mercado')}"
            es_over_nba_alto = (not es_b2i) and es_nba and _es_mercado_over(nom_m) and c_bp >= 1.65
            cuota_ok = (cuota_min <= c_bp <= cuota_max) and not es_over_nba_alto
            ev_ok = (ev_m >= ev_minimo) if es_b2i else (ev_m > 0.0)

            if cuota_ok and prob_m >= prob_minima and ev_ok:
                eq_pick = str(m.get("Equipo") or "").strip() or _inferir_equipo_pick(nom_m, equipo_local, equipo_visita)
                candidatos_brutos.append({
                    **m,
                    "Equipo": eq_pick,
                    "Mercado": nom_m,
                    "Cuota_BetPlay": float(c_bp),
                    "Prob_Modelo_%": float(prob_m),
                    "EV_%": float(ev_m),
                    "_linea_base": linea_m,
                })
            else:
                razones = []
                if prob_m < prob_minima:
                    razones.append(f"Probabilidad {prob_m}% < {prob_minima}%")
                if c_bp < cuota_min:
                    razones.append(f"Cuota {c_bp} < {cuota_min:.2f}")
                if c_bp > cuota_max:
                    razones.append(f"Cuota {c_bp} > {cuota_max:.2f} (techo NBA Bitácora)")
                if es_over_nba_alto:
                    razones.append("Bloqueo NBA Over alto (cuota >= 1.65)")
                if not ev_ok:
                    razones.append(f"EV {ev_m}% no cumple mínimo ({ev_minimo}%)")
                mercados_descartados.append(f"{linea_m} [DESCARTADO: {', '.join(razones)}]")

    candidatos_brutos.sort(
        key=lambda x: (float(x.get("Prob_Modelo_%", 0.0)), float(x.get("EV_%", 0.0))),
        reverse=True,
    )
    res_frenos = filtrar_picks_seguros(
        candidatos_brutos,
        max_picks=max_picks_deporte,
        max_divergencia=div_maxima,
        max_ev=ev_maximo,
        permitir_misma_familia=permitir_misma_familia,
    )

    for b in res_frenos["bloqueados"]:
        mercados_descartados.append(f"{b.get('_linea_base', b.get('Mercado', ''))} [DESCARTADO: {b.get('motivo', 'BLOQUEADO')}]")
    for s in res_frenos["sospechosos"]:
        mercados_descartados.append(f"{s.get('_linea_base', s.get('Mercado', ''))} [RETENIDO EN REVISIÓN: {s.get('motivo', 'SOSPECHOSO_EV')}]")

    mercados_unicos: List[str] = []
    for ap in res_frenos["aprobados"]:
        ev_v = float(ap.get("EV_%", 0.0))
        tag_val = "VENTAJA SÓLIDA" if ev_v >= 5.0 else "VENTAJA MARGINAL (Stake bajo)"
        linea_ap = ap.get("_linea_base") or (
            f"- {ap['Mercado']}: Probabilidad={ap['Prob_Modelo_%']}% | CuotaBetPlay={ap['Cuota_BetPlay']} | "
            f"CuotaJusta={ap.get('Cuota_Justa')} | EV={ap['EV_%']}% | Mov={ap.get('Señal_Mercado')}"
        )
        mercados_unicos.append(f"{linea_ap} | Familia={ap.get('mercado', '')} | Clasificación={tag_val}")

    meta_limpia = dict(meta or {})
    rango_txt = f"Cuota {cuota_min:.2f}-{cuota_max:.2f} (sin Over >= 1.65)" if (es_nba and not es_b2i) else f"Cuota >= {cuota_min:.2f}"
    op_ev = ">=" if es_b2i else ">"
    regla_fam_txt = " e independencia de familia"
    resumen_validos = (
        "\n".join(mercados_unicos)
        if mercados_unicos
        else (
            f"NINGUNO (Ningún mercado superó simultáneamente Probabilidad >= {prob_minima}%, "
            f"{rango_txt}, {ev_minimo}% {op_ev} EV <= {ev_maximo * 100:.1f}%, "
            f"Divergencia <= {div_maxima * 100:.1f} pts{regla_fam_txt})"
        )
    )

    toks_loc = [w.lower() for w in re.sub(r"[^a-zA-Z0-9\s]", " ", equipo_local).split() if len(w) >= 4 and w.lower() not in {"club", "real", "city", "deportivo", "atletico"}]
    toks_vis = [w.lower() for w in re.sub(r"[^a-zA-Z0-9\s]", " ", equipo_visita).split() if len(w) >= 4 and w.lower() not in {"club", "real", "city", "deportivo", "atletico"}]
    titulares_filtrados = [
        tit for tit in (inteligencia.get("titulares_previa") or [])
        if any(tk in tit.lower() for tk in (toks_loc + toks_vis))
    ]

    expediente = f"""
REGLA DE DISCIPLINA OPERATIVA VIGENTE (AXIOM v2.2 - {modo_perfil}):
{regla_activa}

PARTIDO: {equipo_local} vs {equipo_visita} ({competicion})
INSTANCIA / TIPO DE PARTIDO: {inteligencia.get('tipo_partido')} | Sede: {inteligencia.get('sede')}
ÚLTIMOS 5 {equipo_local}: {', '.join(inteligencia.get('local', {}).get('ultimos_5', [])) or 'Sin datos'}
ÚLTIMOS 5 {equipo_visita}: {', '.join(inteligencia.get('visita', {}).get('ultimos_5', [])) or 'Sin datos'}
BAJAS {equipo_local}: {bajas_loc_txt}
BAJAS {equipo_visita}: {bajas_vis_txt}
TITULARES / NOTICIAS PREVIAS (PRENSA OFICIAL <40H): {' | '.join(titulares_filtrados) or 'Sin titulares verificados para estos equipos'}
NOTA TÁCTICA DEL OPERADOR: {contexto_usuario or 'Ninguna'}
PARÁMETROS SIMULACIÓN: {json.dumps(meta_limpia, ensure_ascii=False)}
RESUMEN AUDITORÍA CUANTITATIVA: {len(tabla_mercados)} mercados analizados | {len(mercados_unicos)} seleccionados (máx {max_picks_deporte}) | {len(mercados_descartados)} descartados/retenidos.

MERCADOS APROBADOS POR FILTRO DURO (MÁXIMO {max_picks_deporte} OPCIÓN/ES) - COPIA TEXTUALMENTE EL NOMBRE Y CIFRAS:
{resumen_validos}
"""

    prompt_auditor = (
        f"Eres el Auditor Contextual y Táctico (Primera Línea) para {equipo_local} vs {equipo_visita}. "
        f"Cumple estrictamente la REGLA DE DISCIPLINA OPERATIVA VIGENTE ({regla_activa}). "
        "PROHIBIDO inventar nombres de jugadores o datos que no estén escritos textualmente en el expediente. "
        "PROHIBIDO asignar jugadores de otros equipos o de otras ligas a los equipos de este partido. "
        "Si el mercado aprobado es 'Under / Menos de' de un equipo, DEBES revisar obligatoriamente si el EQUIPO RIVAL tiene bajas defensivas o de portería; si las tiene, dicta obligatoriamente DESACUERDO. "
        "Si BAJAS indica 'SIN PARTE OFICIAL PUBLICADO', está PROHIBIDO afirmar que ambos equipos están al 100% o sin bajas; trátalo como incertidumbre de plantilla que exige verificación manual antes de apostar. "
        f"Evalúa el contexto real frente a los 'MERCADOS APROBADOS POR FILTRO DURO (MÁXIMO {max_picks_deporte} OPCIÓN/ES)'. "
        "En máximo 4 líneas directas, evalúa el contexto y al final escribe obligatoriamente en una línea aparte UNO de estos 3 dictámenes exactos:\n"
        "- 'DICTAMEN_CONTEXTO: RESPALDA' -> Si el contexto confirma o no invalida las líneas aprobadas.\n"
        "- 'DICTAMEN_CONTEXTO: RESPALDA CON RIESGO' -> Si existe riesgo moderado (baja de jugador clave que exige stake bajo o cautela en alguno de los mercados, pero hay opciones viables).\n"
        "- 'DICTAMEN_CONTEXTO: DESACUERDO' -> Si hay riesgo cruzado defensivo en un Under, alineación suplente masiva, localía invertida o contradicción táctica total.\n\n"
        + expediente
    )

    prompt_juez = (
        "Eres el Juez Cuantitativo y Táctico final. REGLAS INQUEBRANTABLES:\n"
        f"0) {regla_activa}\n"
        "1) PROHIBIDO recomendar porcentajes de bankroll o Kelly.\n"
        "2) PROHIBIDO inventar nombres de jugadores, alineaciones o estadísticas que no aparezcan textualmente en el expediente.\n"
        f"3) ÚNICAMENTE puedes incluir los mercados que figuren en 'MERCADOS APROBADOS POR FILTRO DURO (MÁXIMO {max_picks_deporte} OPCIÓN/ES)' (nunca más de {max_picks_deporte}).\n"
        "4) Escribe la palabra completa 'Probabilidad:' (NUNCA abrevies como 'Prob' ni escribas 'Problema').\n"
        "5) Si la lista aprobada dice NINGUNO, tu única salida en el bloque 1 es: NO OPERAR.\n"
        "6) Si el Auditor exige priorizar mercados totales/no afectados ante una baja clave, NO apruebes hándicaps ni ganadores directamente afectados por esa baja.\n"
        "7) Si BAJAS indica 'SIN PARTE OFICIAL PUBLICADO', no afirmes que las alineaciones están al 100%; aclara que no hay parte oficial publicado y fija Confianza máxima: Media.\n\n"
        "Redacta el veredicto con una estructura visual limpia, directa y fácil de leer, exactamente con estos 3 bloques:\n\n"
        "✅ OPCIONES DE APUESTA APROBADAS\n"
        f"Lista numerada (máximo {max_picks_deporte} ítem/s) usando este formato exacto por línea:\n"
        "1. **[Nombre Exacto del Mercado]** | Cuota BetPlay: **[X.XX]** (Justa: [X.XX]) | Probabilidad: **[XX.X%]** | EV: **[+X.XX%]**\n\n"
        "📊 LECTURA CONTEXTUAL Y DE MERCADO\n"
        "- Máximo 3 viñetas cortas y concretas explicando cómo la instancia, bajas confirmadas o movimiento de cuota respaldan o condicionan estas entradas.\n\n"
        "⚠️ CONFIANZA Y RIESGO PRINCIPAL\n"
        "- **Confianza:** Alta / Media / Baja\n"
        "- **Riesgo principal:** Una sola frase concreta.\n\n"
        + expediente
    )

    auditoria_txt = "No se encontró llave GROQ en .env."
    if groq_key:
        _, auditoria_txt = _llamar_groq(sesion, groq_key, prompt_auditor, temp=0.1)

    lineas_dictamen = [
        ln.strip().upper()
        for ln in auditoria_txt.splitlines()
        if ln.strip().upper().startswith("DICTAMEN_CONTEXTO:")
    ]
    desacuerdo_ia = bool(lineas_dictamen and lineas_dictamen[-1].startswith("DICTAMEN_CONTEXTO: DESACUERDO"))

    # --- CANDADO DURO DE RIESGO CRUZADO POR EQUIPO (FUSIÓN REAL ALEIA <-> AXIOM) ---
    riesgo_cruzado_under, motivo_cruzado = _evaluar_riesgo_cruzado_under(
        aprobados=res_frenos["aprobados"],
        equipo_local=equipo_local,
        equipo_visita=equipo_visita,
        bajas_loc=bajas_loc,
        bajas_vis=bajas_vis,
        contexto_usuario=contexto_usuario,
    )
    if riesgo_cruzado_under:
        desacuerdo_ia = True
        lineas_dictamen.append("DICTAMEN_CONTEXTO: DESACUERDO")
        auditoria_txt += f"\n[CANDADO PYTHON - FUSIÓN REAL]: Escalado a DESACUERDO -> {motivo_cruzado}"

    # --- SEGUNDO CANDADO: BAJAS POR EQUIPO, IMPACTO Y DIRECCIÓN (SIN auditoria_txt) ---
    if not desacuerdo_ia:
        estado_dir, motivo_dir = _evaluar_direccion_bajas_equipo(
            aprobados=res_frenos["aprobados"],
            eq_loc=equipo_local,
            eq_vis=equipo_visita,
            b_loc=bajas_loc,
            b_vis=bajas_vis,
            ctx_usuario=contexto_usuario,
        )
        if estado_dir == "RIESGO" and not any("RESPALDA CON RIESGO" in d for d in lineas_dictamen):
            lineas_dictamen.append("DICTAMEN_CONTEXTO: RESPALDA CON RIESGO")
            auditoria_txt += f"\n[CANDADO PYTHON - DIRECCIÓN]: Escalado a RESPALDA CON RIESGO -> {motivo_dir}"

    con_riesgo_ia = bool(lineas_dictamen and "RESPALDA CON RIESGO" in lineas_dictamen[-1])

    if desacuerdo_ia or not mercados_unicos:
        motivo_bloqueo = (
            f"Desacuerdo interno entre Auditor Contextual (Aleia) y Modelo Cuantitativo (AXIOM): {motivo_cruzado}"
            if riesgo_cruzado_under else
            (
                "Desacuerdo interno entre Auditor Contextual y Modelo Cuantitativo (las bajas o el contexto contradicen la línea aprobada)."
                if desacuerdo_ia else
                (
                    f"Ningún mercado superó simultáneamente Probabilidad >= {prob_minima}%, "
                    f"{rango_txt}, {ev_minimo}% {op_ev} EV <= {ev_maximo * 100:.1f}%, "
                    f"Divergencia <= {div_maxima * 100:.1f} pts{regla_fam_txt}."
                )
            )
        )
        veredicto_txt = (
            "⛔ OPERACIÓN BLOQUEADA POR CANDADO DE CONSENSO\n"
            "**NO OPERAR**\n\n"
            "📊 LECTURA CONTEXTUAL Y DE MERCADO\n"
            f"- {motivo_bloqueo}\n\n"
            "⚠️ CONFIANZA Y RIESGO PRINCIPAL\n"
            "- **Confianza:** Nula (Operación bloqueada por candado de consenso)\n"
            "- **Riesgo principal:** Entrar sin alineación entre datos estadísticos y contexto táctico."
        )
        return (
            _sanitizar_texto_veredicto(auditoria_txt, max_picks=max_picks_deporte),
            _sanitizar_texto_veredicto(veredicto_txt, max_picks=max_picks_deporte),
        )

    regla_stake = (
        "\nREGLA OBLIGATORIA DE RIESGO: El Auditor marcó 'RESPALDA CON RIESGO'. "
        "DEBE indicar explícitamente en la jugada aprobada: 'Stake bajo / mínimo' y fijar 'Confianza: Media' como máximo (PROHIBIDO recomendar stake alto o confianza Alta)."
        if con_riesgo_ia else ""
    )
    prompt_juez_con_consenso = (
        prompt_juez
        + f"\nDICTAMEN AUDITORÍA PRIMERA LÍNEA (YA VERIFICADO):\n{auditoria_txt}\n"
        + regla_stake
    )
    veredicto_txt = "No se encontró llave de IA en .env."
    ok_gem = False
    if gemini_key:
        time.sleep(1.5)
        ok_gem, veredicto_txt = _llamar_gemini_gratis(sesion, gemini_key, prompt_juez_con_consenso)

    if not ok_gem and groq_key:
        ok_jg, veredicto_groq = _llamar_groq(sesion, groq_key, prompt_juez_con_consenso, temp=0.1)
        if ok_jg:
            veredicto_txt = veredicto_groq

    return (
        _sanitizar_texto_veredicto(auditoria_txt, max_picks=max_picks_deporte),
        _sanitizar_texto_veredicto(veredicto_txt, max_picks=max_picks_deporte),
    )


def enviar_alerta_telegram(mensaje: str) -> Tuple[bool, str]:
    mensaje = re.sub(r"\[Modelo:[^\]]+\]\s*", "", mensaje)
    mensaje = mensaje.replace("**", "").replace("### ", "").replace("## ", "")
    mensaje = re.sub(r"\n{3,}", "\n\n", mensaje).strip()

    if "Error HTTP" in mensaje or "Error conexión" in mensaje or "No se pudo conectar" in mensaje:
        return False, "Envío bloqueado: hubo un error de API, no se envió basura a Telegram."

    cfg = _cargar_env()
    token = _buscar_llave(cfg, ["TELEGRAM_BOT", "BOT_TOKEN", "TELEGRAM_TOKEN"])
    chat_id = _buscar_llave(cfg, ["TELEGRAM_CHAT", "CHAT_ID"])
    if not token or not chat_id:
        return False, "Faltan credenciales de Telegram en .env"

    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": mensaje},
            timeout=12,
        )
        if r.status_code == 200:
            return True, "Enviado correctamente a Telegram."
        return False, f"Error Telegram ({r.status_code}): {r.text}"
    except Exception as e:
        return False, f"Excepción Telegram: {e}"


def _subir_archivo_gemini(sesion: requests.Session, api_key: str, ruta_archivo: str, mime: str) -> str:
    """Sube un video o imagen completo a la File API multimodal nativa de Gemini."""
    data = pathlib.Path(ruta_archivo).read_bytes()
    headers_init = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(data)),
        "X-Goog-Upload-Header-Content-Type": mime,
        "Content-Type": "application/json",
    }
    r_init = sesion.post(
        f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={api_key}",
        headers=headers_init,
        json={"file": {"display_name": pathlib.Path(ruta_archivo).name}},
        timeout=30,
    )
    if r_init.status_code != 200:
        return ""
    upload_url = r_init.headers.get("X-Goog-Upload-URL", "")
    if not upload_url:
        return ""
    r_up = sesion.post(
        upload_url,
        headers={
            "Content-Length": str(len(data)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        data=data,
        timeout=120,
    )
    if r_up.status_code != 200:
        return ""
    info = r_up.json().get("file", {})
    file_uri = info.get("uri", "")
    file_name = info.get("name", "")
    if not file_uri or not file_name:
        return ""
    for _ in range(30):
        time.sleep(1.5)
        r_st = sesion.get(
            f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={api_key}",
            timeout=15,
        )
        if r_st.status_code == 200:
            st_val = r_st.json().get("state", "")
            if st_val == "ACTIVE":
                return file_uri
            if st_val == "FAILED":
                return ""
    return ""


def _normalizar_claves_betplay(cuotas_raw: Dict[str, float], eq_loc: str = "", eq_vis: str = "") -> Dict[str, float]:
    """Conserva el 100% de mercados extraídos limpiando solo espacios o signos duplicados."""
    out: Dict[str, float] = {}
    for k, v in cuotas_raw.items():
        try:
            val = float(str(v).replace(",", "."))
        except Exception:
            continue
        if not (1.02 <= val <= 50.0):
            continue
        clave = re.sub(r"\s+", " ", str(k).strip())
        if not clave:
            continue
        out[clave] = round(val, 2)
    return out


def extraer_cuotas_imagen_local(
    ruta_imagen: str,
    equipo_local: str = "",
    equipo_visita: str = "",
) -> Tuple[Dict[str, float], Dict[str, str], str]:
    """
    Extractor multimodal nativo de Google Gemini (gemini-flash-latest).
    Procesa el video completo o la imagen en alta resolucion sin recortar fotogramas ni usar OCR local.
    """
    cfg = _cargar_env()
    gemini_key = _buscar_llave(cfg, ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
    if not gemini_key:
        return {}, {}, "ERROR: No se encontro GEMINI_API_KEY en el archivo .env"

    ruta = str(ruta_imagen or "").strip()
    if not ruta or not pathlib.Path(ruta).exists():
        return {}, {}, f"ERROR: Archivo no encontrado: {ruta}"

    ext = pathlib.Path(ruta).suffix.lower()
    es_video = ext in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    mime_map = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
        ".m4v": "video/mp4",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    mime = mime_map.get(ext, "video/mp4" if es_video else "image/png")

    loc_txt = equipo_local or "Equipo Local"
    vis_txt = equipo_visita or "Equipo Visitante"

    prompt_gemini = (
        f"Eres un extractor experto de cuotas deportivas de BetPlay. Partido: {loc_txt} vs {vis_txt}.\n"
        "Analiza TODO el contenido visual de principio a fin (cada segundo del desplazamiento del video o toda la imagen) "
        "y extrae ABSOLUTAMENTE TODOS los mercados y cuotas visibles, sin omitir ni resumir ninguna linea.\n\n"
        "REGLAS ESTRICTAS DE NOMENCLATURA (usa exactamente estos formatos):\n"
        "- FUTBOL 1X2: 'Local (1)', 'Empate (X)', 'Visita (2)'\n"
        "- FUTBOL Doble Oportunidad: 'Doble Oportunidad 1X', 'Doble Oportunidad 12', 'Doble Oportunidad X2'\n"
        "- FUTBOL Ambos Marcan: 'Ambos Equipos Marcarán Sí', 'Ambos Equipos Marcarán No'\n"
        "- FUTBOL Apuesta Sin Empate: 'Apuesta sin empate <NombreEquipo>'\n"
        "- FUTBOL Totales Partido: 'Más de X.5 Goles', 'Menos de X.5 Goles' (todas las lineas visibles: 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, etc.)\n"
        "- FUTBOL Totales por Equipo: '<NombreEquipo> Más de X.5 Goles', '<NombreEquipo> Menos de X.5 Goles'\n"
        "- BALONCESTO/NBA Ganador: '<NombreEquipo> (Ganador)'\n"
        "- BALONCESTO/NBA Handicaps (TODOS los de ambos equipos, con su signo + o -): '<NombreEquipo> +X.5' o '<NombreEquipo> -X.5'\n"
        "- BALONCESTO/NBA Totales Partido (TODAS las lineas): 'Más de XXX.5 Pts', 'Menos de XXX.5 Pts'\n"
        "- BALONCESTO/NBA Totales por Equipo (TODAS las lineas): '<NombreEquipo> Más de XXX.5 Pts', '<NombreEquipo> Menos de XXX.5 Pts'\n\n"
        "REGLAS DE ORO:\n"
        "1. NO inventes ni deduzcas cuotas que no aparezcan en pantalla.\n"
        "2. NO omitas ninguna linea intermedia de handicap ni de totales.\n"
        "3. Si un mercado muestra flecha verde de subida pon 'Subiendo'; si muestra flecha roja de bajada pon 'Bajando'; de lo contrario 'Estable'.\n"
        "4. Responde UNICAMENTE con un objeto JSON valido con la estructura exacta:\n"
        '{"cuotas": {"Nombre Mercado": 1.85}, "movimientos": {"Nombre Mercado": "Estable"}}'
    )

    sesion = _crear_sesion_robusta()
    modelos = ["gemini-flash-latest", "gemini-3.1-flash-lite"]
    parsed = None
    modelo_usado = ""
    ultimo_error = ""

    partes_contenido = [{"text": prompt_gemini}]
    if es_video:
        file_uri = _subir_archivo_gemini(sesion, gemini_key, ruta, mime)
        if not file_uri:
            return {}, {}, "ERROR: No se pudo subir el video a Gemini File API."
        partes_contenido.append({"file_data": {"mime_type": mime, "file_uri": file_uri}})
    else:
        b64 = base64.b64encode(pathlib.Path(ruta).read_bytes()).decode("utf-8")
        partes_contenido.append({"inline_data": {"mime_type": mime, "data": b64}})

    for mod in modelos:
        try:
            resp = sesion.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent?key={gemini_key}",
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"role": "user", "parts": partes_contenido}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=180,
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates", [])
                if cands:
                    raw_txt = cands[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                    m = re.search(r"\{.*\}", raw_txt, flags=re.DOTALL)
                    if m:
                        parsed = json.loads(m.group(0))
                        modelo_usado = mod
                        break
            else:
                ultimo_error = f"HTTP {resp.status_code}: {resp.text[:250]}"
        except Exception as e:
            ultimo_error = str(e)

    if not isinstance(parsed, dict):
        return {}, {}, f"ERROR Gemini multimodal: {ultimo_error or 'Respuesta vacia'}"

    cuotas_limpias = _normalizar_claves_betplay(parsed.get("cuotas") or {}, equipo_local, equipo_visita)
    movs_raw = parsed.get("movimientos") or {}
    movimientos = {
        k: (movs_raw.get(k) if movs_raw.get(k) in {"Subiendo", "Bajando", "Estable"} else "Estable")
        for k in cuotas_limpias
    }
    resumen = f"Extraccion multimodal directa con {modelo_usado}: {len(cuotas_limpias)} mercados detectados."
    return cuotas_limpias, movimientos, resumen