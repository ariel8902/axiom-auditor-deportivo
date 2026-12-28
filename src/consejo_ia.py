import base64
import json
import os
import pathlib
from pathlib import Path
import re
import time
import unicodedata
from typing import Any, Dict, List, Set, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DIR_BASE = Path(__file__).resolve().parent.parent
ARCHIVO_ENV = DIR_BASE / ".env"

# Caché en memoria para evitar consultar GET /models en cada partido
_CACHE_MODELO_GROQ = {"modelo": None, "ts": 0.0}

# Única fuente de verdad para AXIOM v2.4 (importada directamente por panel_control.py)
REGLA_AUDITORIA_DISCIPLINA = (
    "En Baloncesto (NBA) NO existe empate (X) ni doble oportunidad (1X, X2, 12); prohibido evaluarlos o mencionarlos. "
    "El filtro cuantitativo oficial lo define _obtener_umbrales_filtro en panel_control.py; "
    "NO re-rechaces ni dictes NO OPERAR sobre picks ya aprobados por el Paso 1. "
    "Usa el parte de Aleia y las noticias solo como contexto informativo o modificador de confianza/riesgo, "
    "nunca como veto automático por bajas ya descontadas en el mercado. "
    "No inventes bajas, lesiones ni noticias no verificadas."
)

_PAT_BAJA_CONFIRMADA = re.compile(
    r"\b(out|fuera|descartad[oa]|baja confirmada|ruled out|suspendid[oa]|suspended|"
    r"sancionad[oa]|lesionad[oa]|lesi[oó]n|injured|season[- ]ending|no disponible|ausente|ausencia|baja)\b",
    re.IGNORECASE,
)
_PAT_BAJA_DUDA = re.compile(
    r"\b(questionable|doubtful|day[- ]to[- ]day|gtd|en duda|evaluaci[oó]n|duda|molestias)\b",
    re.IGNORECASE,
)
_PAT_BAJA_PROBABLE = re.compile(r"\b(probable)\b", re.IGNORECASE)
_PAT_IMPACTO_ALTO = re.compile(
    r"\b(alto|alta|estrella|star|figura|clave|principal|franquicia|goleador|"
    r"m[aá]ximo anotador|leading scorer|mvp|all[- ]star|capit[aá]n|captain|primary|core|eje|referente)\b",
    re.IGNORECASE,
)
_PAT_IMPACTO_BAJO = re.compile(
    r"\b(bajo|suplente|rotaci[oó]n|rotation|bench|reserva|two[- ]way|g[- ]league|juvenil|"
    r"no habitual|tercer arquero|minor|banca|profundidad|descarte t[eé]cnico)\b",
    re.IGNORECASE,
)
_PAT_OFENSIVO = re.compile(
    r"\b(ofensiv[oa]|anotador|scorer|playmaker|base|creador|pg|sg|delantero|striker|extremo|winger|goleador)\b",
    re.IGNORECASE,
)
_PAT_DEFENSIVO = re.compile(
    r"\b(defens[ao]|defensor|defensiv[oa]|zaga|central|lateral|carrilero|portero|arquero|"
    r"guardameta|goalkeeper|defender|center back|fullback|cb|lb|rb|gk|pivot|p[íi]vot|center|protector|rim)\b",
    re.IGNORECASE,
)

_STOPWORDS_DEDUP = {
    "out", "baja", "bajas", "duda", "fuera", "lesion", "lesionado", "lesionada",
    "injured", "alto", "alta", "medio", "media", "bajo", "ofensivo", "ofensiva",
    "defensivo", "defensiva", "reporta", "confirma", "confirmada", "para", "por",
    "con", "sin", "los", "las", "del", "que", "esta", "este", "hoy", "partido",
}

# --- BLOQUE TRASPLANTADO: CANDADO UNDER RESIDUAL (AXIOM v2.4) ---
PESOS_BAJAS_MOTOR = {
    "alto": 0.032,
    "alta": 0.032,
    "medio": 0.014,
    "media": 0.014,
    "bajo": 0.003,
    "baja": 0.003,
}
PESO_IMPACTO_DEFAULT = 0.009

FACTOR_DISPONIBILIDAD = {
    "out": 1.00,
    "baja": 1.00,
    "doubt": 0.35,
    "doubtful": 0.35,
    "questionable": 0.35,
    "probable": 0.10,
}

# Neto sobre el total:
# - defensivo: +0.65 boost rival - 0.35 ataque propio = +0.30
# - ofensivo: -1.00 ataque propio
# - mixto: +0.20 boost rival - 0.80 ataque propio = -0.60
FACTOR_NETO_PERFIL = {
    "defensivo": 0.30,
    "ofensivo": -1.00,
    "mixto": -0.60,
}

_RE_BAJA_STR = re.compile(
    r"^\s*(?P<nombre>.+?)\s*-\s*(?P<estado>[a-zA-Z]+)\s*\(\s*(?P<impacto>[a-zA-Z]+)\s*,\s*(?P<perfil>[a-zA-Z]+)\s*\)",
    re.IGNORECASE,
)


def _normalizar_texto_sin_tildes(texto: str) -> str:
    base = unicodedata.normalize("NFKD", str(texto or ""))
    sin_tildes = "".join(ch for ch in base if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", sin_tildes.lower()).strip()


def extraer_tokens_nombre_baja(texto_baja: str) -> frozenset[str]:
    """Extrae tokens normalizados del nombre del jugador desde formatos ESPN o Aleia."""
    raw = str(texto_baja or "").strip()
    if not raw:
        return frozenset()
    if " - " in raw:
        nombre = raw.split(" - ", 1)[0]
    elif "(" in raw:
        nombre = raw.split("(", 1)[0]
    else:
        nombre = raw
    limpio = re.sub(r"[^a-z0-9\s]", " ", _normalizar_texto_sin_tildes(nombre))
    tokens = {t for t in limpio.split() if len(t) > 1}
    return frozenset(tokens)


def _normalizar_perfil_baja(perfil_raw: str) -> str | None:
    p = _normalizar_texto_sin_tildes(perfil_raw)
    if p in {"defensivo", "defensiva", "defensivos", "defensivas", "defensa"}:
        return "defensivo"
    if p in {"ofensivo", "ofensiva", "ofensivos", "ofensivas", "ataque"}:
        return "ofensivo"
    if p in {"mixto", "mixta", "mixtos", "mixtas"}:
        return "mixto"
    return None


def _base_puntos_por_liga(liga: str | None, base_puntos: float | None = None) -> float:
    if base_puntos is not None:
        return float(base_puntos)
    txt = _normalizar_texto_sin_tildes(liga or "")
    if any(k in txt for k in ("euroliga", "euroleague", "eurocup", "fiba", "acb", "liga endesa")):
        return 82.0
    if "nba" in txt:
        return 114.0
    return 114.0


def _parsear_baja_item(item: Any) -> Dict[str, Any] | None:
    """Acepta dicts estructurados, strings tipo 'Nombre - OUT (medio, defensivo)' o fallback libre."""
    nombre = ""
    estado_raw = ""
    impacto = ""
    perfil = None

    if isinstance(item, dict):
        nombre = str(item.get("jugador") or item.get("nombre") or "").strip()
        estado_raw = _normalizar_texto_sin_tildes(item.get("estado", ""))
        impacto = _normalizar_texto_sin_tildes(item.get("impacto", ""))
        perfil = _normalizar_perfil_baja(item.get("perfil", ""))
    elif isinstance(item, str):
        m = _RE_BAJA_STR.search(item)
        if m:
            nombre = m.group("nombre").strip()
            estado_raw = _normalizar_texto_sin_tildes(m.group("estado"))
            impacto = _normalizar_texto_sin_tildes(m.group("impacto"))
            perfil = _normalizar_perfil_baja(m.group("perfil"))
        else:
            nombre = item.split(" - ", 1)[0].split("(", 1)[0].strip()
            estado_raw = _normalizar_texto_sin_tildes(item)
    else:
        return None

    factor_disp = None
    for clave, factor in FACTOR_DISPONIBILIDAD.items():
        if estado_raw == clave or estado_raw.startswith(clave):
            factor_disp = factor
            break

    if factor_disp is None or perfil is None:
        raw_norm = _normalizar_texto_sin_tildes(
            json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else str(item)
        )
        tiene_senal_baja = bool(
            _PAT_BAJA_CONFIRMADA.search(raw_norm)
            or _PAT_BAJA_DUDA.search(raw_norm)
            or _PAT_BAJA_PROBABLE.search(raw_norm)
            or any(k in raw_norm for k in ("dtd", "gtd", "lesion", "baja", "out"))
        )
        if tiene_senal_baja:
            return {
                "nombre": nombre or str(item).strip(),
                "tokens": extraer_tokens_nombre_baja(nombre or str(item)),
                "factor_disp": 0.0,
                "impacto": "sin_clasificar",
                "perfil": "neutro",
                "sin_clasificar": True,
                "raw": item,
            }
        return None

    return {
        "nombre": nombre,
        "tokens": extraer_tokens_nombre_baja(nombre or str(item)),
        "factor_disp": factor_disp,
        "impacto": impacto,
        "perfil": perfil,
        "sin_clasificar": False,
    }


def _empuje_neto_bajas_no_modeladas(
    bajas_no_modeladas: List[Any] | None,
    liga: str | None = None,
    base_puntos: float | None = None,
) -> float:
    if not bajas_no_modeladas:
        return 0.0

    base = _base_puntos_por_liga(liga, base_puntos)
    neto_pts = 0.0

    for raw in bajas_no_modeladas:
        parsed = _parsear_baja_item(raw)
        if not parsed or parsed.get("sin_clasificar"):
            continue
        peso = PESOS_BAJAS_MOTOR.get(parsed["impacto"], PESO_IMPACTO_DEFAULT)
        factor_perfil = FACTOR_NETO_PERFIL[parsed["perfil"]]
        neto_pts += base * peso * factor_perfil * parsed["factor_disp"]

    return neto_pts


def evaluar_candado_under_residual(
    mercado: str,
    linea: float | None,
    proyeccion_total: float | None,
    bajas_nuevas_sin_simular: bool,
    bajas_no_modeladas: List[Any] | None = None,
    liga: str | None = None,
    base_puntos: float | None = None,
    fraccion_umbral: float = 0.5,
) -> Dict[str, Any]:
    """
    Evalúa el candado Under solo ante bajas nuevas confirmadas fuera de la simulación.
    No muta el texto del Auditor ni toca colchones <= 0 (eso corresponde al filtro base).
    """
    sin_clasificar: List[str] = []
    for raw in bajas_no_modeladas or []:
        parsed = _parsear_baja_item(raw)
        if parsed and parsed.get("sin_clasificar"):
            sin_clasificar.append(str(raw).strip())

    m_norm = _normalizar_texto_sin_tildes(mercado or "")
    es_under = ("menos" in m_norm) or ("under" in m_norm)

    if linea is None or proyeccion_total is None or not es_under or not bajas_nuevas_sin_simular:
        return {
            "veto_activo": False,
            "aplico_evaluacion": False,
            "empuje_neto": 0.0,
            "colchon_puntos": 0.0,
            "motivo": "",
            "bajas_sin_clasificar": sin_clasificar,
        }

    colchon = float(linea) - float(proyeccion_total)
    if colchon <= 0.0:
        return {
            "veto_activo": False,
            "aplico_evaluacion": False,
            "empuje_neto": 0.0,
            "colchon_puntos": colchon,
            "motivo": "",
            "bajas_sin_clasificar": sin_clasificar,
        }

    if base_puntos is None and float(linea) < 20.0:
        base_puntos = float(linea)
    empuje_neto = _empuje_neto_bajas_no_modeladas(
            bajas_no_modeladas=bajas_no_modeladas,
            liga=liga,
            base_puntos=base_puntos,
        )

    veto = empuje_neto >= (colchon * fraccion_umbral)
    motivo = (
        f"VETO POST-AUDITORÍA: empuje neto {empuje_neto:+.2f} pts >= "
        f"{fraccion_umbral:.0%} del colchón ({colchon:.2f} pts) por bajas no simuladas."
        if veto
        else f"AVISO POST-AUDITORÍA: empuje neto {empuje_neto:+.2f} pts dentro del colchón ({colchon:.2f} pts)."
    )
    if sin_clasificar:
        motivo += f" [Bajas sin clasificar: {', '.join(sin_clasificar)}]"

    return {
        "veto_activo": veto,
        "aplico_evaluacion": True,
        "empuje_neto": empuje_neto,
        "colchon_puntos": colchon,
        "motivo": motivo,
        "bajas_sin_clasificar": sin_clasificar,
    }


def evaluar_candado_under_picks(
    picks: List[Dict[str, Any]],
    linea: float | None,
    proyeccion_total: float | None,
    bajas_nuevas_sin_simular: bool,
    bajas_no_modeladas: List[Any] | None = None,
    liga: str | None = None,
    base_puntos: float | None = None,
    fraccion_umbral: float = 0.5,
) -> Dict[str, Any]:
    """Evalúa el candado Under residual sobre todos los picks aprobados (soporte multi-pick NBA)."""
    resultados: List[Dict[str, Any]] = []
    vetos: List[str] = []
    sin_clasificar_global: List[str] = []

    for pick in picks or []:
        mercado = str(pick.get("Mercado") or pick.get("mercado") or "")
        res = evaluar_candado_under_residual(
            mercado=mercado,
            linea=linea,
            proyeccion_total=proyeccion_total,
            bajas_nuevas_sin_simular=bajas_nuevas_sin_simular,
            bajas_no_modeladas=bajas_no_modeladas,
            liga=liga,
            base_puntos=base_puntos,
            fraccion_umbral=fraccion_umbral,
        )
        resultados.append({"mercado": mercado, **res})
        if res.get("veto_activo"):
            vetos.append(res.get("motivo", ""))
        for item in res.get("bajas_sin_clasificar") or []:
            if item not in sin_clasificar_global:
                sin_clasificar_global.append(item)

    return {
        "veto_activo": bool(vetos),
        "vetos": vetos,
        "resultados": resultados,
        "bajas_sin_clasificar": sin_clasificar_global,
    }
# --- FIN BLOQUE TRASPLANTADO ---


def _es_deporte_nba(competicion: str) -> bool:
    comp_low = str(competicion or "").lower()
    return any(k in comp_low for k in ("nba", "baloncesto", "basket", "euroliga"))


def _es_mercado_over(nombre_mercado: str) -> bool:
    m = (nombre_mercado or "").lower().replace("á", "a")
    return any(k in m for k in ("mas de", "over"))


def _es_mercado_under(nombre_mercado: str) -> bool:
    m = (nombre_mercado or "").lower().replace("á", "a")
    return any(k in m for k in ("menos de", "under"))


def _formatear_baja_texto(item: Any) -> str:
    if isinstance(item, dict):
        if item.get("baja") is False or item.get("disponible") is True:
            return ""
        jugador = str(item.get("jugador") or item.get("nombre") or "Jugador").strip()
        estado = str(item.get("estado") or item.get("status") or "out").strip()
        impacto = str(item.get("impacto") or "").strip()
        perfil = str(item.get("perfil") or item.get("rol") or item.get("posicion") or "").strip()
        partes = [p for p in [f"{jugador} ({estado})", impacto, perfil] if p]
        return " | ".join(partes)
    return str(item or "").strip()


def _tokens_unicos_equipos_ia(eq_loc: str, eq_vis: str) -> Tuple[List[str], List[str]]:
    loc_raw = {t for t in re.split(r"\W+", (eq_loc or "").lower()) if len(t) >= 3}
    vis_raw = {t for t in re.split(r"\W+", (eq_vis or "").lower()) if len(t) >= 3}
    stopwords = {
        "los", "las", "the", "new", "san", "club", "real", "city",
        "deportivo", "atletico", "sporting", "united", "estado", "del",
    }
    compartidos = (loc_raw & vis_raw) | stopwords
    return sorted(loc_raw - compartidos), sorted(vis_raw - compartidos)


def _contiene_token_ia(texto: str, tokens: List[str]) -> bool:
    t_low = (texto or "").lower()
    return any(re.search(rf"\b{re.escape(tk)}\b", t_low) for tk in tokens)


def _limpiar_negaciones_bajas(texto: str) -> str:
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


def _extraer_lineas_equipo(contexto_usuario: str, nombre_equipo: str, rival: str = "") -> List[str]:
    if not contexto_usuario or not nombre_equipo:
        return []
    if rival:
        tokens, _ = _tokens_unicos_equipos_ia(nombre_equipo, rival)
    else:
        tokens = [
            w.lower()
            for w in re.sub(r"[^a-zA-Z0-9\s]", " ", nombre_equipo).split()
            if len(w) >= 3 and w.lower() not in {
                "los", "las", "the", "new", "san", "club", "real",
                "city", "deportivo", "atletico", "sporting", "united",
            }
        ]
    if not tokens:
        tokens = [nombre_equipo.strip().lower()]

    fragmentos = re.split(r"[\n\r.;]+", contexto_usuario)
    return [
        frag.strip()
        for frag in fragmentos
        if frag.strip() and _contiene_token_ia(frag, tokens)
    ]


def _tokens_identidad_baja(texto: str) -> Set[str]:
    t = re.sub(r"\([^)]*\)", " ", (texto or "").lower())
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return {w for w in t.split() if len(w) >= 3 and w not in _STOPWORDS_DEDUP}


def _clasificar_baja_linea(linea: Any) -> Dict[str, Any] | None:
    if isinstance(linea, dict):
        if linea.get("baja") is False or linea.get("disponible") is True:
            return None
        raw_txt = _formatear_baja_texto(linea)
        if not raw_txt:
            return None
        estado_raw = str(linea.get("estado") or linea.get("status") or "").strip().lower()
        imp_raw = str(linea.get("impacto") or "").strip().lower()
        perf_raw = str(linea.get("perfil") or linea.get("rol") or linea.get("posicion") or "").strip().lower()
        nom_raw = str(linea.get("jugador") or linea.get("nombre") or "").strip()

        if not estado_raw or _PAT_BAJA_CONFIRMADA.search(estado_raw):
            estado = "out"
        elif _PAT_BAJA_DUDA.search(estado_raw):
            estado = "duda"
        elif _PAT_BAJA_PROBABLE.search(estado_raw):
            return None
        else:
            estado = "out"

        if _PAT_IMPACTO_ALTO.search(imp_raw):
            impacto = "alto"
        elif _PAT_IMPACTO_BAJO.search(imp_raw):
            impacto = "bajo"
        else:
            impacto = "medio"

        es_def = bool(_PAT_DEFENSIVO.search(perf_raw))
        es_ofe = bool(_PAT_OFENSIVO.search(perf_raw))
        perfil = "defensivo" if (es_def and not es_ofe) else ("ofensivo" if (es_ofe and not es_def) else "mixto")
        tokens_id = _tokens_identidad_baja(nom_raw or raw_txt)
        return {"texto": raw_txt, "estado": estado, "impacto": impacto, "perfil": perfil, "tokens": tokens_id}

    raw_txt = str(linea or "").strip()
    if not raw_txt:
        return None
    txt_limpio = _limpiar_negaciones_bajas(raw_txt)
    if not txt_limpio.strip():
        return None

    es_confirmada = bool(_PAT_BAJA_CONFIRMADA.search(txt_limpio)) or ("out (" in txt_limpio) or ("out |" in txt_limpio)
    es_duda = bool(_PAT_BAJA_DUDA.search(txt_limpio))
    es_probable = bool(_PAT_BAJA_PROBABLE.search(txt_limpio))

    if es_probable and not (es_confirmada or es_duda):
        return None
    if not (es_confirmada or es_duda):
        return None

    if _PAT_IMPACTO_ALTO.search(txt_limpio):
        impacto = "alto"
    elif _PAT_IMPACTO_BAJO.search(txt_limpio):
        impacto = "bajo"
    else:
        impacto = "medio"

    es_def = bool(_PAT_DEFENSIVO.search(txt_limpio))
    es_ofe = bool(_PAT_OFENSIVO.search(txt_limpio))
    perfil = "defensivo" if (es_def and not es_ofe) else ("ofensivo" if (es_ofe and not es_def) else "mixto")
    estado = "out" if es_confirmada else "duda"
    return {
        "texto": raw_txt,
        "estado": estado,
        "impacto": impacto,
        "perfil": perfil,
        "tokens": _tokens_identidad_baja(raw_txt),
    }


def _resumir_bajas_equipo(bajas_lista: List[Any], lineas_ctx: List[str]) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for fuente in list(bajas_lista or []) + list(lineas_ctx or []):
        c = _clasificar_baja_linea(fuente)
        if not c:
            continue
        tks_c = c["tokens"]
        if any(tks_c and prev["tokens"] and (tks_c & prev["tokens"]) for prev in items):
            continue
        items.append(c)

    altas_out = [i for i in items if i["estado"] == "out" and i["impacto"] == "alto"]
    medias_out = [i for i in items if i["estado"] == "out" and i["impacto"] == "medio"]
    bajas_out = [i for i in items if i["estado"] == "out" and i["impacto"] == "bajo"]
    dudas = [i for i in items if i["estado"] == "duda"]
    altas_ofensivas = [i for i in altas_out if i["perfil"] == "ofensivo"]
    altas_defensivas = [i for i in altas_out if i["perfil"] == "defensivo"]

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
        "solo_ofensivas": bool(altas_ofensivas) and not bool(altas_defensivas),
        "tiene_defensiva_alta": bool(altas_defensivas),
    }


def _tiene_baja_defensiva_ancla_confirmada(items_bajas: List[Any], texto_estructurado: str) -> Tuple[bool, List[str]]:
    anclas: List[str] = []
    for it in (items_bajas or []):
        c = _clasificar_baja_linea(it)
        if c and c["estado"] == "out" and c["impacto"] == "alto" and c["perfil"] == "defensivo":
            anclas.append(c["texto"])
    if anclas:
        return True, anclas

    t = _limpiar_negaciones_bajas(texto_estructurado)
    if t.strip() and _PAT_BAJA_CONFIRMADA.search(t) and _PAT_IMPACTO_ALTO.search(t) and _PAT_DEFENSIVO.search(t):
        if not _PAT_BAJA_DUDA.search(t):
            return True, [t.strip()[:120]]
    return False, []


def _evaluar_riesgo_cruzado_under(
    aprobados: List[Dict[str, Any]],
    equipo_local: str,
    equipo_visita: str,
    bajas_loc: List[Any],
    bajas_vis: List[Any],
    contexto_usuario: str,
) -> Tuple[bool, str, str]:
    picks_under = [p for p in (aprobados or []) if _es_mercado_under(str(p.get("Mercado", "")))]
    if not picks_under:
        return False, "OK", ""

    txt_bajas_loc = " | ".join(filter(None, (_formatear_baja_texto(x) for x in (bajas_loc or []))))
    txt_bajas_vis = " | ".join(filter(None, (_formatear_baja_texto(x) for x in (bajas_vis or []))))
    ctx_loc = " | ".join(_extraer_lineas_equipo(contexto_usuario, equipo_local, rival=equipo_visita))
    ctx_vis = " | ".join(_extraer_lineas_equipo(contexto_usuario, equipo_visita, rival=equipo_local))

    fuente_local = f"{txt_bajas_loc} | {ctx_loc}"
    fuente_visita = f"{txt_bajas_vis} | {ctx_vis}"

    el_low = (equipo_local or "").strip().lower()
    ev_low = (equipo_visita or "").strip().lower()
    toks_loc, toks_vis = _tokens_unicos_equipos_ia(equipo_local, equipo_visita)
    advertencias: List[str] = []

    for p in picks_under:
        nom_m = str(p.get("Mercado", "")).strip()
        nom_low = nom_m.lower()
        eq_pick = str(p.get("Equipo", "")).strip().lower()

        if eq_pick and eq_pick == ev_low:
            es_under_visita, es_under_local = True, False
        elif eq_pick and eq_pick == el_low:
            es_under_visita, es_under_local = False, True
        else:
            match_loc = bool(el_low and el_low in nom_low) or _contiene_token_ia(nom_low, toks_loc)
            match_vis = bool(ev_low and ev_low in nom_low) or _contiene_token_ia(nom_low, toks_vis)
            if match_vis and not match_loc:
                es_under_visita, es_under_local = True, False
            elif match_loc and not match_vis:
                es_under_visita, es_under_local = False, True
            else:
                es_under_visita = "visita" in nom_low
                es_under_local = "local" in nom_low

        if es_under_visita:
            ok_v, det_v = _tiene_baja_defensiva_ancla_confirmada(bajas_loc, fuente_local)
            if ok_v:
                advertencias.append(f"Nota cruzada en '{nom_m}': {equipo_local} reporta baja defensiva ancla ({', '.join(det_v)}).")
            elif _PAT_BAJA_DUDA.search(fuente_local) or _PAT_DEFENSIVO.search(fuente_local):
                advertencias.append(f"Revisar dudas/rotación defensiva en {equipo_local} para '{nom_m}'.")
        elif es_under_local:
            ok_l, det_l = _tiene_baja_defensiva_ancla_confirmada(bajas_vis, fuente_visita)
            if ok_l:
                advertencias.append(f"Nota cruzada en '{nom_m}': {equipo_visita} reporta baja defensiva ancla ({', '.join(det_l)}).")
            elif _PAT_BAJA_DUDA.search(fuente_visita) or _PAT_DEFENSIVO.search(fuente_visita):
                advertencias.append(f"Revisar dudas/rotación defensiva en {equipo_visita} para '{nom_m}'.")
        else:
            ok_l, det_l = _tiene_baja_defensiva_ancla_confirmada(bajas_loc, fuente_local)
            ok_v, det_v = _tiene_baja_defensiva_ancla_confirmada(bajas_vis, fuente_visita)
            if ok_l or ok_v:
                quienes = []
                if ok_l:
                    quienes.append(f"{equipo_local} ({', '.join(det_l)})")
                if ok_v:
                    quienes.append(f"{equipo_visita} ({', '.join(det_v)})")
                advertencias.append(f"Nota cruzada en '{nom_m}' (total partido): baja defensiva ancla en {', '.join(quienes)}.")
            elif _PAT_BAJA_DUDA.search(f"{fuente_local} | {fuente_visita}"):
                advertencias.append(f"Revisar jugadores day-to-day/dudas en '{nom_m}' (informativo, sin veto).")

    if advertencias:
        return False, "ADVERTENCIA", " | ".join(dict.fromkeys(advertencias))
    return False, "OK", ""


def _evaluar_direccion_bajas_equipo(
    aprobados: List[Dict[str, Any]],
    eq_loc: str,
    eq_vis: str,
    b_loc: List[Any],
    b_vis: List[Any],
    ctx_usuario: str,
) -> Tuple[str, str]:
    # Aleia / contexto narrativo se mantiene estrictamente informativo; solo bajas estructuradas generan nota de riesgo.
    res_loc = _resumir_bajas_equipo(b_loc, [])
    res_vis = _resumir_bajas_equipo(b_vis, [])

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

        if (es_over or es_under) and not es_loc and not es_vis:
            if es_under and not res_loc["tiene_defensiva_alta"] and not res_vis["tiene_defensiva_alta"]:
                if res_loc["solo_ofensivas"] or res_vis["solo_ofensivas"]:
                    continue
            if res_loc["nivel"] == "alto" or res_vis["nivel"] == "alto":
                detalles = []
                if res_loc["nivel"] == "alto":
                    detalles.append(f"{eq_loc} (altas={res_loc['altas_out']}, out={res_loc['medias_out']})")
                if res_vis["nivel"] == "alto":
                    detalles.append(f"{eq_vis} (altas={res_vis['altas_out']}, out={res_vis['medias_out']})")
                return "RIESGO", f"'{nom_m}' es total de partido y hay bajas reportadas en {', '.join(detalles)}."
            continue

        if es_over and es_loc and res_loc["es_relevante"]:
            return "RIESGO", f"'{nom_m}' es Over de {eq_loc} y reporta bajas propias ({res_loc['nivel']})."
        if es_over and es_vis and res_vis["es_relevante"]:
            return "RIESGO", f"'{nom_m}' es Over de {eq_vis} y reporta bajas propias ({res_vis['nivel']})."
        if es_ml_o_hcp and es_loc and res_loc["es_relevante"]:
            return "RIESGO", f"'{nom_m}' respalda a {eq_loc} y reporta bajas propias ({res_loc['nivel']})."
        if es_ml_o_hcp and es_vis and res_vis["es_relevante"]:
            return "RIESGO", f"'{nom_m}' respalda a {eq_vis} y reporta bajas propias ({res_vis['nivel']})."

    return "OK", ""


def _extraer_dictamen_auditor(auditoria_txt: str) -> str:
    matches = re.findall(
        r"DICTAMEN_CONTEXTO\s*:\s*\*{0,2}\s*(RESPALDA\s+CON\s+RIESGO|DESACUERDO|RESPALDA)\b",
        str(auditoria_txt or "").upper(),
    )
    if not matches:
        return ""
    return re.sub(r"\s+", " ", matches[-1]).strip()


def _extraer_nums_texto(patron: str, texto: str) -> List[float]:
    vals: List[float] = []
    for m in re.findall(patron, texto, flags=re.IGNORECASE):
        try:
            vals.append(float(str(m).replace(",", ".")))
        except (TypeError, ValueError):
            continue
    return vals


def _verificar_fidelidad_juez(veredicto_txt: str, aprobados: List[Dict[str, Any]], con_riesgo: bool = False) -> str:
    if not aprobados:
        return veredicto_txt

    ficha_exacta = "\n".join(
        f"{i}. **{ap['Mercado']}** | Cuota BetPlay: **{float(ap['Cuota_BetPlay']):.2f}** "
        f"(Justa: {ap.get('Cuota_Justa', '')}) | Probabilidad: **{float(ap['Prob_Modelo_%']):.1f}%** | "
        f"EV: **{float(ap['EV_%']):+.2f}%**"
        for i, ap in enumerate(aprobados, start=1)
    )

    vt_str = str(veredicto_txt or "")
    vt_low = vt_str.lower()
    ok = True

    probs_txt = _extraer_nums_texto(r"probabilidad\s*[:\s*]+([+-]?\d+(?:[.,]\d+)?)\s*%", vt_low)
    evs_txt = _extraer_nums_texto(r"\bev\s*[:\s*]+([+-]?\d+(?:[.,]\d+)?)\s*%", vt_low)

    for ap in aprobados:
        nom = str(ap["Mercado"]).lower()
        cuota_val = float(ap["Cuota_BetPlay"])
        cuota_s = f"{cuota_val:.2f}"
        prob_val = float(ap["Prob_Modelo_%"])
        ev_val = float(ap["EV_%"])

        if nom not in vt_low or cuota_s not in vt_low:
            ok = False
            break

        if not any(abs(x - prob_val) <= 0.25 for x in probs_txt) and f"{prob_val:.1f}" not in vt_low:
            ok = False
            break

        if not any(abs(x - ev_val) <= 0.25 for x in evs_txt) and f"{ev_val:.2f}" not in vt_low and f"{ev_val:.1f}" not in vt_low:
            ok = False
            break

        cj = ap.get("Cuota_Justa")
        if cj is not None and str(cj).strip() != "":
            try:
                cj_s = f"{float(str(cj).replace(',', '.')):.2f}"
                if cj_s not in vt_low:
                    ok = False
                    break
            except (TypeError, ValueError):
                pass

    if ok:
        en_bloque = False
        lineas_pick = []
        for ln in vt_str.splitlines():
            up = ln.strip().upper()
            if "OPCIONES DE APUESTA APROBADAS" in up:
                en_bloque = True
                continue
            if en_bloque and any(sec in up for sec in ("LECTURA CONTEXTUAL", "CONFIANZA Y RIESGO", "NOTA DE INTEGRIDAD")):
                break
            if en_bloque and re.match(r"^\s*(?:\d+\.|[-*•])\s+.*\|", ln):
                lineas_pick.append(ln.lower())
        if len(lineas_pick) != len(aprobados):
            ok = False
        else:
            for lp, ap in zip(lineas_pick, aprobados):
                if str(ap["Mercado"]).lower() not in lp:
                    ok = False
                    break

    if ok:
        return veredicto_txt

    nota_riesgo = "Stake moderado / observación | Confianza: Media" if con_riesgo else "Confianza: Según consenso verificado"
    return (
        "✅ OPCIONES DE APUESTA APROBADAS (Ficha Exacta Python)\n"
        f"{ficha_exacta}\n\n"
        "⚠️ NOTA DE INTEGRIDAD\n"
        f"- El texto del Juez no coincidió con las cifras o picks aprobados y fue reemplazado por la ficha oficial. ({nota_riesgo})"
    )


def _crear_sesion_robusta() -> requests.Session:
    s = requests.Session()
    reintentos = Retry(
        total=2, backoff_factor=1.0,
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
            for p in ["openai/gpt-oss-120b", "qwen/qwen3-32b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]:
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
    modelo = _obtener_modelo_groq_activo(sesion, groq_key)
    ultimo_err = ""
    for intento in range(3):
        try:
            r = sesion.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={"model": modelo, "messages": [{"role": "user", "content": prompt}], "temperature": temp},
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
    for modelo in ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-flash-lite-latest"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
        for intento in range(2):
            try:
                r = sesion.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                    timeout=18,
                )
                if r.status_code == 200:
                    return True, r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if r.status_code == 429 and intento == 0:
                    time.sleep(3)
                    continue
                ultimo_err = f"HTTP {r.status_code} ({modelo}): {r.text[:140]}"
                break
            except Exception as e:
                ultimo_err = f"{modelo}: {e}"
                break
    return False, ultimo_err


def _extraer_cuotas_ocr_respaldo(
    ruta_imagen: str, equipo_local: str = "", equipo_visita: str = ""
) -> Tuple[Dict[str, float], Dict[str, str], str]:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return {}, {}, "RapidOCR no está instalado en este entorno."

    ocr = RapidOCR()
    resultado, _ = ocr(ruta_imagen)
    if not resultado:
        return {}, {}, "Sin texto detectado en la captura."

    items = []
    for box, texto, _conf in resultado:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({"texto": str(texto).strip(), "x_min": min(xs), "x_max": max(xs), "y_mid": sum(ys) / 4.0})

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
        if any(sec in ln_up for sec in ("LECTURA CONTEXTUAL", "CONFIANZA Y RIESGO", "OPERACIÓN BLOQUEADA", "OPERACION BLOQUEADA", "NOTA DE INTEGRIDAD")):
            en_bloque_opciones = False
        if en_bloque_opciones:
            m_num = re.match(r"^\s*(\d+)\.\s+", ln)
            if m_num and int(m_num.group(1)) > max_picks:
                continue
        filtradas.append(ln)
    return "\n".join(filtradas).strip()


def _normalizar_familia_freno(mercado: str) -> str:
    m = (mercado or "").strip().lower()
    m_sin_acento = (
        m.replace("á", "a").replace("é", "e").replace("í", "i")
        .replace("ó", "o").replace("ú", "u").replace(",", ".")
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
            **p, "equipo": equipo_txt, "mercado_raw": mercado_txt,
            "mercado": _normalizar_familia_freno(mercado_txt),
            "cuota": cuota_val, "prob_modelo": prob_dec, "ev": ev_dec,
        })
    return normalizados


def filtrar_picks_seguros(
    picks: List[Dict[str, Any]],
    max_picks: int = 1,
    max_divergencia: float = 0.25,
    max_ev: float = 0.18,
    permitir_misma_familia: bool = False,
    min_ev: float | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    aprobados: List[Dict[str, Any]] = []
    bloqueados: List[Dict[str, Any]] = []
    sospechosos: List[Dict[str, Any]] = []
    familias_vistas = set()

    for pick in mapear_picks_a_frenos(picks):
        familia = pick["mercado"].upper()
        cuota = pick["cuota"]
        prob = pick["prob_modelo"]
        ev_eval = pick["ev"]

        if min_ev is not None and ev_eval < min_ev:
            bloqueados.append({**pick, "motivo": f"BAJO_MIN_EV ({ev_eval * 100:.1f}% < {min_ev * 100:.1f}%)"})
            continue
        if cuota > 1.0:
            divergencia = abs(prob - (1.0 / cuota))
            if divergencia > max_divergencia:
                bloqueados.append({**pick, "motivo": f"BLOQUEADO_DIVERGENCIA ({divergencia * 100:.1f} pts > {max_divergencia * 100:.1f} pts)"})
                continue
        if ev_eval > max_ev:
            sospechosos.append({**pick, "motivo": f"SOSPECHOSO_EV ({ev_eval * 100:.1f}% > {max_ev * 100:.1f}%)"})
            continue
        if (not permitir_misma_familia) and familia and familia in familias_vistas:
            bloqueados.append({**pick, "motivo": f"MISMA_FAMILIA_PARTIDO ({familia})"})
            continue
        if len(aprobados) >= max_picks:
            bloqueados.append({**pick, "motivo": f"LIMITE_MAX_PICKS ({max_picks})"})
            continue
        if familia:
            familias_vistas.add(familia)
        aprobados.append(pick)

    return {"aprobados": aprobados, "sospechosos": sospechosos, "bloqueados": bloqueados}


def _inferir_equipo_pick(nombre_mercado: str, eq_loc: str, eq_vis: str) -> str:
    nl = (nombre_mercado or "").lower()
    el = (eq_loc or "").strip()
    ev = (eq_vis or "").strip()
    if el and el.lower() in nl:
        return el
    if ev and ev.lower() in nl:
        return ev
    toks_l, toks_v = _tokens_unicos_equipos_ia(el, ev)
    es_l = _contiene_token_ia(nl, toks_l)
    es_v = _contiene_token_ia(nl, toks_v)
    if es_l and not es_v:
        return el
    if es_v and not es_l:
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
    max_picks_deporte = 2 if (es_b2i and es_nba) else 1

    bajas_loc = inteligencia.get("local", {}).get("bajas", []) or []
    bajas_vis = inteligencia.get("visita", {}).get("bajas", []) or []
    bajas_loc_str = [x for x in (_formatear_baja_texto(b) for b in bajas_loc) if x]
    bajas_vis_str = [x for x in (_formatear_baja_texto(b) for b in bajas_vis) if x]

    _ctx_loc = " | ".join(_extraer_lineas_equipo(contexto_usuario, equipo_local, rival=equipo_visita))
    _ctx_vis = " | ".join(_extraer_lineas_equipo(contexto_usuario, equipo_visita, rival=equipo_local))
    bajas_loc_txt = ", ".join(bajas_loc_str) if bajas_loc_str else (_ctx_loc or "SIN PARTE OFICIAL PUBLICADO (contexto informativo)")
    bajas_vis_txt = ", ".join(bajas_vis_str) if bajas_vis_str else (_ctx_vis or "SIN PARTE OFICIAL PUBLICADO (contexto informativo)")

    # 1. Priorizar candidatos ya aprobados por el Paso 1 (_obtener_umbrales_filtro)
    meta_dict = dict(meta or {})
    preaprobados_raw = meta_dict.get("picks_preaprobados") or meta_dict.get("aprobado_paso_1") or []
    if isinstance(preaprobados_raw, dict):
        preaprobados_raw = [preaprobados_raw]

    candidatos_pre: List[Dict[str, Any]] = []
    for p in preaprobados_raw:
        if not isinstance(p, dict):
            continue
        nom_m = str(p.get("Mercado") or p.get("mercado") or "").strip()
        c_bp = _extraer_numero_freno(p, ["Cuota_BetPlay", "Cuota", "cuota"], 0.0)
        prob_m = _extraer_numero_freno(p, ["Prob_Modelo_%", "prob_modelo_%", "prob_modelo"], 0.0)
        ev_m = _extraer_numero_freno(p, ["EV_%", "ev_%", "ev"], 0.0)
        if prob_m <= 1.0 and prob_m > 0.0:
            prob_m *= 100.0
        if nom_m and c_bp > 1.0:
            eq_pick = str(p.get("Equipo") or "").strip() or _inferir_equipo_pick(nom_m, equipo_local, equipo_visita)
            candidatos_pre.append({
                **p,
                "Equipo": eq_pick,
                "Mercado": nom_m,
                "Cuota_BetPlay": float(c_bp),
                "Prob_Modelo_%": float(prob_m),
                "EV_%": float(ev_m),
                "_linea_base": (
                    f"- {nom_m}: Probabilidad={prob_m:.2f}% | CuotaBetPlay={c_bp:.2f} | "
                    f"CuotaJusta={p.get('Cuota_Justa')} | EV={ev_m:+.2f}% | Mov={p.get('Señal_Mercado', 'N/A')}"
                ),
            })

    # 2. Si no vienen preaprobados explícitos, tomar los mercados con EV > 0 de tabla_mercados (sin re-rechazar por umbrales viejos)
    candidatos_brutos: List[Dict[str, Any]] = list(candidatos_pre)
    if not candidatos_brutos:
        for m in tabla_mercados or []:
            c_bp, prob_m, ev_m = m.get("Cuota_BetPlay"), m.get("Prob_Modelo_%"), m.get("EV_%")
            nom_m = str(m.get("Mercado", "")).strip()
            if isinstance(c_bp, (int, float)) and isinstance(prob_m, (int, float)) and isinstance(ev_m, (int, float)):
                if c_bp > 1.0 and ev_m > 0.0:
                    eq_pick = str(m.get("Equipo") or "").strip() or _inferir_equipo_pick(nom_m, equipo_local, equipo_visita)
                    candidatos_brutos.append({
                        **m,
                        "Equipo": eq_pick,
                        "Mercado": nom_m,
                        "Cuota_BetPlay": float(c_bp),
                        "Prob_Modelo_%": float(prob_m),
                        "EV_%": float(ev_m),
                        "_linea_base": (
                            f"- {nom_m}: Probabilidad={prob_m}% | CuotaBetPlay={c_bp} | "
                            f"CuotaJusta={m.get('Cuota_Justa')} | EV={ev_m}% | Mov={m.get('Señal_Mercado')}"
                        ),
                    })

    candidatos_brutos.sort(key=lambda x: (float(x.get("Prob_Modelo_%", 0.0)), float(x.get("EV_%", 0.0))), reverse=True)
    res_frenos = filtrar_picks_seguros(
        candidatos_brutos,
        max_picks=max_picks_deporte,
        max_divergencia=0.99,
        max_ev=0.99,
        min_ev=None,
    )

    mercados_unicos: List[str] = []
    for ap in res_frenos["aprobados"]:
        ev_v = float(ap.get("EV_%", 0.0))
        tag_val = "VENTAJA SÓLIDA" if ev_v >= 5.0 else "VENTAJA MARGINAL"
        linea_ap = ap.get("_linea_base") or (
            f"- {ap['Mercado']}: Probabilidad={ap['Prob_Modelo_%']}% | CuotaBetPlay={ap['Cuota_BetPlay']} | "
            f"CuotaJusta={ap.get('Cuota_Justa')} | EV={ap['EV_%']}%"
        )
        mercados_unicos.append(f"{linea_ap} | Familia={ap.get('mercado', '')} | Clasificación={tag_val}")

    if not mercados_unicos:
        motivo_sin_picks = "No se recibieron mercados con EV positivo ni picks preaprobados desde el Paso 1."
        auditoria_sin_picks = f"[SIN CANDIDATOS APROBADOS]: {motivo_sin_picks}"
        veredicto_sin_picks = (
            "⛔ OPERACIÓN BLOQUEADA POR FILTROS CUANTITATIVOS\n**NO OPERAR**\n\n"
            f"📊 LECTURA CONTEXTUAL Y DE MERCADO\n- {motivo_sin_picks}\n\n"
            "⚠️ CONFIANZA Y RIESGO PRINCIPAL\n- **Confianza:** Nula\n- **Riesgo principal:** Sin mercados elegibles."
        )
        return (
            _sanitizar_texto_veredicto(auditoria_sin_picks, max_picks=max_picks_deporte),
            _sanitizar_texto_veredicto(veredicto_sin_picks, max_picks=max_picks_deporte),
        )

    toks_loc, toks_vis = _tokens_unicos_equipos_ia(equipo_local, equipo_visita)
    titulares_filtrados = [t for t in (inteligencia.get("titulares_previa") or []) if _contiene_token_ia(t, toks_loc + toks_vis)]

    expediente = f"""
REGLA DE DISCIPLINA OPERATIVA VIGENTE (AXIOM v2.4 - {modo_perfil}):
{regla_disciplina}

PARTIDO: {equipo_local} vs {equipo_visita} ({competicion})
INSTANCIA / TIPO DE PARTIDO: {inteligencia.get('tipo_partido')} | Sede: {inteligencia.get('sede')}
BAJAS {equipo_local}: {bajas_loc_txt}
BAJAS {equipo_visita}: {bajas_vis_txt}
TITULARES: {' | '.join(titulares_filtrados) or 'Sin titulares verificados'}
CONTEXTO INFORMATIVO (ALEIA / OPERADOR - NO VETA): {contexto_usuario or 'Ninguna'}
PARÁMETROS SIMULACIÓN: {json.dumps(meta_dict, ensure_ascii=False)}

MERCADOS APROBADOS POR PASO 1 (MÁXIMO {max_picks_deporte} OPCIÓN/ES):
{chr(10).join(mercados_unicos)}
"""

    prompt_auditor = (
        f"Eres el Auditor Contextual para {equipo_local} vs {equipo_visita}. "
        "Los mercados ya fueron aprobados cuantitativamente en el Paso 1; NO emitas DESACUERDO por bajas ya descontadas en el mercado. "
        "FORMATO OBLIGATORIO, sin tablas:\n"
        "1. Estado de bajas y fatiga: por equipo, segun Aleia.\n"
        "2. Lista de verificacion: cada punto con [APRUEBA] o [NO APRUEBA] y motivo corto. Puntos: bajas, fatiga/back-to-back, proyeccion vs linea, probabilidad y EV, riesgo principal.\n"
        "3. Conclusion: una frase que respalde o advierta el pick aprobado.\n"
        "Al final escribe UNA SOLA linea de dictamen, eligiendo solo una opcion, nunca las dos:\n"
        "DICTAMEN_CONTEXTO: <RESPALDA o RESPALDA CON RIESGO>\n\n"
        + expediente
    )
    prompt_juez = (
        "Eres el Juez Cuantitativo final. Copia EXACTAMENTE el nombre, Cuota BetPlay, Cuota Justa, Probabilidad y EV de la lista aprobada.\n\n"
        "✅ OPCIONES DE APUESTA APROBADAS\n"
        "1. **[Nombre Exacto]** | Cuota BetPlay: **[X.XX]** (Justa: [X.XX]) | Probabilidad: **[XX.X%]** | EV: **[+X.XX%]**\n\n"
        "📊 LECTURA CONTEXTUAL Y DE MERCADO\n- Máximo 3 viñetas.\n\n"
        "⚠️ CONFIANZA Y RIESGO PRINCIPAL\n- **Confianza:** Alta / Media / Baja\n- **Riesgo principal:** Una frase.\n\n"
        + expediente
    )

    auditoria_txt = "Auditoría no ejecutada (sin llave GROQ)."
    ok_aud = False
    if groq_key:
        ok_aud, auditoria_txt = _llamar_groq(sesion, groq_key, prompt_auditor, temp=0.1)

    dictamen = _extraer_dictamen_auditor(auditoria_txt)
    if not ok_aud or not dictamen or dictamen == "DESACUERDO":
        # Modo no-bloqueante: si ya hay picks aprobados en Paso 1, degradar a RESPALDA CON RIESGO en vez de NO OPERAR
        dictamen = "RESPALDA CON RIESGO"
        auditoria_txt += "\n[AVISO NO-BLOQUEANTE]: Auditoría sin consenso explícito o con fallo de API; se conserva el pick aprobado con nota de riesgo."

    estado_dir, _motivo_dir = _evaluar_direccion_bajas_equipo(
        aprobados=res_frenos["aprobados"], eq_loc=equipo_local, eq_vis=equipo_visita,
        b_loc=bajas_loc, b_vis=bajas_vis, ctx_usuario=contexto_usuario,
    )
    if estado_dir == "RIESGO":
        dictamen = "RESPALDA CON RIESGO"

    con_riesgo_ia = (dictamen == "RESPALDA CON RIESGO")

    regla_stake = "\nREGLA RIESGO: Mantén el pick aprobado; sugiere 'Stake moderado / precaución' y 'Confianza: Media' como nota contextual." if con_riesgo_ia else ""
    _lin = str(auditoria_txt or "").splitlines()
    _idx = [i for i, l in enumerate(_lin) if "DICTAMEN_CONTEXTO" in l.upper()]
    if len(_idx) > 1:
        _keep = _idx[-1]
        auditoria_txt = "\n".join(l for i, l in enumerate(_lin) if i == _keep or i not in _idx)
    prompt_juez_final = prompt_juez + f"\nDICTAMEN AUDITOR:\n{auditoria_txt}\n{regla_stake}"

    veredicto_txt = "No se encontró llave de IA en .env."
    ok_gem = False
    if gemini_key:
        time.sleep(1.0)
        ok_gem, veredicto_txt = _llamar_gemini_gratis(sesion, gemini_key, prompt_juez_final)
    if not ok_gem and groq_key:
        ok_jg, veredicto_groq = _llamar_groq(sesion, groq_key, prompt_juez_final, temp=0.1)
        if ok_jg:
            veredicto_txt = veredicto_groq

    veredicto_verificado = _verificar_fidelidad_juez(veredicto_txt, res_frenos["aprobados"], con_riesgo=con_riesgo_ia)
    return (
        _sanitizar_texto_veredicto(auditoria_txt, max_picks=max_picks_deporte),
        _sanitizar_texto_veredicto(veredicto_verificado, max_picks=max_picks_deporte),
    )


def enviar_alerta_telegram(mensaje: str) -> Tuple[bool, str]:
    """Envía registro/alerta a Telegram incluso en NO OPERAR para mantener trazabilidad personal."""
    mensaje = re.sub(r"\[Modelo:[^\]]+\]\s*", "", mensaje).replace("**", "").replace("### ", "").replace("## ", "")
    mensaje = re.sub(r"\n{3,}", "\n\n", mensaje).strip()
    if any(x in mensaje for x in ("Error HTTP", "Error conexión", "No se pudo conectar")):
        return False, "Envío bloqueado: hubo un error de API."
    cfg = _cargar_env()
    token = _buscar_llave(cfg, ["TELEGRAM_BOT", "BOT_TOKEN", "TELEGRAM_TOKEN"])
    chat_id = _buscar_llave(cfg, ["TELEGRAM_CHAT", "CHAT_ID"])
    if not token or not chat_id:
        return False, "Faltan credenciales de Telegram en .env"
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat_id, "text": mensaje}, timeout=12)
        return (True, "Enviado correctamente a Telegram.") if r.status_code == 200 else (False, f"Error Telegram ({r.status_code}): {r.text}")
    except Exception as e:
        return False, f"Excepción Telegram: {e}"


def _subir_archivo_gemini(sesion: requests.Session, api_key: str, ruta_archivo: str, mime: str) -> str:
    data = pathlib.Path(ruta_archivo).read_bytes()
    r_init = sesion.post(
        "https://generativelanguage.googleapis.com/upload/v1beta/files",
        headers={
            "x-goog-api-key": api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(data)),
            "X-Goog-Upload-Header-Content-Type": mime,
            "Content-Type": "application/json",
        },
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
        headers={"Content-Length": str(len(data)), "X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"},
        data=data, timeout=120,
    )
    if r_up.status_code != 200:
        return ""
    info = r_up.json().get("file", {})
    file_uri, file_name = info.get("uri", ""), info.get("name", "")
    if not file_uri or not file_name:
        return ""
    for _ in range(30):
        time.sleep(1.5)
        r_st = sesion.get(f"https://generativelanguage.googleapis.com/v1beta/{file_name}", headers={"x-goog-api-key": api_key}, timeout=15)
        if r_st.status_code == 200:
            st_val = r_st.json().get("state", "")
            if st_val == "ACTIVE":
                return file_uri
            if st_val == "FAILED":
                return ""
    return ""


def _normalizar_claves_betplay(cuotas_raw: Dict[str, float], eq_loc: str = "", eq_vis: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in cuotas_raw.items():
        try:
            val = float(str(v).replace(",", "."))
        except Exception:
            continue
        if not (1.02 <= val <= 50.0):
            continue
        clave = re.sub(r"\s+", " ", str(k).strip())
        if clave:
            out[clave] = round(val, 2)
    return out


def extraer_cuotas_imagen_local(ruta_imagen: str, equipo_local: str = "", equipo_visita: str = "") -> Tuple[Dict[str, float], Dict[str, str], str]:
    cfg = _cargar_env()
    gemini_key = _buscar_llave(cfg, ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
    ruta = str(ruta_imagen or "").strip()
    if not ruta or not pathlib.Path(ruta).exists():
        return {}, {}, f"ERROR: Archivo no encontrado: {ruta}"

    ext = pathlib.Path(ruta).suffix.lower()
    es_video = ext in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    if not gemini_key:
        if not es_video:
            return _extraer_cuotas_ocr_respaldo(ruta, equipo_local, equipo_visita)
        return {}, {}, "ERROR: No se encontro GEMINI_API_KEY en el archivo .env"

    mime_map = {
        ".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska", ".webm": "video/webm", ".m4v": "video/mp4",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    }
    mime = mime_map.get(ext, "video/mp4" if es_video else "image/png")
    loc_txt, vis_txt = equipo_local or "Equipo Local", equipo_visita or "Equipo Visitante"

    prompt_gemini = (
        f"Eres un extractor experto de cuotas deportivas de BetPlay. Partido: {loc_txt} vs {vis_txt}.\n"
        "REGLAS ESTRICTAS DE NOMENCLATURA:\n"
        "- FUTBOL 1X2: 'Local (1)', 'Empate (X)', 'Visita (2)'\n"
        "- FUTBOL Doble Oportunidad: 'Doble Oportunidad 1X', 'Doble Oportunidad 12', 'Doble Oportunidad X2'\n"
        "- FUTBOL Ambos Marcan: 'Ambos Equipos Marcarán Sí', 'Ambos Equipos Marcarán No'\n"
        "- FUTBOL Apuesta Sin Empate: 'Apuesta sin empate <NombreEquipo>'\n"
        "- FUTBOL Totales Partido: 'Más de X.5 Goles', 'Menos de X.5 Goles'\n"
        "- FUTBOL Totales por Equipo: '<NombreEquipo> Más de X.5 Goles', '<NombreEquipo> Menos de X.5 Goles'\n"
        "- BALONCESTO/NBA Ganador: '<NombreEquipo> (Ganador)'\n"
        "- BALONCESTO/NBA Handicaps: '<NombreEquipo> +X.5' o '<NombreEquipo> -X.5'\n"
        "- BALONCESTO/NBA Totales Partido: 'Más de XXX.5 Pts', 'Menos de XXX.5 Pts'\n"
        "- BALONCESTO/NBA Totales por Equipo: '<NombreEquipo> Más de XXX.5 Pts', '<NombreEquipo> Menos de XXX.5 Pts'\n"
        "Responde UNICAMENTE en JSON:\n"
        '{"cuotas": {"Nombre Mercado": 1.85}, "movimientos": {"Nombre Mercado": "Estable"}}'
    )

    sesion = _crear_sesion_robusta()
    partes_contenido = [{"text": prompt_gemini}]
    if es_video:
        file_uri = _subir_archivo_gemini(sesion, gemini_key, ruta, mime)
        if not file_uri:
            return {}, {}, "ERROR: No se pudo subir el video a Gemini File API."
        partes_contenido.append({"file_data": {"mime_type": mime, "file_uri": file_uri}})
    else:
        b64 = base64.b64encode(pathlib.Path(ruta).read_bytes()).decode("utf-8")
        partes_contenido.append({"inline_data": {"mime_type": mime, "data": b64}})

    parsed, modelo_usado, ultimo_error = None, "", ""
    for mod in ["gemini-2.5-flash", "gemini-flash-latest"]:
        try:
            resp = sesion.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                json={"contents": [{"role": "user", "parts": partes_contenido}], "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}},
                timeout=180,
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates", [])
                if cands:
                    raw_txt = cands[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                    m = re.search(r"\{.*\}", raw_txt, flags=re.DOTALL)
                    if m:
                        parsed, modelo_usado = json.loads(m.group(0)), mod
                        break
            else:
                ultimo_error = f"HTTP {resp.status_code}: {resp.text[:250]}"
        except Exception as e:
            ultimo_error = str(e)

    if not isinstance(parsed, dict):
        if not es_video:
            return _extraer_cuotas_ocr_respaldo(ruta, equipo_local, equipo_visita)
        return {}, {}, f"ERROR Gemini multimodal: {ultimo_error or 'Respuesta vacia'}"

    cuotas_limpias = _normalizar_claves_betplay(parsed.get("cuotas") or {}, equipo_local, equipo_visita)
    movs_raw = parsed.get("movimientos") or {}
    movimientos = {k: (movs_raw.get(k) if movs_raw.get(k) in {"Subiendo", "Bajando", "Estable"} else "Estable") for k in cuotas_limpias}
    return cuotas_limpias, movimientos, f"Extraccion multimodal directa con {modelo_usado}: {len(cuotas_limpias)} mercados detectados."