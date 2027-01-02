import csv
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .evaluador_3p import FAMILIAS_3P, clasificar_candidato
except ImportError:
    try:
        from src.evaluador_3p import FAMILIAS_3P, clasificar_candidato
    except ImportError:
        from evaluador_3p import FAMILIAS_3P, clasificar_candidato

# ==============================================================================
# REGLAS FIJAS DE EL FILTRO 3P (NO CONFIGURABLES)
# ==============================================================================
CUOTA_MIN_3P = 1.70
CUOTA_MAX_3P = 2.15
EV_MIN_3P_PCT = 0.01
STAKE_PLANO_3P = 1.0
DECISIONES_VALIDAS_3P = ("A", "B", "C")
DEPORTES_VALIDOS_3P = ("NBA", "FUTBOL")
MIN_SIMULACIONES = 1000
MAX_SIMULACIONES = 200000

# ==============================================================================
# SUPUESTOS DECLARADOS DEL MODELO (VISIBLES Y AUDITABLES)
# ==============================================================================
FACTOR_LOCAL_FUTBOL = 1.08
FACTOR_VISITA_FUTBOL = 0.94
PISO_LAMBDA_LOCAL_FUTBOL = 0.25
PISO_LAMBDA_VISITA_FUTBOL = 0.20

SIGMA_NBA_PTS = 13.0
CORRELACION_NBA = 0.22
PISO_PTS_NBA = 50.0
UMBRAL_TOTAL_NBA_PTS = 160.0
FRACCION_PRORROGA_NBA = 5.0 / 48.0

RUTA_NBA_ADVANCED_CSV = (
    Path(__file__).resolve().parent.parent / "datos" / "nba_advanced_2026_27.csv"
)

_ALIAS_NBA_CANONICO = {
    "la lakers": "los angeles lakers",
    "la clippers": "los angeles clippers",
    "ny knicks": "new york knicks",
    "no pelicans": "new orleans pelicans",
    "sa spurs": "san antonio spurs",
    "gs warriors": "golden state warriors",
    "okc thunder": "oklahoma city thunder",
    "phi 76ers": "philadelphia 76ers",
    "phila 76ers": "philadelphia 76ers",
}


def _normalizar_nombre_equipo_nba(nombre: str) -> str:
    txt = unicodedata.normalize("NFKD", str(nombre or "").lower())
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = txt.replace("*", "").strip()
    txt = re.sub(r"\s+", " ", txt)
    return _ALIAS_NBA_CANONICO.get(txt, txt)


def _cargar_nba_advanced(
    ruta_csv: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """
    Lee datos/nba_advanced_2026_27.csv usando csv.reader de Python (evita ParserError
    de pandas cuando columnas finales como Asistencia traen comas de miles sin comillas).
    Toma Equipo/Team, ORtg, DRtg y Ritmo/Pace por posición según el encabezado real.
    Modo fail-closed: lanza ValueError si falta el archivo, el encabezado o 'Promedio de la liga'.
    """
    ruta = ruta_csv or RUTA_NBA_ADVANCED_CSV
    if not ruta.exists() or ruta.stat().st_size == 0:
        raise ValueError(
            f"Falta el archivo de métricas avanzadas NBA: {ruta.name} "
            f"(ruta esperada: {ruta}). Descarga la tabla Advanced Stats desde Basketball-Reference."
        )

    lineas = ruta.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    idx_header = None
    for i, linea in enumerate(lineas):
        l_low = linea.lower()
        if "ortg" in l_low and "drtg" in l_low and ("team" in l_low or "equipo" in l_low):
            idx_header = i
            break
    if idx_header is None:
        raise ValueError(
            f"No se encontró un encabezado válido (Team/Equipo, ORtg, DRtg, Pace/Ritmo) en {ruta.name}."
        )

    sep = ";" if lineas[idx_header].count(";") > lineas[idx_header].count(",") else ","
    reader = csv.reader(lineas[idx_header:], delimiter=sep)
    header = next(reader, None)
    if not header:
        raise ValueError(f"El encabezado de {ruta.name} está vacío.")

    cols_idx = {str(c).replace("\ufeff", "").strip().lower(): idx for idx, c in enumerate(header)}
    idx_team = cols_idx.get("team") if "team" in cols_idx else cols_idx.get("equipo")
    idx_ortg = cols_idx.get("ortg")
    idx_drtg = cols_idx.get("drtg")
    idx_pace = cols_idx.get("pace") if "pace" in cols_idx else cols_idx.get("ritmo")

    if any(i is None for i in (idx_team, idx_ortg, idx_drtg, idx_pace)):
        raise ValueError(
            f"Faltan columnas obligatorias en {ruta.name}. "
            f"Encabezado detectado: {header}."
        )

    max_idx = max(idx_team, idx_ortg, idx_drtg, idx_pace)
    datos: Dict[str, Dict[str, float]] = {}
    liga_ref: Optional[Dict[str, float]] = None

    for row in reader:
        if not row or len(row) <= max_idx:
            continue

        equipo_raw = str(row[idx_team]).replace("*", "").strip()
        eq_low = equipo_raw.lower()
        if not equipo_raw or eq_low in {"nan", "team", "equipo"}:
            continue

        ortg = _num_seguro(row[idx_ortg], float("nan"))
        drtg = _num_seguro(row[idx_drtg], float("nan"))
        pace = _num_seguro(row[idx_pace], float("nan"))
        if not (math.isfinite(ortg) and math.isfinite(drtg) and math.isfinite(pace)):
            continue
        if not (80.0 <= ortg <= 140.0 and 80.0 <= drtg <= 140.0 and 80.0 <= pace <= 120.0):
            continue

        if eq_low in {"league average", "promedio de la liga"}:
            liga_ref = {
                "ortg_liga": float(ortg),
                "pace_liga": float(pace),
            }
            continue

        clave = _normalizar_nombre_equipo_nba(equipo_raw)
        datos[clave] = {
            "ortg": float(ortg),
            "drtg": float(drtg),
            "pace": float(pace),
            "equipo_csv": equipo_raw,
        }

    if not datos:
        raise ValueError(f"No se cargaron equipos válidos desde {ruta.name}.")
    if liga_ref is None:
        raise ValueError(
            f"Falta la fila 'League Average' / 'Promedio de la liga' en {ruta.name}, "
            "necesaria para calcular ortg_liga y pace_liga."
        )

    return datos, liga_ref


def _buscar_avanzadas_equipo(
    adv_map: Dict[str, Dict[str, float]],
    nombre_equipo: str,
) -> Optional[Dict[str, float]]:
    if not adv_map or not nombre_equipo:
        return None
    clave = _normalizar_nombre_equipo_nba(nombre_equipo)
    if clave in adv_map:
        return adv_map[clave]

    # Respaldo por apellido único (ej. "Lakers", "Celtics", "Nuggets")
    tokens = [t for t in re.split(r"\W+", clave) if len(t) >= 4]
    if tokens:
        ultimo = tokens[-1]
        coincidencias = [v for k, v in adv_map.items() if ultimo in k.split()]
        if len(coincidencias) == 1:
            return coincidencias[0]
    return None


def _detectar_deporte_estricto(competicion: str) -> str:
    """Alcance estricto de El Filtro 3P: solo NBA o FUTBOL. Nunca cae en silencio."""
    c = unicodedata.normalize("NFKD", (competicion or "").lower())
    c = "".join(ch for ch in c if not unicodedata.combining(ch)).strip()
    if "nba" in c:
        return "NBA"
    if any(
        k in c
        for k in (
            "futbol", "football", "soccer", "laliga", "la liga", "premier",
            "serie a", "bundesliga", "ligue 1", "champions", "betplay",
            "libertadores", "sudamericana", "europa league", "mundial", "world cup",
        )
    ):
        return "FUTBOL"
    raise ValueError(
        f"Competición fuera del alcance 3P o no reconocida: {competicion!r}. "
        f"Solo se permite NBA o Fútbol."
    )


def _validar_n_simulaciones(n_simulaciones: int) -> int:
    if isinstance(n_simulaciones, bool) or not isinstance(n_simulaciones, (int, np.integer)):
        raise ValueError(f"n_simulaciones debe ser entero. Recibido: {n_simulaciones!r}.")
    n = int(n_simulaciones)
    if not (MIN_SIMULACIONES <= n <= MAX_SIMULACIONES):
        raise ValueError(
            f"n_simulaciones={n} fuera de rango permitido [{MIN_SIMULACIONES}, {MAX_SIMULACIONES}]."
        )
    return n


def _tokens_unicos_equipos(loc_nombre: str, vis_nombre: str) -> Tuple[List[str], List[str]]:
    loc_raw = {t for t in re.split(r"\W+", (loc_nombre or "").lower()) if len(t) >= 3}
    vis_raw = {t for t in re.split(r"\W+", (vis_nombre or "").lower()) if len(t) >= 3}
    stopwords = {"los", "las", "the", "new", "san", "club", "real", "city", "united", "estado", "de"}
    compartidos = (loc_raw & vis_raw) | stopwords
    return sorted(loc_raw - compartidos), sorted(vis_raw - compartidos)


def _contiene_token(texto: str, tokens: List[str]) -> bool:
    return any(re.search(rf"\b{re.escape(t)}\b", texto) for t in tokens)


def _num_seguro(valor: Any, default: float = 0.0) -> float:
    if valor is None or isinstance(valor, bool):
        return default
    try:
        num = float(str(valor).replace(",", "."))
        return default if not math.isfinite(num) else num
    except (TypeError, ValueError):
        return default


def _extraer_dato_obligatorio(
    datos: Dict[str, Any],
    claves: Tuple[str, ...],
    etiqueta: str,
    rango_min: float,
    rango_max: float,
) -> float:
    if not isinstance(datos, dict):
        raise ValueError(f"Falta diccionario de datos para '{etiqueta}'.")
    for k in claves:
        val = datos.get(k)
        if val not in (None, ""):
            num = _num_seguro(val, float("nan"))
            if not math.isfinite(num):
                raise ValueError(f"Valor no numérico para '{etiqueta}' en clave '{k}': {val!r}.")
            if not (rango_min <= num <= rango_max):
                raise ValueError(
                    f"Valor fuera de rango plausible para '{etiqueta}' ({k}={num}). "
                    f"Rango permitido: [{rango_min}, {rango_max}]."
                )
            return num
    raise ValueError(
        f"Dato histórico faltante para '{etiqueta}' (claves puras permitidas: {', '.join(claves)})."
    )


def _calcular_ev_pct(prob_win: float, prob_push: float, cuota: float) -> float:
    if cuota <= 1.0:
        return -100.0
    p_win = max(0.0, min(1.0, prob_win))
    p_push = max(0.0, min(1.0 - p_win, prob_push))
    p_lose = max(0.0, 1.0 - p_win - p_push)
    ev = p_win * (cuota - 1.0) - p_lose
    return round(ev * 100.0, 2)


def construir_fila_bitacora(
    fecha: str,
    deporte: str,
    competicion: str,
    partido: str,
    mercado: str,
    cuota: float,
    prob_modelo_pct: float,
    prob_push_pct: float,
    ev_pct: float,
    decision_3p: str,
    resultado: str = "",
    notas: str = "",
) -> Dict[str, Any]:
    """Fila fija y validada para bitacora.csv: consistencia matemática + stake plano 1.0 + A/B/C."""
    if not (fecha or "").strip():
        raise ValueError("La fecha es obligatoria en la bitácora.")
    dep = (deporte or "").strip().upper()
    if dep not in DEPORTES_VALIDOS_3P:
        raise ValueError(f"Deporte inválido en bitácora: {deporte!r}. Solo se permite NBA o FUTBOL.")
    if not (competicion or "").strip() or not (partido or "").strip() or not (mercado or "").strip():
        raise ValueError("Competicion, Partido y Mercado son obligatorios en la bitácora.")

    d3p = (decision_3p or "").strip().upper()
    if d3p not in DECISIONES_VALIDAS_3P:
        raise ValueError(f"Decisión 3P inválida: {decision_3p!r}. Solo se permite A, B o C.")

    cuota_f = _num_seguro(cuota, float("nan"))
    if not math.isfinite(cuota_f) or not (CUOTA_MIN_3P <= cuota_f <= CUOTA_MAX_3P):
        raise ValueError(f"Cuota inválida para bitácora 3P: {cuota!r}. Debe estar en [{CUOTA_MIN_3P}, {CUOTA_MAX_3P}].")

    p_win_f = _num_seguro(prob_modelo_pct, float("nan"))
    p_push_f = _num_seguro(prob_push_pct, float("nan"))
    ev_f = _num_seguro(ev_pct, float("nan"))
    if not (math.isfinite(p_win_f) and math.isfinite(p_push_f) and math.isfinite(ev_f)):
        raise ValueError("Probabilidad, push y EV deben ser numéricos en la bitácora.")
    if p_win_f < 0.0 or p_push_f < 0.0 or (p_win_f + p_push_f) > 100.01:
        raise ValueError(f"Probabilidades inválidas en bitácora: win={p_win_f}%, push={p_push_f}%.")

    ev_calc = _calcular_ev_pct(p_win_f / 100.0, p_push_f / 100.0, cuota_f)
    if abs(ev_calc - ev_f) > 0.05:
        raise ValueError(
            f"Inconsistencia matemática en bitácora: EV reportado={ev_f:.2f}%, EV calculado={ev_calc:.2f}%."
        )

    return {
        "Fecha": fecha.strip(),
        "Deporte": dep,
        "Competicion": competicion.strip(),
        "Partido": partido.strip(),
        "Mercado": mercado.strip(),
        "Cuota": round(cuota_f, 2),
        "Prob_Modelo_%": round(p_win_f, 2),
        "Prob_Push_%": round(p_push_f, 2),
        "EV_%": round(ev_calc, 2),
        "Stake_Unidades": STAKE_PLANO_3P,
        "Decision_3P": d3p,
        "Resultado": (resultado or "").strip(),
        "Notas": notas,
    }


def simular_partido_hibrido(
    competicion: str,
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    n_simulaciones: int = 15000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n_sim = _validar_n_simulaciones(n_simulaciones)
    deporte = _detectar_deporte_estricto(competicion)
    if deporte == "NBA":
        return _simular_nba(datos_local, datos_visita, cuotas_betplay, n_sim)
    return _simular_futbol(datos_local, datos_visita, cuotas_betplay, n_sim)


def _simular_nba(
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    n_simulaciones: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(42)

    loc_nombre = (datos_local.get("nombre") or datos_local.get("equipo") or "").lower().strip()
    vis_nombre = (datos_visita.get("nombre") or datos_visita.get("equipo") or "").lower().strip()
    loc_tokens, vis_tokens = _tokens_unicos_equipos(loc_nombre, vis_nombre)

    def _es_local(s: str) -> bool:
        return "local" in s or _contiene_token(s, loc_tokens)

    def _es_visita(s: str) -> bool:
        return "visita" in s or _contiene_token(s, vis_tokens)

    # Modo fail-closed: exige datos/nba_advanced_2026_27.csv con Promedio de la liga y ambos equipos.
    adv_map, liga_ref = _cargar_nba_advanced()
    adv_loc = _buscar_avanzadas_equipo(adv_map, loc_nombre)
    adv_vis = _buscar_avanzadas_equipo(adv_map, vis_nombre)

    faltantes = []
    if not adv_loc:
        faltantes.append(f"local='{loc_nombre}'")
    if not adv_vis:
        faltantes.append(f"visita='{vis_nombre}'")
    if faltantes:
        raise ValueError(
            f"No se encontraron métricas avanzadas en {RUTA_NBA_ADVANCED_CSV.name} para: "
            f"{', '.join(faltantes)}. Simulación bloqueada (fail-closed)."
        )

    ortg_liga = liga_ref["ortg_liga"]
    pace_liga = liga_ref["pace_liga"]

    # Fórmula estándar ajustada contra el promedio de la liga
    pace_partido = (adv_loc["pace"] * adv_vis["pace"]) / pace_liga
    eff_loc = adv_loc["ortg"] + adv_vis["drtg"] - ortg_liga
    eff_vis = adv_vis["ortg"] + adv_loc["drtg"] - ortg_liga

    pts_esp_loc = max(PISO_PTS_NBA, eff_loc * pace_partido / 100.0)
    pts_esp_vis = max(PISO_PTS_NBA, eff_vis * pace_partido / 100.0)

    cov = [
        [SIGMA_NBA_PTS**2, CORRELACION_NBA * SIGMA_NBA_PTS * SIGMA_NBA_PTS],
        [CORRELACION_NBA * SIGMA_NBA_PTS * SIGMA_NBA_PTS, SIGMA_NBA_PTS**2],
    ]
    muestras = rng.multivariate_normal([pts_esp_loc, pts_esp_vis], cov, size=n_simulaciones)

    pts_l = np.rint(muestras[:, 0])
    pts_v = np.rint(muestras[:, 1])

    # Prórroga real unificada: mientras haya empate, se juegan 5 minutos extra
    ot_mu_l = pts_esp_loc * FRACCION_PRORROGA_NBA
    ot_mu_v = pts_esp_vis * FRACCION_PRORROGA_NBA
    ot_sigma = SIGMA_NBA_PTS * math.sqrt(FRACCION_PRORROGA_NBA)
    ot_cov = [
        [ot_sigma**2, CORRELACION_NBA * ot_sigma * ot_sigma],
        [CORRELACION_NBA * ot_sigma * ot_sigma, ot_sigma**2],
    ]
    empates = pts_l == pts_v
    while np.any(empates):
        n_emp = int(np.sum(empates))
        ot_pts = np.rint(rng.multivariate_normal([ot_mu_l, ot_mu_v], ot_cov, size=n_emp))
        ot_pts = np.maximum(0.0, ot_pts)
        pts_l[empates] += ot_pts[:, 0]
        pts_v[empates] += ot_pts[:, 1]
        empates = pts_l == pts_v

    diff = pts_l - pts_v
    totales = pts_l + pts_v

    mercados_prob: List[Tuple[str, float, float]] = [
        ("Ganador Local (Incl. Prórroga)", float(np.mean(diff > 0)), 0.0),
        ("Ganador Visita (Incl. Prórroga)", float(np.mean(diff < 0)), 0.0),
    ]

    for nombre_m in (cuotas_betplay or {}).keys():
        if nombre_m in ("Ganador Local (Incl. Prórroga)", "Ganador Visita (Incl. Prórroga)"):
            continue
        nl = str(nombre_m).lower().replace(",", ".")

        if "handicap" in nl or "hándicap" in nl or "spread" in nl:
            nums_h = re.findall(r"[+-]?\d+(?:\.\d+)?", nl)
            if nums_h:
                linea = _num_seguro(nums_h[-1], 0.0)
                es_l = _es_local(nl)
                es_v = _es_visita(nl)
                if es_v and not es_l:
                    adj = -diff + linea
                    mercados_prob.append((nombre_m, float(np.mean(adj > 0)), float(np.mean(adj == 0))))
                elif es_l and not es_v:
                    adj = diff + linea
                    mercados_prob.append((nombre_m, float(np.mean(adj > 0)), float(np.mean(adj == 0))))
                continue

        es_over = any(k in nl for k in ("más de", "mas de", "over"))
        es_under = any(k in nl for k in ("menos de", "under"))
        if es_over or es_under:
            nums = re.findall(r"\d{2,3}(?:\.\d+)?", nl)
            if nums:
                linea_pts = _num_seguro(nums[-1], -1.0)
                es_l = _es_local(nl)
                es_v = _es_visita(nl)
                if es_l and not es_v:
                    serie = pts_l
                elif es_v and not es_l:
                    serie = pts_v
                elif linea_pts >= UMBRAL_TOTAL_NBA_PTS:
                    serie = totales
                else:
                    continue

                if es_over:
                    mercados_prob.append((nombre_m, float(np.mean(serie > linea_pts)), float(np.mean(serie == linea_pts))))
                else:
                    mercados_prob.append((nombre_m, float(np.mean(serie < linea_pts)), float(np.mean(serie == linea_pts))))

    tabla = _construir_tabla_resultados(mercados_prob, cuotas_betplay, loc_nombre, vis_nombre)

    meta: Dict[str, Any] = {
        "motor": "NBA_Advanced_LeagueAdj_v3P",
        "fuente_avanzada": RUTA_NBA_ADVANCED_CSV.name,
        "ortg_liga": ortg_liga,
        "pace_liga": pace_liga,
        "ortg_local": adv_loc["ortg"],
        "drtg_local": adv_loc["drtg"],
        "pace_local": adv_loc["pace"],
        "ortg_visita": adv_vis["ortg"],
        "drtg_visita": adv_vis["drtg"],
        "pace_visita": adv_vis["pace"],
        "pace_proyectado": round(pace_partido, 2),
        "eff_proyectada_local": round(eff_loc, 2),
        "eff_proyectada_visita": round(eff_vis, 2),
        "pts_esperados_local": round(pts_esp_loc, 1),
        "pts_esperados_visita": round(pts_esp_vis, 1),
        "total_proyectado": round(pts_esp_loc + pts_esp_vis, 1),
        "spread_proyectado_local": round(pts_esp_vis - pts_esp_loc, 1),
        "sigma": round(SIGMA_NBA_PTS, 2),
        "correlacion": CORRELACION_NBA,
        "umbral_total_mercado": UMBRAL_TOTAL_NBA_PTS,
    }
    return tabla, meta


def _simular_futbol(
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    n_simulaciones: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(42)

    claves_gf = ("gf_prom", "media_anotada")
    claves_gc = ("gc_prom", "media_recibida")

    gf_l = _extraer_dato_obligatorio(datos_local, claves_gf, "gf_local", 0.1, 6.0)
    gc_l = _extraer_dato_obligatorio(datos_local, claves_gc, "gc_local", 0.1, 6.0)
    gf_v = _extraer_dato_obligatorio(datos_visita, claves_gf, "gf_visita", 0.1, 6.0)
    gc_v = _extraer_dato_obligatorio(datos_visita, claves_gc, "gc_visita", 0.1, 6.0)

    lambda_l = max(PISO_LAMBDA_LOCAL_FUTBOL, (gf_l + gc_v) / 2.0 * FACTOR_LOCAL_FUTBOL)
    lambda_v = max(PISO_LAMBDA_VISITA_FUTBOL, (gf_v + gc_l) / 2.0 * FACTOR_VISITA_FUTBOL)

    goles_l = rng.poisson(lambda_l, size=n_simulaciones)
    goles_v = rng.poisson(lambda_v, size=n_simulaciones)
    totales = goles_l + goles_v
    diff = goles_l - goles_v

    p_loc_win = float(np.mean(goles_l > goles_v))
    p_draw = float(np.mean(goles_l == goles_v))
    p_vis_win = float(np.mean(goles_v > goles_l))

    definiciones: List[Tuple[str, float, float]] = [
        ("Local (1)", p_loc_win, 0.0),
        ("Empate (X)", p_draw, 0.0),
        ("Visita (2)", p_vis_win, 0.0),
        ("DNB Local (Sin Empate)", p_loc_win, p_draw),
        ("DNB Visita (Sin Empate)", p_vis_win, p_draw),
        ("Local Hándicap -0.5", float(np.mean(diff > 0)), 0.0),
        ("Local Hándicap -1.0", float(np.mean(diff > 1)), float(np.mean(diff == 1))),
        ("Local Hándicap +0.5", float(np.mean(diff >= 0)), 0.0),
        ("Local Hándicap +1.0", float(np.mean(diff >= 0)), float(np.mean(diff == -1))),
        ("Visita Hándicap -0.5", float(np.mean(diff < 0)), 0.0),
        ("Visita Hándicap -1.0", float(np.mean(diff < -1)), float(np.mean(diff == -1))),
        ("Visita Hándicap +0.5", float(np.mean(diff <= 0)), 0.0),
        ("Visita Hándicap +1.0", float(np.mean(diff <= 0)), float(np.mean(diff == 1))),
        ("Over 1.5 Goles", float(np.mean(totales > 1.5)), 0.0),
        ("Under 1.5 Goles", float(np.mean(totales < 1.5)), 0.0),
        ("Over 2.5 Goles", float(np.mean(totales > 2.5)), 0.0),
        ("Under 2.5 Goles", float(np.mean(totales < 2.5)), 0.0),
        ("Over 3.5 Goles", float(np.mean(totales > 3.5)), 0.0),
        ("Under 3.5 Goles", float(np.mean(totales < 3.5)), 0.0),
        ("Ambos Marcan (SI)", float(np.mean((goles_l > 0) & (goles_v > 0))), 0.0),
        ("Ambos Marcan (NO)", float(np.mean((goles_l == 0) | (goles_v == 0))), 0.0),
        ("Local Over 0.5 Goles", float(np.mean(goles_l > 0.5)), 0.0),
        ("Local Under 0.5 Goles", float(np.mean(goles_l < 0.5)), 0.0),
        ("Local Over 1.5 Goles", float(np.mean(goles_l > 1.5)), 0.0),
        ("Local Under 1.5 Goles", float(np.mean(goles_l < 1.5)), 0.0),
        ("Visita Over 0.5 Goles", float(np.mean(goles_v > 0.5)), 0.0),
        ("Visita Under 0.5 Goles", float(np.mean(goles_v < 0.5)), 0.0),
        ("Visita Over 1.5 Goles", float(np.mean(goles_v > 1.5)), 0.0),
        ("Visita Under 1.5 Goles", float(np.mean(goles_v < 1.5)), 0.0),
    ]

    loc_nombre = (datos_local.get("nombre") or datos_local.get("equipo") or "").lower().strip()
    vis_nombre = (datos_visita.get("nombre") or datos_visita.get("equipo") or "").lower().strip()

    tabla = _construir_tabla_resultados(definiciones, cuotas_betplay, loc_nombre, vis_nombre)

    meta = {
        "motor": "Fútbol_Poisson_v3P",
        "goles_esperados_local": round(lambda_l, 2),
        "goles_esperados_visita": round(lambda_v, 2),
        "goles_esperados_totales": round(lambda_l + lambda_v, 2),
        "factor_local": FACTOR_LOCAL_FUTBOL,
        "factor_visita": FACTOR_VISITA_FUTBOL,
        "piso_lambda_local": PISO_LAMBDA_LOCAL_FUTBOL,
        "piso_lambda_visita": PISO_LAMBDA_VISITA_FUTBOL,
    }
    return tabla, meta


def _construir_tabla_resultados(
    mercados_prob: List[Tuple[str, float, float]],
    cuotas_betplay: Dict[str, float],
    loc_nombre: str,
    vis_nombre: str,
) -> List[Dict[str, Any]]:
    tabla: List[Dict[str, Any]] = []
    for nombre, p_win, p_push in mercados_prob:
        p_win_c = max(0.0, min(1.0, float(p_win)))
        p_push_c = max(0.0, min(1.0 - p_win_c, float(p_push)))
        p_lose_c = max(0.0, 1.0 - p_win_c - p_push_c)

        cuota_justa = round((1.0 - p_push_c) / p_win_c, 2) if p_win_c > 0.0 else ""

        cuota_bp = _num_seguro(_buscar_cuota_flexible(nombre, cuotas_betplay, loc_nombre, vis_nombre), 0.0)
        if cuota_bp > 1.0:
            prob_imp_pct = round(100.0 / cuota_bp, 2)
            ev_pct = _calcular_ev_pct(p_win_c, p_push_c, cuota_bp)
        else:
            prob_imp_pct = ""
            ev_pct = ""
            cuota_bp = 0.0

        tabla.append({
            "Mercado": nombre,
            "Prob_Modelo_%": round(p_win_c * 100.0, 2),
            "Prob_Push_%": round(p_push_c * 100.0, 2),
            "Prob_Lose_%": round(p_lose_c * 100.0, 2),
            "Prob_Implicita_%": prob_imp_pct,
            "Cuota_Justa": cuota_justa,
            "Cuota_BetPlay": cuota_bp if cuota_bp > 1.0 else "",
            "EV_%": ev_pct,
        })
    return tabla


def cargar_matriz(ruta_csv: str = "") -> pd.DataFrame:
    """Carga matriz_rendimiento.csv sin renombrar ni normalizar columnas a escondidas."""
    ruta = Path(ruta_csv) if ruta_csv else Path(__file__).resolve().parent.parent / "datos" / "matriz_rendimiento.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la matriz en {ruta}")
    with open(ruta, "r", encoding="utf-8-sig") as f:
        linea1 = f.readline()
    sep = ";" if ";" in linea1 else ","
    df = pd.read_csv(ruta, sep=sep, encoding="utf-8-sig")
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]
    return df


def ejecutar_simulacion_montecarlo(
    competicion: str,
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    n_simulaciones: int = 15000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    return simular_partido_hibrido(competicion, datos_local, datos_visita, cuotas_betplay, n_simulaciones)


def _buscar_cuota_flexible(
    nombre_mercado: str,
    cuotas_betplay: dict,
    eq_local: str = "",
    eq_visita: str = "",
):
    if not cuotas_betplay or not nombre_mercado:
        return None
    if nombre_mercado in cuotas_betplay:
        return cuotas_betplay[nombre_mercado]

    def _norm(s: str) -> str:
        s = unicodedata.normalize("NFKD", str(s).lower())
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        s = s.replace("más de", "mas de").replace("over", "mas de").replace("under", "menos de")
        s = s.replace("pts", "puntos").replace("prorroga", "pro")
        s = re.sub(r"[^a-z0-9.,+\-\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    nm = _norm(nombre_mercado)
    norm_map: Dict[str, Any] = {}
    for k, v in cuotas_betplay.items():
        nk = _norm(k)
        if nk not in norm_map:
            norm_map[nk] = v
    if nm in norm_map:
        return norm_map[nm]

    loc_tokens, vis_tokens = _tokens_unicos_equipos(_norm(eq_local), _norm(eq_visita))

    def _menciona_local(nk: str) -> bool:
        return "local" in nk or _contiene_token(nk, loc_tokens)

    def _menciona_visita(nk: str) -> bool:
        return "visita" in nk or _contiene_token(nk, vis_tokens)

    if "ganador local" in nm or "local (1)" in nm or nm in ("local", "1"):
        for nk, v in norm_map.items():
            if nk in ("ganador local", "local (1)", "local", "1", "1x2 1", "gana local"):
                return v
    if "ganador visita" in nm or "visita (2)" in nm or nm in ("visita", "2"):
        for nk, v in norm_map.items():
            if nk in ("ganador visita", "visita (2)", "visita", "2", "1x2 2", "gana visita"):
                return v
    if ("empate" in nm and "sin empate" not in nm) or "(x)" in nm or nm == "x":
        for nk, v in norm_map.items():
            if ("empate" in nk and "sin empate" not in nk) or "(x)" in nk or nk == "x":
                return v

    if "dnb local" in nm:
        for nk, v in norm_map.items():
            if ("sin empate" in nk or "dnb" in nk) and _menciona_local(nk) and not _menciona_visita(nk):
                return v
    if "dnb visita" in nm:
        for nk, v in norm_map.items():
            if ("sin empate" in nk or "dnb" in nk) and _menciona_visita(nk) and not _menciona_local(nk):
                return v

    # Hándicaps: coincidencia estricta de valor Y signo (+1.0 != -1.0 != 1.0)
    es_handicap = "handicap" in nm
    nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", nm)
    if nums:
        num_str = nums[-1].replace(",", ".")
        coincidencias: List[Tuple[str, Any]] = []
        es_equipo_local = nm.startswith("local ")
        es_equipo_visita = nm.startswith("visita ")

        for nk, v in norm_map.items():
            k_nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", nk)
            if not k_nums:
                continue
            k_num_str = k_nums[-1].replace(",", ".")
            if es_handicap:
                if k_num_str != num_str:
                    continue
                if es_equipo_local and _menciona_local(nk) and not _menciona_visita(nk):
                    coincidencias.append((nk, v))
                elif es_equipo_visita and _menciona_visita(nk) and not _menciona_local(nk):
                    coincidencias.append((nk, v))
            elif ("mas de" in nm and "mas de" in nk) or ("menos de" in nm and "menos de" in nk):
                if abs(_num_seguro(k_num_str, -999.0) - _num_seguro(num_str, -888.0)) > 1e-6:
                    continue
                if es_equipo_local:
                    if _menciona_local(nk) and not _menciona_visita(nk):
                        coincidencias.append((nk, v))
                elif es_equipo_visita:
                    if _menciona_visita(nk) and not _menciona_local(nk):
                        coincidencias.append((nk, v))
                else:
                    if not _menciona_local(nk) and not _menciona_visita(nk):
                        coincidencias.append((nk, v))

        if len(coincidencias) > 1:
            raise ValueError(
                f"Ambigüedad al emparejar cuota para '{nombre_mercado}': "
                f"{[c[0] for c in coincidencias]}"
            )
        if len(coincidencias) == 1:
            return coincidencias[0][1]

    return None


# ==============================================================================
# FILTRO 3P (Paso 1: Rango 1.70 - 2.15 + EV+ verificado + Top-K por familia)
# ==============================================================================

def _parsear_ev_numerico(fila: Dict[str, Any]) -> Optional[float]:
    """Lee EV_% primero, valida que sea numérico y devuelve float o None."""
    valor = fila.get("EV_%")
    if valor is None or isinstance(valor, bool):
        return None
    if isinstance(valor, (int, float)):
        return float(valor) if math.isfinite(float(valor)) else None
    if isinstance(valor, str):
        limpio = valor.strip().replace("%", "").replace("+", "").replace(",", ".")
        try:
            num = float(limpio)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def _clave_agrupacion_3p(cand: Dict[str, str]) -> str:
    """
    Genera la clave única de agrupamiento para no mezclar apuestas opuestas:
    - HANDICAP -> HANDICAP_LOCAL / HANDICAP_VISITA
    - MONEYLINE -> MONEYLINE_LOCAL / MONEYLINE_VISITA
    - Totales -> TOTAL_EQUIPO_LOCAL / TOTAL_EQUIPO_VISITA / TOTAL_PARTIDO
    """
    familia = cand.get("familia", "")
    equipo_ref = cand.get("equipo_ref", "")
    if familia in ("HANDICAP", "MONEYLINE") and equipo_ref in ("LOCAL", "VISITA"):
        return f"{familia}_{equipo_ref}"
    return familia


def _obtener_candidatos_3p_ordenados(tabla: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Valida matemáticamente cada fila de la tabla de Monte Carlo:
    - Recalcula EV% desde Prob_Modelo_%, Prob_Push_% y Cuota_BetPlay
    - Cuota en [1.70, 2.15] y EV% >= 0.01
    - Devuelve la lista completa ordenada descendente por EV%
    """
    candidatos: List[Dict[str, Any]] = []
    for fila in (tabla or []):
        cuota = _num_seguro(fila.get("Cuota_BetPlay"), 0.0)
        if cuota <= 1.0:
            continue
        p_win_raw = fila.get("Prob_Modelo_%")
        p_push_raw = fila.get("Prob_Push_%", 0.0)
        ev_raw = fila.get("EV_%")
        if p_win_raw in ("", None) or ev_raw in ("", None):
            continue

        p_win = _num_seguro(p_win_raw, -1.0) / 100.0
        p_push = _num_seguro(p_push_raw, 0.0) / 100.0
        ev_rep = _num_seguro(ev_raw, -999.0)
        ev_calc = _calcular_ev_pct(p_win, p_push, cuota)
        if abs(ev_calc - ev_rep) > 0.05:
            raise ValueError(
                f"EV inconsistente en '{fila.get('Mercado', '')}': "
                f"reportado={ev_rep:.2f}%, calculado={ev_calc:.2f}%."
            )

        if CUOTA_MIN_3P <= cuota <= CUOTA_MAX_3P and ev_calc >= EV_MIN_3P_PCT:
            f_out = dict(fila)
            f_out["EV_%"] = ev_calc
            candidatos.append(f_out)

    candidatos.sort(key=lambda x: _num_seguro(x.get("EV_%"), -999.0), reverse=True)
    return candidatos


def filtrar_3p_candidatos(tabla: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Retrocompatible: mantiene exactamente el comportamiento histórico
    (máximo 1 pick por partido, el de mayor EV%).
    """
    candidatos = _obtener_candidatos_3p_ordenados(tabla)
    return [candidatos[0]] if candidatos else []


def seleccionar_top3_por_familia(
    candidatos_ev_plus: List[Dict[str, Any]],
    local: str,
    visita: str,
    k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Recibe candidatos que ya pasaron filtros duros (cuota, EV_%, prob mínima).
    - Valida k entre 1 y 5.
    - Lee y ordena descendente por EV_%.
    - Salta equipo_ref == 'AMBIGUO'.
    - Agrupa máximo 1 por clave_agrupacion_3p (HANDICAP/MONEYLINE por lado).
    - Devuelve Top-K con clave_agrupacion_3p etiquetada.
    """
    k_valido = max(1, min(5, int(k)))

    validos_con_ev: List[Tuple[float, Dict[str, Any]]] = []
    for fila in (candidatos_ev_plus or []):
        ev_val = _parsear_ev_numerico(fila)
        if ev_val is None:
            continue
        validos_con_ev.append((ev_val, fila))

    validos_con_ev.sort(key=lambda item: item[0], reverse=True)

    mejores_por_clave: Dict[str, Dict[str, Any]] = {}
    for ev_val, fila in validos_con_ev:
        mercado_txt = str(fila.get("Mercado") or fila.get("mercado") or "").strip()
        if not mercado_txt:
            continue

        cand = clasificar_candidato(mercado_txt, local, visita)
        familia = cand["familia"]
        equipo_ref = cand["equipo_ref"]

        if familia not in FAMILIAS_3P or equipo_ref == "AMBIGUO":
            continue

        clave = _clave_agrupacion_3p(cand)
        if clave in mejores_por_clave:
            continue

        fila_con_meta = dict(fila)
        fila_con_meta["EV_%"] = ev_val
        fila_con_meta["familia_3p"] = familia
        fila_con_meta["equipo_ref_3p"] = equipo_ref
        fila_con_meta["direccion_3p"] = cand["direccion"]
        fila_con_meta["clave_agrupacion_3p"] = clave
        mejores_por_clave[clave] = fila_con_meta

        if len(mejores_por_clave) >= k_valido:
            break

    return list(mejores_por_clave.values())


def filtrar_3p_top3(
    tabla: List[Dict[str, Any]],
    local: str,
    visita: str,
    k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Punto de entrada directo desde la tabla de Monte Carlo:
    1. Valida EV% y aplica rango 1.70 - 2.15 + EV% >= 0.01.
    2. Selecciona Top-K diversificado por clave_agrupacion_3p.
    """
    candidatos = _obtener_candidatos_3p_ordenados(tabla)
    return seleccionar_top3_por_familia(candidatos, local, visita, k=k)


def aplicar_compuerta_3p(decision_contexto: str) -> Dict[str, Any]:
    """Compuerta vigente de El Filtro 3P: B (1.0 u) y C (0.5 u) pasan; A (0.0 u) no pasa."""
    d = (decision_contexto or "").strip().upper()
    if d == "B":
        return {"pasa": True, "estado": "APROBADO", "decision": "B", "stake_unidades": 1.0, "motivo": "Contexto limpio."}
    if d == "C":
        return {"pasa": True, "estado": "APROBADO_CON_RIESGO", "decision": "C", "stake_unidades": 0.5, "motivo": "Riesgo controlado (0.5 u)."}
    return {"pasa": False, "estado": "NO PASA", "decision": "A", "stake_unidades": 0.0, "motivo": "Veto por baja crítica o asimetría."}