import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Integración Módulo 1 (Calibración por deporte: NBA vs Fútbol)
from lector_cuotas import calibrar_probabilidad, calibrar_proyeccion


def es_baloncesto(competicion: str) -> bool:
    c = (competicion or "").lower()
    return any(
        k in c
        for k in ("nba", "baloncesto", "basketball", "euroliga", "euroleague", "wnba", "acb", "fiba")
    )


def _es_euroliga_o_fiba(competicion: str) -> bool:
    c = (competicion or "").lower()
    return any(
        k in c
        for k in ("euroliga", "euroleague", "eurocup", "fiba", "champions league basketball", "acb")
    )


def normal_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0.0 or not math.isfinite(sigma):
        return 1.0 if x >= mu else 0.0
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))


def _tokens_unicos_equipos(loc_nombre: str, vis_nombre: str) -> Tuple[List[str], List[str]]:
    loc_raw = {t for t in re.split(r"\W+", (loc_nombre or "").lower()) if len(t) >= 3}
    vis_raw = {t for t in re.split(r"\W+", (vis_nombre or "").lower()) if len(t) >= 3}
    stopwords = {"los", "las", "the", "new", "san", "club", "real", "city", "united", "estado", "de"}
    compartidos = (loc_raw & vis_raw) | stopwords
    loc_uniq = sorted(loc_raw - compartidos)
    vis_uniq = sorted(vis_raw - compartidos)
    return loc_uniq, vis_uniq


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


def clasificar_origen_bitacora(modo_activo: str) -> str:
    m = (modo_activo or "").strip().lower()
    if "backtest" in m:
        return "AXIOM Backtest"
    if any(k in m for k in ("axiom", "bet2invest", "quant")):
        return "AXIOM Quant"
    return "Bitácora (BetPlay)"


def construir_fila_bitacora(
    modo_activo: str,
    competicion: str,
    partido: str,
    mercado: str,
    cuota: float,
    prob_modelo: float,
    ev_pct: Any,
    stake_pct: float,
    estado_veredicto: str,
    notas: str = "",
) -> Dict[str, Any]:
    origen = clasificar_origen_bitacora(modo_activo)
    ev_num = _num_seguro(ev_pct, 0.0) if ev_pct not in ("", None) else ""
    return {
        "Origen": origen,
        "Modo_Ejecucion": modo_activo,
        "Competicion": competicion,
        "Partido": partido,
        "Mercado": mercado,
        "Cuota": round(float(cuota), 2) if _num_seguro(cuota, 0.0) > 0 else "",
        "Prob_Modelo_%": round(float(prob_modelo), 2) if _num_seguro(prob_modelo, 0.0) > 0 else "",
        "EV_%": round(ev_num, 2) if ev_num != "" else "",
        "Stake_%": round(_num_seguro(stake_pct, 0.0), 2),
        "Estado_Veredicto": estado_veredicto,
        "Notas": notas,
    }


def evaluar_riesgo_cruzado_under(
    mercado: str,
    bajas_local: List[Any],
    bajas_visita: List[Any],
) -> Dict[str, Any]:
    ml = (mercado or "").lower()
    if not any(k in ml for k in ("menos de", "under")):
        return {"bloquear": False, "nivel": "OK", "motivo": ""}

    def _anclas_fuera(bajas: List[Any]) -> List[str]:
        encontrados: List[str] = []
        for b in (bajas or []):
            if isinstance(b, dict):
                estado = str(b.get("estado", b.get("status", ""))).lower()
                imp = str(b.get("impacto", "")).lower()
                rol = str(b.get("perfil", b.get("rol", b.get("posicion", "")))).lower()
                nombre = str(b.get("jugador", b.get("nombre", "Jugador"))).strip()
            else:
                txt = str(b).lower()
                estado, imp, rol, nombre = txt, txt, txt, str(b).strip()

            es_fuera = any(w in estado for w in ("out", "fuera", "confirmado out", "descartado"))
            es_alto = any(w in imp for w in ("alto", "alta", "estrella", "star", "clave", "all-star", "mvp"))
            es_def = any(w in rol for w in ("defens", "pivot", "pívot", "center", "protector", "rim"))
            if es_fuera and es_alto and es_def:
                encontrados.append(nombre)
        return encontrados

    anclas = _anclas_fuera(bajas_local) + _anclas_fuera(bajas_visita)
    if anclas:
        return {
            "bloquear": True,
            "nivel": "VETO",
            "motivo": f"Baja defensiva ancla confirmada OUT ({', '.join(anclas)}).",
        }
    return {
        "bloquear": False,
        "nivel": "ADVERTENCIA",
        "motivo": "Sin baja defensiva ancla OUT confirmada; revisar dudas/rotación sin veto automático.",
    }


def simular_partido_hibrido(
    competicion: str,
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    inteligencia: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    movimientos: Dict[str, str],
    ajuste_ataque_local: float = 1.0,
    ajuste_ataque_visita: float = 1.0,
    n_simulaciones: int = 15000,
    ajuste_defensa_local: float = 1.0,
    ajuste_defensa_visita: float = 1.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n_sim = max(1000, int(_num_seguro(n_simulaciones, 15000)))
    if es_baloncesto(competicion):
        return _simular_nba(
            datos_local,
            datos_visita,
            inteligencia,
            cuotas_betplay,
            movimientos,
            _num_seguro(ajuste_ataque_local, 1.0),
            _num_seguro(ajuste_ataque_visita, 1.0),
            n_sim,
            _num_seguro(ajuste_defensa_local, 1.0),
            _num_seguro(ajuste_defensa_visita, 1.0),
            competicion=competicion,
        )
    return _simular_futbol(
        datos_local,
        datos_visita,
        inteligencia,
        cuotas_betplay,
        movimientos,
        _num_seguro(ajuste_ataque_local, 1.0),
        _num_seguro(ajuste_ataque_visita, 1.0),
        n_sim,
        _num_seguro(ajuste_defensa_local, 1.0),
        _num_seguro(ajuste_defensa_visita, 1.0),
    )


def _extraer_lineas_referencia_nba(
    cuotas_betplay: Dict[str, float],
    loc_tokens: List[str] | None = None,
    vis_tokens: List[str] | None = None,
) -> Tuple[Any, Any]:
    lineas_total: List[float] = []
    handicap_local = None
    loc_tokens = loc_tokens or []
    vis_tokens = vis_tokens or []

    for k in (cuotas_betplay or {}).keys():
        kl = str(k).lower()
        es_tot = any(w in kl for w in ("más de", "mas de", "menos de", "over", "under"))
        es_hcp = ("handicap" in kl or "hándicap" in kl or "spread" in kl)

        if es_tot:
            nums = re.findall(r"\d{2,3}(?:[.,]\d+)?", kl)
            if nums:
                val = _num_seguro(nums[-1], -1.0)
                if 120.0 < val < 280.0:
                    lineas_total.append(val)
        elif es_hcp and handicap_local is None:
            es_loc = "local" in kl or _contiene_token(kl, loc_tokens)
            es_vis = "visita" in kl or _contiene_token(kl, vis_tokens)
            if es_loc and not es_vis:
                nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", kl)
                if nums:
                    val = _num_seguro(nums[-1], 999.0)
                    if abs(val) < 40.0:
                        handicap_local = val

    linea_total = float(np.median(lineas_total)) if lineas_total else None
    return linea_total, handicap_local


def _calcular_impacto_bajas_nba(bajas: List[Any]) -> Tuple[float, float, float]:
    pen_ataque = 0.0
    boost_rival = 0.0
    incertidumbre_extra = 0.0

    frases_negativas = (
        "sin bajas", "sin lesion", "sin lesión", "no hay bajas",
        "ninguna baja", "no injuries", "healthy", "completo", "none",
    )

    for b in (bajas or []):
        if isinstance(b, dict):
            if b.get("baja") is False or b.get("disponible") is True:
                continue
            estado_raw = str(b.get("estado", b.get("status", ""))).strip().lower()
            imp = str(b.get("impacto", "")).lower()
            perfil = str(b.get("perfil", b.get("rol", b.get("posicion", "")))).lower()
            nombre_raw = str(b.get("jugador", b.get("nombre", ""))).lower()
            if any(fn in f"{nombre_raw} {estado_raw}" for fn in frases_negativas):
                continue

            if not estado_raw:
                factor_disponibilidad = 1.0
            elif re.search(r"\b(out|fuera|baja|lesion|lesión|lesionado|lesionada|injured)\b", estado_raw):
                factor_disponibilidad = 1.0
            elif re.search(r"\b(questionable|doubtful|gtd|duda)\b", estado_raw):
                factor_disponibilidad = 0.35
            elif re.search(r"\b(probable)\b", estado_raw):
                factor_disponibilidad = 0.10
            else:
                continue
        else:
            txt = str(b).strip().lower()
            if not txt or any(fn in txt for fn in frases_negativas):
                continue
            imp = txt
            perfil = txt
            if re.search(r"\b(out|fuera|baja|lesion|lesión|lesionado|lesionada|injured)\b", txt):
                factor_disponibilidad = 1.0
            elif re.search(r"\b(questionable|doubtful|gtd|duda)\b", txt):
                factor_disponibilidad = 0.35
            elif re.search(r"\b(probable)\b", txt):
                factor_disponibilidad = 0.10
            else:
                continue

        if any(k in imp for k in ("alto", "alta", "estrella", "star", "clave", "all-star", "mvp")):
            peso_base = 0.032
            inc_base = 0.10
        elif any(k in imp for k in ("medio", "media", "rotacion", "rotación", "titular")):
            peso_base = 0.014
            inc_base = 0.04
        elif any(k in imp for k in ("bajo", "banca", "bench", "reserva", "suplente")):
            peso_base = 0.003
            inc_base = 0.00
        else:
            peso_base = 0.009
            inc_base = 0.02

        peso = peso_base * factor_disponibilidad
        incertidumbre_extra += inc_base * factor_disponibilidad

        es_defensivo = any(k in perfil for k in ("defens", "pivot", "pívot", "center", "protector", "rim", "bloqueo"))
        es_ofensivo = any(k in perfil for k in ("ofens", "anotad", "scorer", "playmaker", "base", "creador", "pg", "sg"))

        if es_defensivo and not es_ofensivo:
            pen_ataque += peso * 0.35
            boost_rival += peso * 0.65
        elif es_ofensivo and not es_defensivo:
            pen_ataque += peso
        else:
            pen_ataque += peso * 0.80
            boost_rival += peso * 0.20

    return min(0.08, pen_ataque), min(0.05, boost_rival), min(0.25, incertidumbre_extra)


def _buscar_cuota_opuesta_simple(
    nombre_mercado: str,
    cuotas_betplay: Dict[str, float],
    eq_local: str = "",
    eq_visita: str = "",
) -> float | None:
    if not cuotas_betplay or not nombre_mercado:
        return None
    m = str(nombre_mercado).strip()
    ml = m.lower()
    candidata = None

    if "ganador local" in ml:
        candidata = "Ganador Visita (Incl. Prórroga)"
    elif "ganador visita" in ml:
        candidata = "Ganador Local (Incl. Prórroga)"
    elif ml == "ambos marcan (si)":
        candidata = "Ambos Marcan (NO)"
    elif ml == "ambos marcan (no)":
        candidata = "Ambos Marcan (SI)"
    elif "over" in ml:
        candidata = re.sub(r"\bover\b", "Under", m, flags=re.IGNORECASE)
    elif "under" in ml:
        candidata = re.sub(r"\bunder\b", "Over", m, flags=re.IGNORECASE)
    elif "más de" in ml or "mas de" in ml:
        candidata = re.sub(r"\bm[aá]s de\b", "Menos de", m, flags=re.IGNORECASE)
    elif "menos de" in ml:
        candidata = re.sub(r"\bmenos de\b", "Más de", m, flags=re.IGNORECASE)

    if not candidata:
        return None
    val = _buscar_cuota_flexible(candidata, cuotas_betplay, eq_local, eq_visita)
    num = _num_seguro(val, 0.0)
    return num if num > 1.0 else None


def _calibrar_fila_segura(
    prob_cruda_pct: float,
    cuota_bp: float,
    deporte: str,
    cuotas_betplay: Dict[str, float],
    nombre_mercado: str,
    loc_nombre: str,
    vis_nombre: str,
) -> Tuple[float, float | None, float, Any]:
    cuota_op = _buscar_cuota_opuesta_simple(nombre_mercado, cuotas_betplay, loc_nombre, vis_nombre)
    try:
        prob_cal_pct, prob_imp_pct, cuota_justa, ev_pct = calibrar_probabilidad(
            prob_modelo_cruda=prob_cruda_pct,
            cuota_betplay=cuota_bp,
            deporte=deporte,
            cuota_opuesta=cuota_op,
        )
        return prob_cal_pct, prob_imp_pct, cuota_justa, ev_pct
    except ValueError:
        prob_fallback = round(prob_cruda_pct, 1)
        cuota_justa_fb = round(100.0 / max(prob_fallback, 1.0), 2)
        return prob_fallback, None, cuota_justa_fb, ""


def _simular_nba(
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    inteligencia: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    movimientos: Dict[str, str],
    ajuste_ataque_local: float,
    ajuste_ataque_visita: float,
    n_simulaciones: int,
    ajuste_defensa_local: float = 1.0,
    ajuste_defensa_visita: float = 1.0,
    competicion: str = "NBA",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(42)
    avisos_datos: List[str] = []

    es_euro = _es_euroliga_o_fiba(competicion)
    base_pts_default = 82.0 if es_euro else 114.0
    umbral_norm_pts = 120.0 if es_euro else 160.0
    ventaja_local_pts = 1.0 if es_euro else 1.2
    sigma_base = 9.5 if es_euro else 13.0
    umbral_total_mercado = 115.0 if es_euro else 160.0

    def _norm_pts_basket(val, etiqueta: str, default: float) -> float:
        v = _num_seguro(val, default)
        if v > umbral_norm_pts:
            pj_est = max(1.0, round(v / default))
            v_norm = v / pj_est
            avisos_datos.append(f"{etiqueta}={v:.1f} normalizado a {v_norm:.1f} (pj_est={int(pj_est)})")
            return v_norm
        return v

    pf_loc = _norm_pts_basket(
        datos_local.get("indice_ataque_local") or datos_local.get("gf_hibrido") or datos_local.get("gf_prom"),
        "pf_loc",
        base_pts_default,
    )
    pc_loc = _norm_pts_basket(
        datos_local.get("indice_defensa_local") or datos_local.get("gc_hibrido") or datos_local.get("gc_prom"),
        "pc_loc",
        base_pts_default,
    )
    pf_vis = _norm_pts_basket(
        datos_visita.get("indice_ataque_visita") or datos_visita.get("gf_hibrido") or datos_visita.get("gf_prom"),
        "pf_vis",
        base_pts_default,
    )
    pc_vis = _norm_pts_basket(
        datos_visita.get("indice_defensa_visita") or datos_visita.get("gc_hibrido") or datos_visita.get("gc_prom"),
        "pc_vis",
        base_pts_default,
    )

    intel_dict = inteligencia if isinstance(inteligencia, dict) else {}
    intel_loc = intel_dict.get("local") if isinstance(intel_dict.get("local"), dict) else {}
    intel_vis = intel_dict.get("visita") if isinstance(intel_dict.get("visita"), dict) else {}

    loc_nombre = (datos_local.get("nombre") or datos_local.get("equipo") or intel_loc.get("nombre") or "").lower().strip()
    vis_nombre = (datos_visita.get("nombre") or datos_visita.get("equipo") or intel_vis.get("nombre") or "").lower().strip()
    loc_tokens, vis_tokens = _tokens_unicos_equipos(loc_nombre, vis_nombre)

    def _es_local(s: str) -> bool:
        return "local" in s or _contiene_token(s, loc_tokens)

    def _es_visita(s: str) -> bool:
        return "visita" in s or _contiene_token(s, vis_tokens)

    # 1. Penalización acotada de bajas desde inteligencia (sin duplicar anclaje de mercado)
    pen_bajas_loc = max(0.0, min(6.0, _num_seguro(intel_dict.get("penalizacion_bajas_local_pts"), 0.0)))
    pen_bajas_vis = max(0.0, min(6.0, _num_seguro(intel_dict.get("penalizacion_bajas_visita_pts"), 0.0)))
    pen_ataque_loc = round(pen_bajas_loc / max(base_pts_default, 1.0), 4)
    pen_ataque_vis = round(pen_bajas_vis / max(base_pts_default, 1.0), 4)
    boost_rival_desde_loc = 0.0
    boost_rival_desde_vis = 0.0
    inc_loc = min(0.20, pen_ataque_loc * 1.5)
    inc_vis = min(0.20, pen_ataque_vis * 1.5)

    # 2. Base estadística pura (multiplicadores *, acotados para evitar explosión)
    mult_atq_l = max(0.80, min(1.20, ajuste_ataque_local))
    mult_def_v = max(0.80, min(1.20, ajuste_defensa_visita))
    mult_atq_v = max(0.80, min(1.20, ajuste_ataque_visita))
    mult_def_l = max(0.80, min(1.20, ajuste_defensa_local))

    pts_esp_loc = max(
        50.0,
        ((pf_loc + pc_vis) / 2.0 + ventaja_local_pts) * mult_atq_l * mult_def_v - pen_bajas_loc,
    )
    pts_esp_vis = max(
        50.0,
        ((pf_vis + pc_loc) / 2.0 - ventaja_local_pts) * mult_atq_v * mult_def_l - pen_bajas_vis,
    )

    # 3. Anclaje 100% Pinnacle (si viene disponible desde The Odds API)
    pin_total = _num_seguro(intel_dict.get("pinnacle_total"), 0.0)
    if 120.0 < pin_total < 280.0:
        pin_spread = _num_seguro(intel_dict.get("pinnacle_spread_local"), 999.0)
        if abs(pin_spread) >= 40.0:
            pin_spread = pts_esp_vis - pts_esp_loc
        pts_esp_loc = max(50.0, ((pin_total - pin_spread) / 2.0) * mult_atq_l * mult_def_v)
        pts_esp_vis = max(50.0, ((pin_total + pin_spread) / 2.0) * mult_atq_v * mult_def_l)
        avisos_datos.append(f"Anclado 100% a Pinnacle (Total={pin_total:.1f}, Spread_Loc={pin_spread:+.1f})")

    sigma_loc = sigma_base * (1.0 + inc_loc)
    sigma_vis = sigma_base * (1.0 + inc_vis)
    cov = [
        [sigma_loc**2, 0.22 * sigma_loc * sigma_vis],
        [0.22 * sigma_loc * sigma_vis, sigma_vis**2],
    ]
    muestras = rng.multivariate_normal([pts_esp_loc, pts_esp_vis], cov, size=n_simulaciones)

    pts_l = muestras[:, 0]
    pts_v = muestras[:, 1]
    diff = pts_l - pts_v
    totales = pts_l + pts_v

    prob_loc = float(np.mean(diff > 0.5) + 0.52 * np.mean(np.abs(diff) <= 0.5))
    prob_vis = 1.0 - prob_loc

    mercados_prob: List[Tuple[str, float]] = [
        ("Ganador Local (Incl. Prórroga)", prob_loc),
        ("Ganador Visita (Incl. Prórroga)", prob_vis),
    ]

    for nombre_m in (cuotas_betplay or {}).keys():
        if nombre_m in ("Ganador Local (Incl. Prórroga)", "Ganador Visita (Incl. Prórroga)"):
            continue
        nl = str(nombre_m).lower()

        if "handicap" in nl or "hándicap" in nl or "spread" in nl:
            nums_h = re.findall(r"[+-]?\d+(?:[.,]\d+)?", nl)
            if nums_h:
                linea = _num_seguro(nums_h[-1], 0.0)
                es_l = _es_local(nl)
                es_v = _es_visita(nl)
                if es_v and not es_l:
                    mercados_prob.append((nombre_m, float(np.mean((-diff + linea) > 0))))
                elif es_l and not es_v:
                    mercados_prob.append((nombre_m, float(np.mean((diff + linea) > 0))))
                continue

        if "margen" in nl or re.search(r"\d+\s*-\s*\d+", nl) or "26 o más" in nl or "26 o mas" in nl or "26+" in nl:
            es_l = _es_local(nl)
            es_v = _es_visita(nl)
            if es_l and not es_v:
                cond_equipo = diff > 0
            elif es_v and not es_l:
                cond_equipo = diff < 0
            else:
                cond_equipo = np.ones_like(diff, dtype=bool)

            m_rango = re.search(r"(\d+)\s*-\s*(\d+)", nl)
            if m_rango:
                lo, hi = float(m_rango.group(1)), float(m_rango.group(2))
                prob_m = float(np.mean(cond_equipo & (np.abs(diff) >= lo - 0.5) & (np.abs(diff) <= hi + 0.5)))
                mercados_prob.append((nombre_m, prob_m))
                continue

            m_plus = re.search(r"(\d+)\s*(?:\+|o más|o mas)", nl)
            if m_plus:
                lo = float(m_plus.group(1))
                prob_m = float(np.mean(cond_equipo & (np.abs(diff) >= lo - 0.5)))
                mercados_prob.append((nombre_m, prob_m))
                continue

        es_over = any(k in nl for k in ("más de", "mas de", "over"))
        es_under = any(k in nl for k in ("menos de", "under"))
        if es_over or es_under:
            nums = re.findall(r"\d{2,3}(?:[.,]\d+)?", nombre_m)
            if nums:
                linea_pts = _num_seguro(nums[-1], -1.0)
                es_l = _es_local(nl)
                es_v = _es_visita(nl)
                if es_l and not es_v:
                    serie = pts_l
                elif es_v and not es_l:
                    serie = pts_v
                elif linea_pts >= umbral_total_mercado:
                    serie = totales
                else:
                    continue

                prob_ou = float(np.mean(serie > linea_pts)) if es_over else float(np.mean(serie < linea_pts))
                mercados_prob.append((nombre_m, prob_ou))
                continue

    total_justo = round((pts_esp_loc + pts_esp_vis) * 2) / 2.0
    if not any(any(k in m.lower() for k in ("over", "under", "más de", "mas de", "menos de")) for m, _ in mercados_prob):
        mercados_prob.append((f"Total Más de {total_justo} Pts", float(np.mean(totales > total_justo))))
        mercados_prob.append((f"Total Menos de {total_justo} Pts", float(np.mean(totales < total_justo))))

    # Hándicaps alternativos por defecto cuando no se ingresaron cuotas de spread manualmente
    if not any(any(k in m.lower() for k in ("handicap", "hándicap", "spread")) for m, _ in mercados_prob):
        spread_loc_justo = round((pts_esp_vis - pts_esp_loc) * 2) / 2.0
        for delta in (-2.5, 0.0, 2.5):
            linea_l = spread_loc_justo + delta
            if abs((linea_l % 1.0) - 0.5) > 0.01:
                linea_l = round(linea_l) + 0.5
            linea_v = -linea_l
            mercados_prob.append((f"Local Hándicap {linea_l:+.1f}", float(np.mean((diff + linea_l) > 0))))
            mercados_prob.append((f"Visita Hándicap {linea_v:+.1f}", float(np.mean((-diff + linea_v) > 0))))

    tabla = []
    for nombre, prob in mercados_prob:
        prob_cruda_pct = round(min(97.0, max(3.0, float(prob) * 100.0)), 2)
        cuota_bp = _num_seguro(_buscar_cuota_flexible(nombre, cuotas_betplay, loc_nombre, vis_nombre), 0.0)
        if cuota_bp > 1.0:
            prob_final_pct, prob_imp_pct, cuota_justa, ev_final = _calibrar_fila_segura(
                prob_cruda_pct, cuota_bp, "nba", cuotas_betplay, nombre, loc_nombre, vis_nombre
            )
        else:
            prob_final_pct = round(prob_cruda_pct, 1)
            prob_imp_pct = None
            cuota_justa = round(100.0 / max(prob_final_pct, 1.0), 2)
            ev_final = ""
            cuota_bp = 0.0

        tabla.append({
            "Mercado": nombre,
            "Prob_Cruda_%": prob_cruda_pct,
            "Prob_Modelo_%": prob_final_pct,
            "Prob_Implicita_%": prob_imp_pct if prob_imp_pct is not None else (round(100.0 / cuota_bp, 2) if cuota_bp > 1.0 else ""),
            "Cuota_Justa": cuota_justa,
            "Cuota_BetPlay": cuota_bp if cuota_bp > 1.0 else "",
            "EV_%": ev_final,
            "Señal_Mercado": movimientos.get(nombre, "Estable"),
        })

    meta = {
        "motor": "EuroLiga_Normal_Bivariada_v2.5" if es_euro else "NBA_Normal_Bivariada_Pace_v2.5",
        "pts_esperados_local": round(pts_esp_loc, 1),
        "pts_esperados_visita": round(pts_esp_vis, 1),
        "total_proyectado": round(pts_esp_loc + pts_esp_vis, 1),
        "spread_proyectado_local": round(pts_esp_vis - pts_esp_loc, 1),
        "pen_ataque_loc_%": round(pen_ataque_loc * 100, 2),
        "pen_ataque_vis_%": round(pen_ataque_vis * 100, 2),
        "boost_rival_por_def_loc_%": round(boost_rival_desde_loc * 100, 2),
        "boost_rival_por_def_vis_%": round(boost_rival_desde_vis * 100, 2),
        "ajuste_defensa_loc_mult": round(ajuste_defensa_local, 4),
        "ajuste_defensa_vis_mult": round(ajuste_defensa_visita, 4),
        "sigma_loc": round(sigma_loc, 2),
        "sigma_vis": round(sigma_vis, 2),
        "inc_loc_%": round(inc_loc * 100, 1),
        "inc_vis_%": round(inc_vis * 100, 1),
        "avisos_datos": avisos_datos,
    }
    return tabla, meta


def _simular_futbol(
    datos_local: Dict[str, Any],
    datos_visita: Dict[str, Any],
    inteligencia: Dict[str, Any],
    cuotas_betplay: Dict[str, float],
    movimientos: Dict[str, str],
    ajuste_ataque_local: float,
    ajuste_ataque_visita: float,
    n_simulaciones: int,
    ajuste_defensa_local: float = 1.0,
    ajuste_defensa_visita: float = 1.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(42)
    avisos_datos: List[str] = []

    gf_l = _num_seguro(
        datos_local.get("gf_prom")
        or datos_local.get("media_anotada")
        or datos_local.get("gf_hibrido")
        or datos_local.get("indice_ataque_local"),
        1.35,
    )
    gc_l = _num_seguro(
        datos_local.get("gc_prom")
        or datos_local.get("media_recibida")
        or datos_local.get("gc_hibrido")
        or datos_local.get("indice_defensa_local"),
        1.15,
    )
    gf_v = _num_seguro(
        datos_visita.get("gf_prom")
        or datos_visita.get("media_anotada")
        or datos_visita.get("gf_hibrido")
        or datos_visita.get("indice_ataque_visita"),
        1.15,
    )
    gc_v = _num_seguro(
        datos_visita.get("gc_prom")
        or datos_visita.get("media_recibida")
        or datos_visita.get("gc_hibrido")
        or datos_visita.get("indice_defensa_visita"),
        1.30,
    )

    lambda_l_crudo = max(0.25, (gf_l + gc_v) / 2.0 * 1.08 * ajuste_ataque_local * ajuste_defensa_visita)
    lambda_v_crudo = max(0.20, (gf_v + gc_l) / 2.0 * 0.94 * ajuste_ataque_visita * ajuste_defensa_local)

    lambda_l = calibrar_proyeccion(
        proyeccion_cruda=lambda_l_crudo,
        linea_mercado=None,
        tipo_mercado="total",
        deporte="futbol",
    )
    lambda_v = calibrar_proyeccion(
        proyeccion_cruda=lambda_v_crudo,
        linea_mercado=None,
        tipo_mercado="total",
        deporte="futbol",
    )

    # Anclaje Pinnacle Top-Down para Fútbol (Poisson)
    pin_total = _num_seguro(inteligencia.get("pinnacle_total"), 0.0) if isinstance(inteligencia, dict) else 0.0
    if 0.8 <= pin_total <= 6.5:
        pin_spread = _num_seguro(inteligencia.get("pinnacle_spread_local"), 999.0)
        if abs(pin_spread) < 4.5:
            lambda_l = max(0.20, ((pin_total - pin_spread) / 2.0) * ajuste_ataque_local * ajuste_defensa_visita)
            lambda_v = max(0.20, ((pin_total + pin_spread) / 2.0) * ajuste_ataque_visita * ajuste_defensa_local)
            avisos_datos.append(f"Anclado 100% a Pinnacle Fútbol (Total={pin_total:.2f}, Spread_Loc={pin_spread:+.2f})")
        else:
            suma_base = max(0.20, lambda_l + lambda_v)
            escala = pin_total / suma_base
            lambda_l = max(0.20, lambda_l * escala)
            lambda_v = max(0.20, lambda_v * escala)
            avisos_datos.append(f"Total anclado a Pinnacle Fútbol (Total={pin_total:.2f})")

    forma_gamma = 14.0
    ritmo_l = rng.gamma(forma_gamma, lambda_l / forma_gamma, size=n_simulaciones)
    ritmo_v = rng.gamma(forma_gamma, lambda_v / forma_gamma, size=n_simulaciones)

    goles_l = rng.poisson(ritmo_l)
    goles_v = rng.poisson(ritmo_v)
    totales = goles_l + goles_v
    diff = goles_l - goles_v

    sin_empate_total = float(np.sum(goles_l != goles_v))
    prob_dnb_loc = float(np.sum(goles_l > goles_v)) / sin_empate_total if sin_empate_total > 0 else 0.5
    prob_dnb_vis = float(np.sum(goles_v > goles_l)) / sin_empate_total if sin_empate_total > 0 else 0.5

    definiciones = [
        ("Local (1)", np.mean(goles_l > goles_v)),
        ("Empate (X)", np.mean(goles_l == goles_v)),
        ("Visita (2)", np.mean(goles_v > goles_l)),
        ("1X (Local o Empate)", np.mean(goles_l >= goles_v)),
        ("X2 (Visita o Empate)", np.mean(goles_v >= goles_l)),
        ("12 (Cualquiera Gana)", np.mean(goles_l != goles_v)),
        ("Over 1.5 Goles", np.mean(totales > 1.5)),
        ("Under 1.5 Goles", np.mean(totales < 1.5)),
        ("Over 2.5 Goles", np.mean(totales > 2.5)),
        ("Under 2.5 Goles", np.mean(totales < 2.5)),
        ("Over 3.5 Goles", np.mean(totales > 3.5)),
        ("Under 3.5 Goles", np.mean(totales < 3.5)),
        ("Ambos Marcan (SI)", np.mean((goles_l > 0) & (goles_v > 0))),
        ("Ambos Marcan (NO)", np.mean((goles_l == 0) | (goles_v == 0))),
        ("Over 4.5 Goles", np.mean(totales > 4.5)),
        ("Under 4.5 Goles", np.mean(totales < 4.5)),
        ("DNB Local (Sin Empate)", prob_dnb_loc),
        ("DNB Visita (Sin Empate)", prob_dnb_vis),
        ("Local Hándicap +1.5", np.mean((diff + 1.5) > 0)),
        ("Local Hándicap -1.5", np.mean((diff - 1.5) > 0)),
        ("Visita Hándicap +1.5", np.mean((-diff + 1.5) > 0)),
        ("Visita Hándicap -1.5", np.mean((-diff - 1.5) > 0)),
        ("Local Over 0.5 Goles", np.mean(goles_l > 0.5)),
        ("Local Under 0.5 Goles", np.mean(goles_l < 0.5)),
        ("Local Over 1.5 Goles", np.mean(goles_l > 1.5)),
        ("Local Under 1.5 Goles", np.mean(goles_l < 1.5)),
        ("Local Over 2.5 Goles", np.mean(goles_l > 2.5)),
        ("Local Under 2.5 Goles", np.mean(goles_l < 2.5)),
        ("Visita Over 0.5 Goles", np.mean(goles_v > 0.5)),
        ("Visita Under 0.5 Goles", np.mean(goles_v < 0.5)),
        ("Visita Over 1.5 Goles", np.mean(goles_v > 1.5)),
        ("Visita Under 1.5 Goles", np.mean(goles_v < 1.5)),
        ("Visita Over 2.5 Goles", np.mean(goles_v > 2.5)),
        ("Visita Under 2.5 Goles", np.mean(goles_v < 2.5)),
    ]

    intel_loc = (inteligencia or {}).get("local") if isinstance((inteligencia or {}).get("local"), dict) else {}
    intel_vis = (inteligencia or {}).get("visita") if isinstance((inteligencia or {}).get("visita"), dict) else {}
    loc_nombre = (datos_local.get("nombre") or datos_local.get("equipo") or intel_loc.get("nombre") or "").lower().strip()
    vis_nombre = (datos_visita.get("nombre") or datos_visita.get("equipo") or intel_vis.get("nombre") or "").lower().strip()

    tabla = []
    for nombre, p in definiciones:
        prob_cruda_pct = round(min(97.0, max(3.0, float(p) * 100.0)), 2)
        cuota_bp = _num_seguro(_buscar_cuota_flexible(nombre, cuotas_betplay, loc_nombre, vis_nombre), 0.0)
        if cuota_bp > 1.0:
            prob_final_pct, prob_imp_pct, cuota_justa, ev_final = _calibrar_fila_segura(
                prob_cruda_pct, cuota_bp, "futbol", cuotas_betplay, nombre, loc_nombre, vis_nombre
            )
        else:
            prob_final_pct = round(prob_cruda_pct, 1)
            prob_imp_pct = None
            cuota_justa = round(100.0 / max(prob_final_pct, 1.0), 2)
            ev_final = ""
            cuota_bp = 0.0

        tabla.append({
            "Mercado": nombre,
            "Prob_Cruda_%": prob_cruda_pct,
            "Prob_Modelo_%": prob_final_pct,
            "Prob_Implicita_%": prob_imp_pct if prob_imp_pct is not None else (round(100.0 / cuota_bp, 2) if cuota_bp > 1.0 else ""),
            "Cuota_Justa": cuota_justa,
            "Cuota_BetPlay": cuota_bp if cuota_bp > 1.0 else "",
            "EV_%": ev_final,
            "Señal_Mercado": movimientos.get(nombre, "Estable"),
        })

    meta = {
        "motor": "Fútbol_Gamma_Poisson_Pinnacle_v2.5",
        "goles_esperados_local": round(lambda_l, 2),
        "goles_esperados_visita": round(lambda_v, 2),
        "goles_esperados_totales": round(lambda_l + lambda_v, 2),
        "ajuste_defensa_loc_mult": round(ajuste_defensa_local, 4),
        "ajuste_defensa_vis_mult": round(ajuste_defensa_visita, 4),
        "factor_ritmo_instancia": 1.0,
        "avisos_datos": avisos_datos,
    }
    return tabla, meta


def cargar_matriz(ruta_csv: str = "") -> pd.DataFrame:
    ruta = Path(ruta_csv) if ruta_csv else Path(__file__).resolve().parent.parent / "datos" / "matriz_rendimiento.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la matriz en {ruta}")
    with open(ruta, "r", encoding="utf-8-sig") as f:
        linea1 = f.readline()
    sep = ";" if ";" in linea1 else ","
    df = pd.read_csv(ruta, sep=sep, encoding="utf-8-sig")
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]

    if "media_anotada" in df.columns and "gf_prom" not in df.columns:
        df = df.rename(columns={"media_anotada": "gf_prom"})
    if "media_recibida" in df.columns and "gc_prom" not in df.columns:
        df = df.rename(columns={"media_recibida": "gc_prom"})

    mask_bk = df["deporte"].astype(str).str.contains("BALONCESTO|BASKET|NBA|EUROLIGA|FIBA|ACB", case=False, na=False)
    for col_pts in (
        "media_anotada",
        "media_recibida",
        "indice_ataque_local",
        "indice_defensa_local",
        "indice_ataque_visita",
        "indice_defensa_visita",
        "gf_prom",
        "gc_prom",
    ):
        if col_pts in df.columns:
            s = pd.to_numeric(df.loc[mask_bk, col_pts], errors="coerce")
            over = s > 160.0
            if over.any():
                pj_div = (s[over] / 114.0).round().clip(lower=1.0)
                df.loc[over[over].index, col_pts] = (s[over] / pj_div).round(2)
    return df


def ejecutar_simulacion_montecarlo(*args, **kwargs):
    if kwargs:
        competicion = kwargs.get("competicion") or kwargs.get("liga") or ""
        datos_local = kwargs.get("datos_local") or kwargs.get("local") or {}
        datos_visita = kwargs.get("datos_visita") or kwargs.get("visita") or {}
        if isinstance(datos_local, str):
            datos_local = {"nombre": datos_local}
        if isinstance(datos_visita, str):
            datos_visita = {"nombre": datos_visita}
        inteligencia = kwargs.get("inteligencia") or kwargs.get("contexto") or {}
        cuotas_betplay = kwargs.get("cuotas_betplay") or kwargs.get("cuotas") or {}
        movimientos = kwargs.get("movimientos") or {}

        pct_atq_l = max(-15.0, min(15.0, _num_seguro(kwargs.get("ajuste_ataque_local", kwargs.get("ajuste_local", 0.0)), 0.0)))
        pct_def_l = max(-15.0, min(15.0, _num_seguro(kwargs.get("ajuste_defensa_local", 0.0), 0.0)))
        pct_atq_v = max(-15.0, min(15.0, _num_seguro(kwargs.get("ajuste_ataque_visita", kwargs.get("ajuste_visita", 0.0)), 0.0)))
        pct_def_v = max(-15.0, min(15.0, _num_seguro(kwargs.get("ajuste_defensa_visita", 0.0), 0.0)))

        aj_atq_l = 1.0 + (pct_atq_l / 100.0)
        aj_def_l = 1.0 + (pct_def_l / 100.0)
        aj_atq_v = 1.0 + (pct_atq_v / 100.0)
        aj_def_v = 1.0 + (pct_def_v / 100.0)

        n_sim = int(_num_seguro(kwargs.get("n_simulaciones", kwargs.get("simulaciones", 15000)), 15000))
        return simular_partido_hibrido(
            competicion,
            datos_local,
            datos_visita,
            inteligencia,
            cuotas_betplay,
            movimientos,
            aj_atq_l,
            aj_atq_v,
            n_sim,
            aj_def_l,
            aj_def_v,
        )

    if len(args) >= 2 and isinstance(args[0], str):
        lista_args = list(args)
        if len(lista_args) >= 7:
            pct_l = max(-15.0, min(15.0, _num_seguro(lista_args[6], 0.0)))
            lista_args[6] = 1.0 + (pct_l / 100.0)
        if len(lista_args) >= 8:
            pct_v = max(-15.0, min(15.0, _num_seguro(lista_args[7], 0.0)))
            lista_args[7] = 1.0 + (pct_v / 100.0)
        if len(lista_args) >= 10:
            pct_dl = max(-15.0, min(15.0, _num_seguro(lista_args[9], 0.0)))
            lista_args[9] = 1.0 + (pct_dl / 100.0)
        if len(lista_args) >= 11:
            pct_dv = max(-15.0, min(15.0, _num_seguro(lista_args[10], 0.0)))
            lista_args[10] = 1.0 + (pct_dv / 100.0)
        return simular_partido_hibrido(*lista_args)
    if len(args) >= 4 and isinstance(args[0], dict):
        return simular_partido_hibrido("", args[0], args[1], args[2], args[3], args[4] if len(args) > 4 else {})
    if len(args) >= 2 and isinstance(args[0], pd.DataFrame):
        return simular_partido_hibrido("", args[1], args[2], {}, {}, {})

    return simular_partido_hibrido("", {}, {}, {}, {}, {})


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
    norm_map = {_norm(k): v for k, v in cuotas_betplay.items()}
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

    nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", nm)
    if nums:
        num = nums[-1].replace(",", ".")
        es_equipo_local = nm.startswith("local ")
        es_equipo_visita = nm.startswith("visita ")
        es_handicap = "handicap" in nm

        for nk, v in norm_map.items():
            k_nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", nk)
            if not k_nums or k_nums[-1].replace(",", ".") != num:
                continue

            if es_handicap:
                if es_equipo_local and _menciona_local(nk) and not _menciona_visita(nk):
                    return v
                if es_equipo_visita and _menciona_visita(nk) and not _menciona_local(nk):
                    return v
                continue

            if ("mas de" in nm and "mas de" in nk) or ("menos de" in nm and "menos de" in nk):
                if es_equipo_local:
                    if _menciona_local(nk) and not _menciona_visita(nk):
                        return v
                elif es_equipo_visita:
                    if _menciona_visita(nk) and not _menciona_local(nk):
                        return v
                else:
                    if not _menciona_local(nk) and not _menciona_visita(nk):
                        return v

    return None


def evaluar_todos_los_mercados(
    probs_o_sim,
    cuotas_betplay: dict = None,
    movimientos: dict = None,
    deporte: str = "futbol",
    eq_local: str = "",
    eq_visita: str = "",
    *args,
    **kwargs,
):
    cuotas_betplay = cuotas_betplay or {}
    movimientos = movimientos or {}
    deporte_norm = "nba" if es_baloncesto(deporte) else "futbol"

    if isinstance(probs_o_sim, list):
        tabla_actualizada = []
        for fila in probs_o_sim:
            f = dict(fila)
            nombre = f.get("Mercado", "")
            cuota_bp = _num_seguro(_buscar_cuota_flexible(nombre, cuotas_betplay, eq_local, eq_visita), 0.0)
            if cuota_bp > 1.0:
                prob_fuente = None
                if f.get("Prob_Cruda_%") not in ("", None):
                    prob_fuente = _num_seguro(f.get("Prob_Cruda_%"), -1.0)
                elif f.get("Cuota_BetPlay") in ("", None):
                    prob_fuente = _num_seguro(f.get("Prob_Modelo_%"), -1.0)

                if prob_fuente is not None and 0.0 < prob_fuente < 100.0:
                    prob_cal_pct, prob_imp_pct, cuota_justa, ev_pct = _calibrar_fila_segura(
                        prob_fuente, cuota_bp, deporte_norm, cuotas_betplay, nombre, eq_local, eq_visita
                    )
                    f["Prob_Modelo_%"] = prob_cal_pct
                    if prob_imp_pct is not None:
                        f["Prob_Implicita_%"] = prob_imp_pct
                    f["Cuota_Justa"] = cuota_justa
                    f["Cuota_BetPlay"] = float(cuota_bp)
                    f["EV_%"] = ev_pct
            if nombre in movimientos:
                f["Señal_Mercado"] = movimientos[nombre]
            tabla_actualizada.append(f)
        return tabla_actualizada

    if isinstance(probs_o_sim, dict):
        tabla = []
        for nombre, p in probs_o_sim.items():
            if not isinstance(p, (int, float)):
                continue
            p_num = _num_seguro(p, -1.0)
            if p_num <= 0.0:
                continue
            prob_cruda_pct = round(min(97.0, max(3.0, p_num if p_num > 1.0 else p_num * 100.0)), 2)
            cuota_bp = _num_seguro(_buscar_cuota_flexible(nombre, cuotas_betplay, eq_local, eq_visita), 0.0)
            if cuota_bp > 1.0:
                prob_final_pct, prob_imp_pct, cuota_justa, ev_final = _calibrar_fila_segura(
                    prob_cruda_pct, cuota_bp, deporte_norm, cuotas_betplay, nombre, eq_local, eq_visita
                )
            else:
                prob_final_pct = round(prob_cruda_pct, 1)
                prob_imp_pct = None
                cuota_justa = round(100.0 / max(prob_final_pct, 1.0), 2)
                ev_final = ""
                cuota_bp = 0.0
            tabla.append({
                "Mercado": nombre,
                "Prob_Cruda_%": prob_cruda_pct,
                "Prob_Modelo_%": prob_final_pct,
                "Prob_Implicita_%": prob_imp_pct if prob_imp_pct is not None else (round(100.0 / cuota_bp, 2) if cuota_bp > 1.0 else ""),
                "Cuota_Justa": cuota_justa,
                "Cuota_BetPlay": cuota_bp if cuota_bp > 1.0 else "",
                "EV_%": ev_final,
                "Señal_Mercado": movimientos.get(nombre, "Estable"),
            })
        return tabla

    return []