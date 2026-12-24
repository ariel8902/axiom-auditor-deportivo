# ==============================================================================
# MÓDULO 1 (DEFINITIVO v1.7): UN SOLO ANCLAJE + DEVIGGING + FAIL-FAST LIMPIO
# Reemplaza lector_cuotas.py
# ==============================================================================
import math
import re
import warnings

PERFILES_DEPORTE = {
    "nba": {
        "modo_total": "relativo",
        "max_desviacion_relativa": 0.030,  # ~±6.9 pts en línea 231.5
        "max_desviacion_margen": 4.5,      # Tope absoluto en hándicap baloncesto (pts)
        "peso_mercado_proj": 0.0,          # CERO pre-anclaje en proyección (evita doble shrinkage)
        "peso_mercado_prob": 0.45,         # Provisional hasta backtest con Prob_Cruda_%
        "piso_prob": 0.05,
        "techo_prob": 0.78,
        "max_brecha_implicita": 0.12,      # Máx. 12 pts antes de shrinkage (hasta 6.6 pts netos)
    },
    "futbol": {
        "modo_total": "absoluto",
        "max_desviacion_goles": 0.50,      # Máx. 0.50 goles frente a línea
        "piso_goles": 0.15,
        "peso_mercado_proj": 0.0,          # CERO pre-anclaje en goles (evita doble shrinkage)
        "peso_mercado_prob": 0.35,         # Provisional hasta backtest con n >= 100
        "piso_prob": 0.05,
        "techo_prob": 0.76,
        "max_brecha_implicita": 0.12,      # Máx. 12 pts antes de shrinkage
    },
}

_PAT_BALONCESTO = re.compile(
    r"\b(nba|wnba|euroliga|euroleague|acb|baloncesto|basket|basketball)\b",
    re.IGNORECASE,
)
_PAT_FUTBOL = re.compile(
    r"\b(futbol|f[uú]tbol|soccer|champions|europa\s+league|conference\s+league|liga\s+betplay|"
    r"laliga|la\s+liga|premier\s+league|serie\s+a|bundesliga|ligue\s+1|brasileirao|mls)\b",
    re.IGNORECASE,
)


def _float_finito(valor, nombre: str) -> float:
    if isinstance(valor, bool):
        raise ValueError(f"{nombre} no puede ser booleano: {valor}")
    try:
        num = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nombre} inválida: {valor}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{nombre} no es finito: {valor}")
    return num


def obtener_perfil_deporte(deporte: str) -> dict:
    clave = (deporte or "").strip()
    if _PAT_BALONCESTO.search(clave):
        return PERFILES_DEPORTE["nba"]
    if _PAT_FUTBOL.search(clave):
        return PERFILES_DEPORTE["futbol"]
    raise ValueError(f"Deporte no soportado en PERFILES_DEPORTE: '{deporte}'")


def calibrar_proyeccion(
    proyeccion_cruda: float,
    linea_mercado: float | None = None,
    tipo_mercado: str = "total",
    deporte: str = "nba",
    factor_bajas: float | None = None,  # Compatibilidad temporal: se ignora con warning
) -> float:
    """
    Acota extremos en la proyección cruda antes de simular.
    Ignora factor_bajas para evitar doble conteo con nucleo_montecarlo.py.
    """
    if factor_bajas is not None:
        warnings.warn(
            "factor_bajas está obsoleto y se ignora en calibrar_proyeccion; "
            "elimínalo del llamador para evitar confusión.",
            DeprecationWarning,
            stacklevel=2,
        )

    perfil = obtener_perfil_deporte(deporte)
    tipo = (tipo_mercado or "total").strip().lower()
    proj = _float_finito(proyeccion_cruda, "proyeccion_cruda")

    if perfil["modo_total"] == "absoluto" and tipo == "total":
        proj = max(perfil["piso_goles"], proj)

    if linea_mercado is None:
        return round(proj, 4)

    linea = _float_finito(linea_mercado, "linea_mercado")

    if perfil["modo_total"] == "absoluto":
        tope_goles = perfil["max_desviacion_goles"]
        diff = proj - linea
        if abs(diff) > tope_goles:
            diff = tope_goles if diff > 0 else -tope_goles
        proj_final = linea + diff
        if tipo == "total":
            proj_final = max(perfil["piso_goles"], proj_final)
        return round(proj_final, 4)

    if tipo == "margen":
        tope_margen = perfil["max_desviacion_margen"]
        diff = proj - linea
        if abs(diff) > tope_margen:
            diff = tope_margen if diff > 0 else -tope_margen
        proj_final = linea + diff
    else:
        if linea > 0:
            tope_abs = abs(linea) * perfil["max_desviacion_relativa"]
            diff = proj - linea
            if abs(diff) > tope_abs:
                diff = tope_abs if diff > 0 else -tope_abs
            proj_final = linea + diff
        else:
            proj_final = proj

    return round(proj_final, 4)


def calibrar_probabilidad(
    prob_modelo_cruda: float,
    cuota_betplay: float,
    deporte: str = "nba",
    cuota_opuesta: float | None = None,
    en_porcentaje: bool = False,
) -> tuple[float, float, float, float]:
    """
    Aplica el ÚNICO shrinkage hacia la probabilidad implícita (sin vig si se pasa cuota_opuesta).
    Retorna: (prob_modelo_pct, prob_implicita_pct, cuota_justa, ev_pct)
    """
    perfil = obtener_perfil_deporte(deporte)

    p_raw = _float_finito(prob_modelo_cruda, "prob_modelo_cruda")
    if p_raw <= 0.0 or p_raw >= 100.0:
        raise ValueError(f"prob_modelo_cruda fuera de rango (0, 100): {p_raw}")

    p_mod = (p_raw / 100.0) if (en_porcentaje or p_raw > 1.0) else p_raw
    if p_mod <= 0.0 or p_mod >= 1.0:
        raise ValueError(f"prob_modelo_cruda decimal inválida: {p_mod}")

    cuota = _float_finito(cuota_betplay, "cuota_betplay")
    if cuota <= 1.0:
        raise ValueError(f"Cuota_BetPlay inválida: {cuota}")

    p_imp_bruta = 1.0 / cuota
    if cuota_opuesta is not None:
        c_op = _float_finito(cuota_opuesta, "cuota_opuesta")
        if c_op <= 1.0:
            raise ValueError(f"cuota_opuesta inválida: {c_op}")
        p_op_bruta = 1.0 / c_op
        suma_vig = p_imp_bruta + p_op_bruta
        p_imp = (p_imp_bruta / suma_vig) if suma_vig > 0.0 else p_imp_bruta
    else:
        p_imp = p_imp_bruta

    # 1. Acotar brecha máxima frente a probabilidad implícita
    max_brecha = perfil["max_brecha_implicita"]
    brecha = p_mod - p_imp
    if abs(brecha) > max_brecha:
        p_mod = p_imp + (max_brecha if brecha > 0.0 else -max_brecha)

    # 2. Shrinkage único hacia el mercado
    w = perfil["peso_mercado_prob"]
    p_cal = (1.0 - w) * p_mod + w * p_imp

    # 3. Piso y techo duros del perfil
    p_cal = max(perfil["piso_prob"], min(perfil["techo_prob"], p_cal))

    cuota_justa = 1.0 / p_cal
    ev = (p_cal * cuota) - 1.0

    return (
        round(p_cal * 100.0, 2),       # Prob_Modelo_%
        round(p_imp * 100.0, 2),       # Prob_Implicita_% (sin vig si hubo cuota_opuesta)
        round(cuota_justa, 2),         # Cuota_Justa
        round(ev * 100.0, 2),          # EV_%
    )