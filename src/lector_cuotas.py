# ==============================================================================
# MÓDULO 1 (CALIBRADO v1.2): CAPA DE CALIBRACIÓN POR DEPORTE PARA lector_cuotas.py
# Reemplaza la versión anterior de calibrar_proyeccion y calibrar_probabilidad
# ==============================================================================

PERFILES_DEPORTE = {
    "nba": {
        "modo_total": "relativo",          # Aplica % sobre líneas altas (210 - 245 pts)
        "max_desviacion_relativa": 0.055,  # 5.5% (≈ 12.7 pts en línea 231.5)
        "max_desviacion_margen": 7.0,      # Tope absoluto en hándicap NBA (pts)
        "peso_mercado_proj": 0.45,         # Anclaje equilibrado hacia línea BetPlay
        "peso_mercado_prob": 0.45,         # Shrinkage equilibrado: 55% modelo / 45% cuota
        "piso_prob": 0.05,
        "techo_prob": 0.78,
        "max_brecha_implicita": 0.12,      # Máx. 12 pts de ventaja sobre cuota
    },
    "futbol": {
        "modo_total": "absoluto",          # NUNCA usa % en fútbol (evita ahogar líneas de 1.5 - 3.5 goles)
        "max_desviacion_goles": 0.65,      # Máx. 0.65 goles de separación frente a línea o margen esperado
        "piso_goles": 0.15,                # Aplica SOLO a tipo_mercado == "total" (nunca a "margen")
        "peso_mercado_proj": 0.30,         # Anclaje suave de goles/margen esperados
        "peso_mercado_prob": 0.35,         # Shrinkage suave: 65% modelo / 35% cuota
        "piso_prob": 0.05,
        "techo_prob": 0.76,
        "max_brecha_implicita": 0.14,      # Máx. 14 pts de ventaja sobre cuota
    },
}


def obtener_perfil_deporte(deporte: str) -> dict:
    clave = (deporte or "nba").strip().lower()
    if clave in ("futbol", "fútbol", "soccer"):
        return PERFILES_DEPORTE["futbol"]
    return PERFILES_DEPORTE["nba"]


def calibrar_proyeccion(
    proyeccion_cruda: float,
    linea_mercado: float | None = None,
    tipo_mercado: str = "total",
    deporte: str = "nba",
    factor_bajas: float = 1.0,
) -> float:
    """
    Acota proyecciones crudas antes de evaluar Normal (NBA) o Poisson (Fútbol).
    - En NBA: totales por desviación relativa (5.5%) y márgenes por puntos (7.0).
    - En Fútbol: siempre en unidades absolutas de goles (máx. 0.65 goles), sin %.
      El piso_goles (0.15) se aplica ÚNICAMENTE cuando tipo_mercado == "total".
    """
    perfil = obtener_perfil_deporte(deporte)
    tipo = (tipo_mercado or "total").strip().lower()
    proj = float(proyeccion_cruda) * float(factor_bajas)

    if perfil["modo_total"] == "absoluto" and tipo == "total":
        proj = max(perfil["piso_goles"], proj)

    if linea_mercado is None:
        return round(proj, 4)

    linea = float(linea_mercado)

    if perfil["modo_total"] == "absoluto":
        # FÚTBOL: control estrictamente absoluto en goles (cero porcentajes)
        tope_goles = perfil["max_desviacion_goles"]
        diff = proj - linea
        if abs(diff) > tope_goles:
            diff = tope_goles if diff > 0 else -tope_goles
        proj_acotada = linea + diff
        proj_final = (1.0 - perfil["peso_mercado_proj"]) * proj_acotada + perfil["peso_mercado_proj"] * linea

        # Aplicar piso SOLO a totales de goles; el margen conserva valores negativos libres
        if tipo == "total":
            proj_final = max(perfil["piso_goles"], proj_final)

        return round(proj_final, 4)

    # NBA: control por tipo de mercado (margen absoluto vs total relativo)
    if tipo == "margen":
        tope_margen = perfil["max_desviacion_margen"]
        diff = proj - linea
        if abs(diff) > tope_margen:
            diff = tope_margen if diff > 0 else -tope_margen
        proj_acotada = linea + diff
    else:
        if linea > 0:
            tope_abs = abs(linea) * perfil["max_desviacion_relativa"]
            diff = proj - linea
            if abs(diff) > tope_abs:
                diff = tope_abs if diff > 0 else -tope_abs
            proj_acotada = linea + diff
        else:
            proj_acotada = proj

    proj_final = (1.0 - perfil["peso_mercado_proj"]) * proj_acotada + perfil["peso_mercado_proj"] * linea
    return round(proj_final, 4)


def calibrar_probabilidad(
    prob_modelo_cruda: float,
    cuota_betplay: float,
    deporte: str = "nba",
) -> tuple[float, float, float, float]:
    """
    Suaviza la probabilidad cruda hacia la probabilidad implícita de BetPlay
    aplicando los topes del perfil del deporte seleccionado.

    Retorna:
    (prob_modelo_pct, prob_implicita_pct, cuota_justa, ev_pct)
    """
    perfil = obtener_perfil_deporte(deporte)

    p_mod = float(prob_modelo_cruda)
    if p_mod > 1.0:
        p_mod = p_mod / 100.0

    cuota = float(cuota_betplay)
    if cuota <= 1.0:
        raise ValueError(f"Cuota_BetPlay inválida: {cuota}")

    p_imp = 1.0 / cuota

    # 1. Acotar brecha máxima frente a probabilidad implícita de la cuota
    max_brecha = perfil["max_brecha_implicita"]
    brecha = p_mod - p_imp
    if abs(brecha) > max_brecha:
        p_mod = p_imp + (max_brecha if brecha > 0 else -max_brecha)

    # 2. Shrinkage hacia probabilidad implícita del mercado
    w = perfil["peso_mercado_prob"]
    p_cal = (1.0 - w) * p_mod + w * p_imp

    # 3. Piso y techo duros del perfil
    p_cal = max(perfil["piso_prob"], min(perfil["techo_prob"], p_cal))

    cuota_justa = 1.0 / p_cal
    ev = (p_cal * cuota) - 1.0

    return (
        round(p_cal * 100.0, 2),       # Prob_Modelo_%
        round(p_imp * 100.0, 2),       # Prob_Implicita_%
        round(cuota_justa, 2),         # Cuota_Justa
        round(ev * 100.0, 2),          # EV_%
    )