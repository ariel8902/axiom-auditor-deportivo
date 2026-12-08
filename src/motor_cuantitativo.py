# ==============================================================================
# NUCLEO MONTECARLO v1.0 (CONGELADO)
# Integra Módulo 1 (Calibración por deporte) + Módulo 2 (Kelly Blindado)
# ==============================================================================

import pandas as pd
import numpy as np
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Importar nuestros módulos congelados de Calibración (Módulo 1) y Banca (Módulo 2)
from lector_cuotas import calibrar_proyeccion, calibrar_probabilidad
from gestion_stake import calcular_stake_kelly

# Ruta por defecto al CSV maestro
RUTA_CSV_DEFECTO = Path(__file__).resolve().parent.parent / "datos" / "estadisticas_maestra.csv"


def cargar_datos_maestros(ruta_csv: Path = RUTA_CSV_DEFECTO) -> pd.DataFrame:
    """Carga y limpia el archivo CSV maestro de estadísticas."""
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el archivo maestro en: {ruta_csv}")
    
    df = pd.read_csv(ruta_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Normalizar textos clave
    df["deporte"] = df["deporte"].astype(str).str.strip().str.upper()
    df["liga"] = df["liga"].astype(str).str.strip().str.upper()
    df["local"] = df["local"].astype(str).str.strip()
    df["visitante"] = df["visitante"].astype(str).str.strip()
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    
    # Ordenar cronológicamente para ponderación por recencia
    df = df.sort_values(by="fecha", ascending=True).reset_index(drop=True)
    return df


def obtener_equipos_disponibles(df: pd.DataFrame, liga: str) -> List[str]:
    """Devuelve lista ordenada de equipos únicos disponibles en una liga."""
    sub = df[df["liga"] == liga.upper()]
    equipos = sorted(list(set(sub["local"].unique()).union(set(sub["visitante"].unique()))))
    return equipos


def _promedio_ponderado(serie: pd.Series, decaimiento: float = 0.92) -> float:
    """
    Calcula un promedio dando mayor peso a los partidos más recientes.
    decaimiento=0.92 significa que cada partido hacia atrás pesa 8% menos.
    """
    n = len(serie)
    if n == 0:
        return 0.0
    pesos = np.array([decaimiento ** (n - 1 - i) for i in range(n)])
    return float(np.sum(serie.values * pesos) / np.sum(pesos))


def _metrica_ofensiva(df_sub: pd.DataFrame, col_goles: str, col_xg: str) -> pd.Series:
    """Combina goles reales (70%) con xG/tiros (30%) si el dato está disponible en el CSV."""
    if col_xg in df_sub.columns and df_sub[col_xg].notna().any():
        xg_limpio = df_sub[col_xg].fillna(df_sub[col_goles])
        return (0.70 * df_sub[col_goles]) + (0.30 * xg_limpio)
    return df_sub[col_goles]


def simular_futbol_montecarlo(
    df_liga: pd.DataFrame,
    local: str,
    visitante: str,
    linea_total: float = None,
    factor_bajas_local: float = 1.0,
    factor_bajas_visita: float = 1.0,
    n_sims: int = 10000,
    semilla: int = 42
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Ejecuta 10.000 simulaciones de Poisson-Montecarlo para un partido de fútbol.
    Integra calibración absoluta en goles (Módulo 1) antes de simular.
    """
    rng = np.random.default_rng(semilla)

    # 1. Promedios base de la liga completa
    prom_liga_local = max(df_liga["goles_local"].mean(), 0.5)
    prom_liga_visita = max(df_liga["goles_visitante"].mean(), 0.5)

    # 2. Filtrar historial de cada equipo en su condición (Local / Visitante)
    hist_local = df_liga[df_liga["local"].str.lower() == local.lower()].tail(15)
    hist_visita = df_liga[df_liga["visitante"].str.lower() == visitante.lower()].tail(15)

    if len(hist_local) < 2 or len(hist_visita) < 2:
        raise ValueError(f"Muestra insuficiente en CSV para {local} (local) o {visitante} (visita). Mínimo 2 partidos por condición.")

    # 3. Calcular fuerzas relativas con ponderación por recencia
    ataque_l = _promedio_ponderado(_metrica_ofensiva(hist_local, "goles_local", "xg_o_tiros_local")) / prom_liga_local
    defensa_l = _promedio_ponderado(hist_local["goles_visitante"]) / prom_liga_visita

    ataque_v = _promedio_ponderado(_metrica_ofensiva(hist_visita, "goles_visitante", "xg_o_tiros_visita")) / prom_liga_visita
    defensa_v = _promedio_ponderado(hist_visita["goles_local"]) / prom_liga_local

    # 4. Expectativas de gol crudas
    lambda_local_crudo = float(ataque_l * defensa_v * prom_liga_local)
    lambda_visita_crudo = float(ataque_v * defensa_l * prom_liga_visita)

    # 4.1 CALIBRACIÓN MÓDULO 1 (Perfil Fútbol: absoluto en goles, piso 0.15)
    # Nota v1.0: reparto base 55/45 de línea total (en v1.1 migrar a proporción de ataque real)
    linea_l = (linea_total * 0.55) if linea_total is not None else None
    linea_v = (linea_total * 0.45) if linea_total is not None else None

    lambda_local = round(calibrar_proyeccion(
        proyeccion_cruda=lambda_local_crudo,
        linea_mercado=linea_l,
        tipo_mercado="total",
        deporte="futbol",
        factor_bajas=factor_bajas_local
    ), 3)

    lambda_visita = round(calibrar_proyeccion(
        proyeccion_cruda=lambda_visita_crudo,
        linea_mercado=linea_v,
        tipo_mercado="total",
        deporte="futbol",
        factor_bajas=factor_bajas_visita
    ), 3)

    # 5. Ejecutar 10.000 simulaciones de Montecarlo con lambdas calibrados
    sim_goles_l = rng.poisson(lam=lambda_local, size=n_sims)
    sim_goles_v = rng.poisson(lam=lambda_visita, size=n_sims)
    total_goles = sim_goles_l + sim_goles_v

    # 6. Calcular frecuencias empíricas (%) de todos los mercados principales
    probabilidades = {
        "Local (1)": round(float(np.mean(sim_goles_l > sim_goles_v) * 100), 2),
        "Empate (X)": round(float(np.mean(sim_goles_l == sim_goles_v) * 100), 2),
        "Visita (2)": round(float(np.mean(sim_goles_v > sim_goles_l) * 100), 2),
        "1X (Local o Empate)": round(float(np.mean(sim_goles_l >= sim_goles_v) * 100), 2),
        "X2 (Visita o Empate)": round(float(np.mean(sim_goles_v >= sim_goles_l) * 100), 2),
        "12 (Cualquiera Gana)": round(float(np.mean(sim_goles_l != sim_goles_v) * 100), 2),
        "Over 1.5 Goles": round(float(np.mean(total_goles > 1.5) * 100), 2),
        "Under 1.5 Goles": round(float(np.mean(total_goles < 1.5) * 100), 2),
        "Over 2.5 Goles": round(float(np.mean(total_goles > 2.5) * 100), 2),
        "Under 2.5 Goles": round(float(np.mean(total_goles < 2.5) * 100), 2),
        "Over 3.5 Goles": round(float(np.mean(total_goles > 3.5) * 100), 2),
        "Under 3.5 Goles": round(float(np.mean(total_goles < 3.5) * 100), 2),
        "Ambos Marcan (SI)": round(float(np.mean((sim_goles_l > 0) & (sim_goles_v > 0)) * 100), 2),
        "Ambos Marcan (NO)": round(float(np.mean((sim_goles_l == 0) | (sim_goles_v == 0)) * 100), 2),
        "Local Over 0.5 Goles": round(float(np.mean(sim_goles_l > 0.5) * 100), 2),
        "Local Over 1.5 Goles": round(float(np.mean(sim_goles_l > 1.5) * 100), 2),
        "Visita Over 0.5 Goles": round(float(np.mean(sim_goles_v > 0.5) * 100), 2),
        "Visita Over 1.5 Goles": round(float(np.mean(sim_goles_v > 1.5) * 100), 2),
    }

    metadatos = {
        "deporte": "FUTBOL",
        "lambda_local": lambda_local,
        "lambda_visita": lambda_visita,
        "goles_esperados_totales": round(lambda_local + lambda_visita, 2),
        "simulaciones": n_sims,
        "muestra_local": len(hist_local),
        "muestra_visita": len(hist_visita)
    }

    return probabilidades, metadatos


def simular_baloncesto_montecarlo(
    df_liga: pd.DataFrame,
    local: str,
    visitante: str,
    linea_total: float = None,
    handicap_local: float = None,
    factor_bajas_local: float = 1.0,
    factor_bajas_visita: float = 1.0,
    n_sims: int = 10000,
    semilla: int = 42
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Ejecuta 10.000 simulaciones Gaussianas de Montecarlo para Baloncesto (NBA/Ligas).
    Usa multiplicación de ratios ofensivo/defensivo e integra calibración Módulo 1 (NBA).
    """
    rng = np.random.default_rng(semilla)

    prom_liga_l = max(df_liga["goles_local"].mean(), 80.0)
    prom_liga_v = max(df_liga["goles_visitante"].mean(), 80.0)

    hist_local = df_liga[df_liga["local"].str.lower() == local.lower()].tail(15)
    hist_visita = df_liga[df_liga["visitante"].str.lower() == visitante.lower()].tail(15)

    if len(hist_local) < 2 or len(hist_visita) < 2:
        raise ValueError(f"Muestra insuficiente en CSV para {local} o {visitante} en Baloncesto.")

    # Multiplicación de ratios ofensivo/defensivo
    pts_crudos_local = (
        (_promedio_ponderado(hist_local["goles_local"]) / prom_liga_l)
        * (_promedio_ponderado(hist_visita["goles_local"]) / prom_liga_l)
        * prom_liga_l
    ) * factor_bajas_local

    pts_crudos_visita = (
        (_promedio_ponderado(hist_visita["goles_visitante"]) / prom_liga_v)
        * (_promedio_ponderado(hist_local["goles_visitante"]) / prom_liga_v)
        * prom_liga_v
    ) * factor_bajas_visita

    total_crudo = pts_crudos_local + pts_crudos_visita
    margen_crudo_local = pts_crudos_local - pts_crudos_visita

    # CALIBRACIÓN MÓDULO 1 (Perfil NBA: máx 6.5% desviación en totales, 7.5 pts en margen)
    total_calibrado = calibrar_proyeccion(
        proyeccion_cruda=total_crudo,
        linea_mercado=linea_total,
        tipo_mercado="total",
        deporte="nba",
    )

    linea_margen_mercado = -handicap_local if handicap_local is not None else None
    margen_calibrado = calibrar_proyeccion(
        proyeccion_cruda=margen_crudo_local,
        linea_mercado=linea_margen_mercado,
        tipo_mercado="margen",
        deporte="nba",
    )

    pts_esp_local = (total_calibrado + margen_calibrado) / 2.0
    pts_esp_visita = (total_calibrado - margen_calibrado) / 2.0

    std_local = max(float(hist_local["goles_local"].std(ddof=1)), 8.5)
    std_visita = max(float(hist_visita["goles_visitante"].std(ddof=1)), 8.5)

    sim_pts_l = rng.normal(loc=pts_esp_local, scale=std_local, size=n_sims)
    sim_pts_v = rng.normal(loc=pts_esp_visita, scale=std_visita, size=n_sims)
    total_pts = sim_pts_l + sim_pts_v
    diferencia_l = sim_pts_l - sim_pts_v

    linea_ref = linea_total if linea_total is not None else round(total_calibrado, 1)
    spread_ref = handicap_local if handicap_local is not None else round(-margen_calibrado, 1)

    probabilidades = {
        "Ganador Local (ML)": round(float(np.mean(sim_pts_l > sim_pts_v) * 100), 2),
        "Ganador Visita (ML)": round(float(np.mean(sim_pts_v > sim_pts_l) * 100), 2),
        f"Over {linea_ref} Puntos": round(float(np.mean(total_pts > linea_ref) * 100), 2),
        f"Under {linea_ref} Puntos": round(float(np.mean(total_pts < linea_ref) * 100), 2),
        f"Local Hándicap ({spread_ref:+})": round(float(np.mean((diferencia_l + spread_ref) > 0) * 100), 2),
        f"Visita Hándicap ({-spread_ref:+})": round(float(np.mean((-diferencia_l - spread_ref) > 0) * 100), 2),
    }

    metadatos = {
        "deporte": "BALONCESTO",
        "puntos_esperados_local": round(float(pts_esp_local), 1),
        "puntos_esperados_visita": round(float(pts_esp_visita), 1),
        "total_proyectado": round(float(total_calibrado), 1),
        "simulaciones": n_sims
    }

    return probabilidades, metadatos


def _extraer_linea_mercado(nombre_mercado: str) -> float:
    """
    Extrae la línea numérica únicamente en mercados con línea (Over/Under/Hándicap).
    Devuelve 0.0 para mercados sin línea (1X2, Doble Oportunidad, ML, Ambos Marcan).
    """
    m = str(nombre_mercado or "").lower()
    tiene_linea = any(k in m for k in ("over", "under", "más", "mas", "menos", "handicap", "hándicap", "margen"))
    if not tiene_linea:
        return 0.0

    match = re.search(r"[-+]?\d*\.?\d+", m)
    return float(match.group()) if match else 0.0


def evaluar_valor_esperado(
    probabilidades: Dict[str, float],
    cuotas_reales: Dict[str, float],
    deporte: str = "futbol",
    banca_cop: float = 1_000_000,
    confianza: str = "media",
    dictamen_contexto: str = "RESPALDA",
    cuota_minima: float = 1.45,
    top_n: int = 2
) -> List[Dict[str, Any]]:
    """
    Cruza probabilidades de Montecarlo contra cuotas reales, aplica Shrinkage (Módulo 1),
    filtra con los frenos de salida (veto inmediato si BLOQUEA/RECHAZA, EV <= 30%,
    divergencia <= 30 pts, máx 2 picks) y calcula Stake Kelly Blindado (Módulo 2).
    """
    # CORRECCIÓN 1 (CRÍTICA): Si el Auditor Contextual veta el partido, devolver [] de inmediato
    dictamen_norm = (dictamen_contexto or "RESPALDA").strip().upper()
    if "BLOQUEA" in dictamen_norm or "RECHAZA" in dictamen_norm:
        return []

    resultados = []
    deporte_norm = "nba" if "baloncesto" in deporte.lower() or "nba" in deporte.lower() else "futbol"

    for mercado, prob_cruda_pct in probabilidades.items():
        cuota = cuotas_reales.get(mercado)
        if cuota is None or cuota < cuota_minima:
            continue

        # 1. MÓDULO 1: Calibrar probabilidad (Shrinkage hacia 1/cuota y topes por deporte)
        prob_cal_pct, prob_imp_pct, cuota_justa, ev_pct = calibrar_probabilidad(
            prob_modelo_cruda=prob_cruda_pct,
            cuota_betplay=cuota,
            deporte=deporte_norm
        )

        # 2. FRENOS DE SALIDA CONGELADOS (coherentes con consejo_ia.py)
        divergencia = abs(prob_cal_pct - prob_imp_pct)
        if ev_pct <= 0.0 or ev_pct > 30.0:
            continue
        if divergencia > 30.0:
            continue

        # 3. MÓDULO 2: Stake Kelly Blindado (Quarter-Kelly + Topes + Penalización por Riesgo)
        kelly_info = calcular_stake_kelly(
            prob_modelo_pct=prob_cal_pct,
            cuota_betplay=cuota,
            banca_cop=banca_cop,
            confianza=confianza,
            dictamen_contexto=dictamen_contexto
        )

        if not kelly_info["ejecutable"]:
            continue

        resultados.append({
            "Mercado": mercado,
            "Linea": _extraer_linea_mercado(mercado),
            "Cuota_BetPlay": round(float(cuota), 2),
            "Cuota_Justa": cuota_justa,
            "Prob_Modelo_%": prob_cal_pct,
            "Prob_Implicita_%": prob_imp_pct,
            "EV_%": ev_pct,
            "ventaja_edge_pct": round(prob_cal_pct - prob_imp_pct, 2),
            "stake_kelly_25_pct": kelly_info["stake_pct"],
            "stake_cop": kelly_info["stake_cop"],
            "unidades": kelly_info["unidades"],
            "ejecutable": kelly_info["ejecutable"],
            "motivo_stake": kelly_info["motivo"],
        })

    # Ordenar priorizando mayor EV calibrado y probabilidad, respetando límite estricto top_n=2
    resultados.sort(key=lambda x: (x["EV_%"], x["Prob_Modelo_%"]), reverse=True)
    return resultados[:top_n]


# Bloque de prueba rápida ejecutando directamente este archivo
if __name__ == "__main__":
    print("Nucleo Montecarlo v1.0 (Congelado) OK.")
    datos_ejemplo = pd.DataFrame({
        "fecha": pd.date_range("2026-09-01", periods=8, freq="7D"),
        "deporte": ["FUTBOL"] * 8,
        "liga": ["LIGA_BETPLAY"] * 8,
        "local": ["Millonarios", "America de Cali", "Millonarios", "Atletico Nacional", "Millonarios", "Independiente Medellin", "Millonarios", "Junior"],
        "visitante": ["Junior", "America de Cali", "Independiente Medellin", "America de Cali", "Atletico Nacional", "America de Cali", "Deportivo Cali", "America de Cali"],
        "goles_local": [2, 1, 1, 2, 3, 1, 2, 0],
        "goles_visitante": [0, 1, 1, 2, 1, 1, 0, 1]
    })

    probs, meta = simular_futbol_montecarlo(datos_ejemplo, "Millonarios", "America de Cali", linea_total=2.5)
    cuotas_mock = {"Local (1)": 1.85, "1X (Local o Empate)": 1.25, "Over 1.5 Goles": 1.48, "Over 2.5 Goles": 2.15, "Ambos Marcan (SI)": 1.95}

    # Prueba normal
    top_mercados = evaluar_valor_esperado(probs, cuotas_mock, deporte="futbol", banca_cop=1_000_000, dictamen_contexto="RESPALDA")
    # Prueba veto BLOQUEA (debe devolver [])
    veto_test = evaluar_valor_esperado(probs, cuotas_mock, deporte="futbol", banca_cop=1_000_000, dictamen_contexto="BLOQUEA")

    print("Metadatos:", meta)
    print("Test BLOQUEA (debe ser []):", veto_test)
    for m in top_mercados:
        print("Pick Calibrado:", m)