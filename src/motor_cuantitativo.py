# ==============================================================================
# MOTOR CUANTITATIVO / NUCLEO MONTECARLO v1.2.1 (SINCRONIZADO)
# Integra Módulo 1 (Calibración por deporte) + Módulo 2 (Kelly Blindado)
# ==============================================================================

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Módulos congelados de Calibración (Módulo 1) y Banca (Módulo 2)
from gestion_stake import calcular_stake_kelly
from lector_cuotas import calibrar_probabilidad, calibrar_proyeccion

RUTA_CSV_DEFECTO = Path(__file__).resolve().parent.parent / "datos" / "estadisticas_maestra.csv"


def _num_seguro(valor: Any, default: float = 0.0) -> float:
    if valor is None or isinstance(valor, bool):
        return default
    try:
        num = float(str(valor).replace(",", "."))
        return default if not math.isfinite(num) else num
    except (TypeError, ValueError):
        return default


def cargar_datos_maestros(ruta_csv: Path = RUTA_CSV_DEFECTO) -> pd.DataFrame:
    """Carga y limpia el archivo CSV maestro de estadísticas."""
    ruta = Path(ruta_csv)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo maestro en: {ruta}")

    df = pd.read_csv(ruta)
    df.columns = [c.strip().lower() for c in df.columns]

    df["deporte"] = df["deporte"].astype(str).str.strip().str.upper()
    df["liga"] = df["liga"].astype(str).str.strip().str.upper()
    df["local"] = df["local"].astype(str).str.strip()
    df["visitante"] = df["visitante"].astype(str).str.strip()
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")

    return df.sort_values(by="fecha", ascending=True).reset_index(drop=True)


def obtener_equipos_disponibles(df: pd.DataFrame, liga: str) -> List[str]:
    """Devuelve lista ordenada de equipos únicos disponibles en una liga."""
    sub = df[df["liga"] == str(liga or "").strip().upper()]
    equipos = sorted(set(sub["local"].dropna().unique()).union(set(sub["visitante"].dropna().unique())))
    return equipos


def _promedio_ponderado(serie: pd.Series, decaimiento: float = 0.92) -> float:
    """Calcula un promedio dando mayor peso a los partidos más recientes."""
    valores = pd.to_numeric(serie, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(valores)
    if n == 0:
        return 0.0
    pesos = np.array([decaimiento ** (n - 1 - i) for i in range(n)], dtype=float)
    denom = float(np.sum(pesos))
    return float(np.sum(valores * pesos) / denom) if denom > 0.0 else 0.0


def _metrica_ofensiva(df_sub: pd.DataFrame, col_goles: str, col_xg: str) -> pd.Series:
    """Combina goles reales (70%) con xG/tiros (30%) si está disponible."""
    goles = pd.to_numeric(df_sub[col_goles], errors="coerce").fillna(0.0)
    if col_xg in df_sub.columns and df_sub[col_xg].notna().any():
        xg_limpio = pd.to_numeric(df_sub[col_xg], errors="coerce").fillna(goles)
        return (0.70 * goles) + (0.30 * xg_limpio)
    return goles


def simular_futbol_montecarlo(
    df_liga: pd.DataFrame,
    local: str,
    visitante: str,
    linea_total: float = None,
    factor_bajas_local: float = 1.0,
    factor_bajas_visita: float = 1.0,
    n_sims: int = 10000,
    semilla: int = 42,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Ejecuta simulaciones de Poisson-Montecarlo para fútbol."""
    n_sim = max(1000, int(_num_seguro(n_sims, 10000)))
    rng = np.random.default_rng(int(_num_seguro(semilla, 42)))

    prom_liga_local = max(_num_seguro(df_liga["goles_local"].mean(), 1.35), 0.5)
    prom_liga_visita = max(_num_seguro(df_liga["goles_visitante"].mean(), 1.15), 0.5)

    hist_local = df_liga[df_liga["local"].str.lower() == str(local).strip().lower()].tail(15)
    hist_visita = df_liga[df_liga["visitante"].str.lower() == str(visitante).strip().lower()].tail(15)

    if len(hist_local) < 2 or len(hist_visita) < 2:
        raise ValueError(
            f"Muestra insuficiente en CSV para {local} (local) o {visitante} (visita). Mínimo 2 partidos por condición."
        )

    ataque_l = _promedio_ponderado(_metrica_ofensiva(hist_local, "goles_local", "xg_o_tiros_local")) / prom_liga_local
    defensa_l = max(_promedio_ponderado(hist_local["goles_visitante"]), 0.15) / prom_liga_visita

    ataque_v = _promedio_ponderado(_metrica_ofensiva(hist_visita, "goles_visitante", "xg_o_tiros_visita")) / prom_liga_visita
    defensa_v = max(_promedio_ponderado(hist_visita["goles_local"]), 0.15) / prom_liga_local

    fb_l = max(0.5, min(1.3, _num_seguro(factor_bajas_local, 1.0)))
    fb_v = max(0.5, min(1.3, _num_seguro(factor_bajas_visita, 1.0)))

    lambda_local_crudo = max(0.20, float(ataque_l * defensa_v * prom_liga_local * fb_l))
    lambda_visita_crudo = max(0.20, float(ataque_v * defensa_l * prom_liga_visita * fb_v))

    lambda_local = round(
        calibrar_proyeccion(
            proyeccion_cruda=lambda_local_crudo,
            linea_mercado=None,
            tipo_mercado="total",
            deporte="futbol",
        ),
        3,
    )
    lambda_visita = round(
        calibrar_proyeccion(
            proyeccion_cruda=lambda_visita_crudo,
            linea_mercado=None,
            tipo_mercado="total",
            deporte="futbol",
        ),
        3,
    )

    sim_goles_l = rng.poisson(lam=lambda_local, size=n_sim)
    sim_goles_v = rng.poisson(lam=lambda_visita, size=n_sim)
    total_goles = sim_goles_l + sim_goles_v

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
        "linea_total_ref": _num_seguro(linea_total, 0.0) if linea_total is not None else None,
        "simulaciones": n_sim,
        "muestra_local": len(hist_local),
        "muestra_visita": len(hist_visita),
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
    semilla: int = 42,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Ejecuta simulaciones Gaussianas de Montecarlo para Baloncesto (NBA/Ligas)."""
    n_sim = max(1000, int(_num_seguro(n_sims, 10000)))
    rng = np.random.default_rng(int(_num_seguro(semilla, 42)))

    prom_liga_l = max(_num_seguro(df_liga["goles_local"].mean(), 114.0), 80.0)
    prom_liga_v = max(_num_seguro(df_liga["goles_visitante"].mean(), 113.0), 80.0)

    hist_local = df_liga[df_liga["local"].str.lower() == str(local).strip().lower()].tail(15)
    hist_visita = df_liga[df_liga["visitante"].str.lower() == str(visitante).strip().lower()].tail(15)

    if len(hist_local) < 2 or len(hist_visita) < 2:
        raise ValueError(f"Muestra insuficiente en CSV para {local} o {visitante} en Baloncesto.")

    fb_l = max(0.75, min(1.15, _num_seguro(factor_bajas_local, 1.0)))
    fb_v = max(0.75, min(1.15, _num_seguro(factor_bajas_visita, 1.0)))

    ratio_ataque_l = max(0.75, min(1.25, _promedio_ponderado(hist_local["goles_local"]) / prom_liga_l))
    ratio_def_v = max(0.75, min(1.25, _promedio_ponderado(hist_visita["goles_local"]) / prom_liga_l))
    pts_crudos_local = max(60.0, prom_liga_l * ratio_ataque_l * ratio_def_v * fb_l)

    ratio_ataque_v = max(0.75, min(1.25, _promedio_ponderado(hist_visita["goles_visitante"]) / prom_liga_v))
    ratio_def_l = max(0.75, min(1.25, _promedio_ponderado(hist_local["goles_visitante"]) / prom_liga_v))
    pts_crudos_visita = max(60.0, prom_liga_v * ratio_ataque_v * ratio_def_l * fb_v)

    total_crudo = pts_crudos_local + pts_crudos_visita
    margen_crudo_local = pts_crudos_local - pts_crudos_visita

    total_calibrado = calibrar_proyeccion(
        proyeccion_cruda=total_crudo,
        linea_mercado=linea_total,
        tipo_mercado="total",
        deporte="nba",
    )
    linea_margen_mercado = -_num_seguro(handicap_local, 0.0) if handicap_local is not None else None
    margen_calibrado = calibrar_proyeccion(
        proyeccion_cruda=margen_crudo_local,
        linea_mercado=linea_margen_mercado,
        tipo_mercado="margen",
        deporte="nba",
    )

    pts_esp_local = (total_calibrado + margen_calibrado) / 2.0
    pts_esp_visita = (total_calibrado - margen_calibrado) / 2.0

    std_local = max(_num_seguro(hist_local["goles_local"].std(ddof=1), 12.5), 12.5)
    std_visita = max(_num_seguro(hist_visita["goles_visitante"].std(ddof=1), 12.5), 12.5)

    sim_pts_l = rng.normal(loc=pts_esp_local, scale=std_local, size=n_sim)
    sim_pts_v = rng.normal(loc=pts_esp_visita, scale=std_visita, size=n_sim)
    total_pts = sim_pts_l + sim_pts_v
    diferencia_l = sim_pts_l - sim_pts_v

    linea_ref = _num_seguro(linea_total, round(total_calibrado, 1)) if linea_total is not None else round(total_calibrado, 1)
    spread_ref = _num_seguro(handicap_local, round(-margen_calibrado, 1)) if handicap_local is not None else round(-margen_calibrado, 1)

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
        "simulaciones": n_sim,
    }
    return probabilidades, metadatos


def _extraer_linea_mercado(nombre_mercado: str) -> float:
    m = str(nombre_mercado or "").lower()
    if not any(k in m for k in ("over", "under", "más", "mas", "menos", "handicap", "hándicap", "margen")):
        return 0.0
    match = re.search(r"[-+]?\d*\.?\d+", m)
    return _num_seguro(match.group(), 0.0) if match else 0.0


def evaluar_valor_esperado(
    probabilidades: Dict[str, float],
    cuotas_reales: Dict[str, float],
    deporte: str = "futbol",
    banca_cop: float = 1_000_000,
    confianza: str = "media",
    dictamen_contexto: str = "RESPALDA",
    cuota_minima: float = 1.45,
    top_n: int = 1,
) -> List[Dict[str, Any]]:
    """Cruza probabilidades de Montecarlo contra cuotas reales y calcula Stake Kelly Blindado."""
    dictamen_norm = (dictamen_contexto or "RESPALDA").strip().upper()
    if "BLOQUEA" in dictamen_norm or "RECHAZA" in dictamen_norm:
        return []

    resultados = []
    deporte_norm = "nba" if any(k in (deporte or "").lower() for k in ("baloncesto", "nba", "basket")) else "futbol"
    ev_max = 16.0 if deporte_norm == "nba" else 18.0
    div_max = 18.0 if deporte_norm == "nba" else 22.0

    for mercado, prob_cruda_pct in (probabilidades or {}).items():
        cuota = _num_seguro((cuotas_reales or {}).get(mercado), 0.0)
        if cuota < cuota_minima:
            continue

        p_raw = _num_seguro(prob_cruda_pct, -1.0)
        if p_raw <= 0.0 or p_raw >= 100.0:
            continue

        try:
            prob_cal_pct, prob_imp_pct, cuota_justa, ev_pct = calibrar_probabilidad(
                prob_modelo_cruda=p_raw,
                cuota_betplay=cuota,
                deporte=deporte_norm,
            )
        except ValueError:
            continue

        if ev_pct <= 0.0 or ev_pct > ev_max or abs(prob_cal_pct - prob_imp_pct) > div_max:
            continue

        kelly_info = calcular_stake_kelly(
            prob_modelo_pct=prob_cal_pct,
            cuota_betplay=cuota,
            banca_cop=banca_cop,
            confianza=confianza,
            dictamen_contexto=dictamen_contexto,
        )
        if not kelly_info.get("ejecutable"):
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

    resultados.sort(key=lambda x: (x["EV_%"], x["Prob_Modelo_%"]), reverse=True)
    return resultados[: max(0, int(top_n))]