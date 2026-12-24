# ==============================================================================
# ORQUESTADOR FINAL + PRUEBA DE ESTRÉS COMPLETA
# Une: lector_cuotas (Módulo 1) -> filtros consejo_ia -> gestion_stake (Módulo 2)
# ==============================================================================

import math
from lector_cuotas import calibrar_proyeccion, calibrar_probabilidad
from gestion_stake import (
    calcular_stake_kelly,
    aplicar_control_exposicion_diaria,
    formatear_reporte_telegram,
    despachar_telegram,
)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _poisson_le(k: int, lam: float) -> float:
    total = 0.0
    for i in range(k + 1):
        total += (math.exp(-lam) * (lam ** i)) / math.factorial(i)
    return total


def simular_probabilidad_base(proj_cal: float, linea: float, mercado: str, deporte: str) -> float:
    m = mercado.lower()
    if deporte == "nba":
        sigma = 11.5 if "handicap" in m or "margen" in m else 13.5
        z = (linea - proj_cal) / sigma if "under" in m or "menos" in m else (proj_cal - linea) / sigma
        return _normal_cdf(z)
    # Fútbol (Poisson)
    if "under" in m or "menos" in m:
        return _poisson_le(int(math.floor(linea)), proj_cal)
    return 1.0 - _poisson_le(int(math.floor(linea)), proj_cal)


def evaluar_partido_completo(
    partido: str,
    competicion: str,
    deporte: str,
    mercados_crudos: list[dict],
    banca_cop: float,
    fecha_str: str = "24/11/2026",
) -> dict:
    tabla_mercados = []

    # 1. MÓDULO 1: Calibración previa por deporte
    for m in mercados_crudos:
        tipo_mkt = "margen" if any(k in m["Mercado"].lower() for k in ("handicap", "hándicap", "margen")) else "total"
        proj_cal = calibrar_proyeccion(
            proyeccion_cruda=m["Proyeccion_Cruda"],
            linea_mercado=m["Linea"],
            tipo_mercado=tipo_mkt,
            deporte=deporte,
            factor_bajas=m.get("Factor_Bajas", 1.0),
        )
        prob_cruda = simular_probabilidad_base(proj_cal, m["Linea"], m["Mercado"], deporte)
        prob_mod_pct, prob_imp_pct, cuota_justa, ev_pct = calibrar_probabilidad(
            prob_modelo_cruda=prob_cruda,
            cuota_betplay=m["Cuota_BetPlay"],
            deporte=deporte,
        )
        tabla_mercados.append({
            "Equipo": m["Equipo"],
            "Mercado": m["Mercado"],
            "Linea": m["Linea"],
            "Cuota_BetPlay": m["Cuota_BetPlay"],
            "Cuota_Justa": cuota_justa,
            "Prob_Modelo_%": prob_mod_pct,
            "Prob_Implicita_%": prob_imp_pct,
            "EV_%": ev_pct,
            "Dictamen": m.get("Dictamen", "RESPALDA"),
            "Confianza": m.get("Confianza", "Media"),
        })

    # 2. FRENOS DE SALIDA (Reglas congeladas de consejo_ia.py)
    aprobados = []
    bloqueados = []
    familias_vistas = set()

    for fila in tabla_mercados:
        div = abs(fila["Prob_Modelo_%"] - fila["Prob_Implicita_%"])
        familia = "total" if any(k in fila["Mercado"].lower() for k in ("under", "over", "menos", "mas")) else "lado"

        if "BLOQUEA" in fila["Dictamen"].upper():
            bloqueados.append((fila["Mercado"], "Bloqueado por contexto"))
            continue
        if fila["Cuota_BetPlay"] < 1.45:
            bloqueados.append((fila["Mercado"], f"Cuota < 1.45 ({fila['Cuota_BetPlay']})"))
            continue
        if fila["EV_%"] <= 0.0 or fila["EV_%"] > 30.0:
            bloqueados.append((fila["Mercado"], f"EV fuera de rango (0%..30%): {fila['EV_%']}%"))
            continue
        if div > 30.0:
            bloqueados.append((fila["Mercado"], f"Divergencia > 30 pts ({div:.1f})"))
            continue
        if familia in familias_vistas:
            bloqueados.append((fila["Mercado"], f"Duplicado familia ({familia})"))
            continue

        familias_vistas.add(familia)
        aprobados.append(fila)
        if len(aprobados) == 2:
            break

    # 3. MÓDULO 2: Kelly Blindado + Control de Exposición Diaria
    for item in aprobados:
        item["stake"] = calcular_stake_kelly(
            prob_modelo_pct=item["Prob_Modelo_%"],
            cuota_betplay=item["Cuota_BetPlay"],
            banca_cop=banca_cop,
            confianza=item["Confianza"],
            dictamen_contexto=item["Dictamen"],
        )

    aprobados = aplicar_control_exposicion_diaria(aprobados, banca_cop)

    reporte_tg = formatear_reporte_telegram(
        fecha_str=fecha_str,
        partido=partido,
        competicion=competicion,
        picks_aprobados=aprobados,
        banca_cop=banca_cop,
    )

    return {
        "tabla_mercados": tabla_mercados,
        "aprobados": aprobados,
        "bloqueados": bloqueados,
        "reporte_telegram": reporte_tg,
    }


if __name__ == "__main__":
    BANCA = 1_000_000

    casos_estres = [
        {
            "partido": "Lakers vs Jazz (Sin Riesgo)",
            "competicion": "NBA",
            "deporte": "nba",
            "mercados": [{
                "Equipo": "Total",
                "Mercado": "Under 231.5",
                "Linea": 231.5,
                "Cuota_BetPlay": 1.53,
                "Proyeccion_Cruda": 211.0,
                "Dictamen": "RESPALDA",
                "Confianza": "Alta",
            }],
        },
        {
            "partido": "Lakers vs Jazz (Con Riesgo)",
            "competicion": "NBA",
            "deporte": "nba",
            "mercados": [{
                "Equipo": "Total",
                "Mercado": "Under 231.5",
                "Linea": 231.5,
                "Cuota_BetPlay": 1.53,
                "Proyeccion_Cruda": 211.0,
                "Dictamen": "RESPALDA CON RIESGO",
                "Confianza": "Alta",
            }],
        },
        {
            "partido": "Kings vs Spurs (Desborde +201%)",
            "competicion": "NBA",
            "deporte": "nba",
            "mercados": [{
                "Equipo": "Kings",
                "Mercado": "Handicap Kings",
                "Linea": 6.5,
                "Cuota_BetPlay": 3.75,
                "Proyeccion_Cruda": -12.2,
                "Dictamen": "RESPALDA",
                "Confianza": "Media",
            }],
        },
        {
            "partido": "America de Cali vs Deportivo Cali",
            "competicion": "Liga BetPlay",
            "deporte": "futbol",
            "mercados": [{
                "Equipo": "Total",
                "Mercado": "Menos de 2.5 Goles",
                "Linea": 2.5,
                "Cuota_BetPlay": 1.64,
                "Proyeccion_Cruda": 1.60,
                "Dictamen": "RESPALDA",
                "Confianza": "Alta",
            }],
        },
    ]

    for c in casos_estres:
        res = evaluar_partido_completo(
            partido=c["partido"],
            competicion=c["competicion"],
            deporte=c["deporte"],
            mercados_crudos=c["mercados"],
            banca_cop=BANCA,
        )
        print("=" * 60)
        print(res["reporte_telegram"])
        if res["bloqueados"]:
            print("BLOQUEADOS:", res["bloqueados"])