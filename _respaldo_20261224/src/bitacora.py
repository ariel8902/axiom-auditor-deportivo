import csv
import datetime as dt
import pathlib
import re
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

RUTA_CSV = pathlib.Path(__file__).resolve().parent.parent / "historial_picks.csv"
ZONA_CO = ZoneInfo("America/Bogota")

COLUMNAS = [
    "Fecha",
    "Hora",
    "Competicion",
    "Partido",
    "Pick",
    "Prob_Modelo_%",
    "Cuota_Justa",
    "Cuota_Tomada",
    "EV_%",
    "Dictamen_Auditor",
    "Stake_Sugerido",
    "Cuota_Cierre",
    "Resultado",
    "Ganancia_Neta",
    "Marcador_Real",
    "Margen_vs_Linea",
    "Lectura_Auditoria",
]


def _normalizar_clave(texto: Any) -> str:
    return re.sub(r"\s+", " ", str(texto or "").strip().lower())


def _a_float_seguro(valor: Any) -> Optional[float]:
    """Convierte a float tolerando strings vacios, porcentajes (%) y comas decimales."""
    if valor is None:
        return None
    if isinstance(valor, (int, float)):
        return float(valor)
    limpio = str(valor).strip().replace("%", "").replace(",", ".")
    if not limpio or limpio.lower() in {"none", "nan", "n/a", "-"}:
        return None
    try:
        return float(limpio)
    except ValueError:
        return None


def registrar_picks_aprobados(
    competicion: str,
    equipo_local: str,
    equipo_visita: str,
    tabla_completa: List[Dict[str, Any]],
    auditoria_txt: str,
    veredicto_txt: str,
) -> int:
    """Guarda en historial_picks.csv los mercados aprobados por el Juez, evitando duplicados del mismo dia."""
    if not veredicto_txt or "NO OPERAR" in veredicto_txt.upper():
        return 0

    bloque_aprobadas = veredicto_txt.split("LECTURA CONTEXTUAL")[0]
    ver_norm = _normalizar_clave(bloque_aprobadas)

    partido = f"{equipo_local} vs {equipo_visita}".strip()
    ahora = dt.datetime.now(ZONA_CO)
    fecha_hoy = ahora.strftime("%Y-%m-%d")
    hora_hoy = ahora.strftime("%H:%M")

    aud_up = (auditoria_txt or "").upper()
    if "RESPALDA CON RIESGO" in aud_up:
        dictamen = "RESPALDA CON RIESGO"
        stake = "Bajo / Minimo"
    elif "DESACUERDO" in aud_up:
        return 0
    else:
        dictamen = "RESPALDA"
        stake = "Estandar"

    aprobados: List[Dict[str, Any]] = []
    for fila in tabla_completa or []:
        mercado = str(fila.get("Mercado") or "").strip()
        prob = _a_float_seguro(fila.get("Prob_Modelo_%"))
        cuota = _a_float_seguro(fila.get("Cuota_BetPlay"))
        ev = _a_float_seguro(fila.get("EV_%"))

        if not mercado or prob is None or cuota is None or ev is None:
            continue

        if cuota >= 1.45 and prob >= 65.0 and ev > 0:
            merc_norm = _normalizar_clave(mercado)
            # Valida coincidencia directa o por parte final tras guion (ej. "total de goles - menos de 2.5")
            sub_merc = _normalizar_clave(mercado.split("-")[-1]) if "-" in mercado else merc_norm
            if merc_norm in ver_norm or (len(sub_merc) >= 6 and sub_merc in ver_norm):
                aprobados.append({
                    "Mercado": mercado,
                    "Prob_Modelo_%": prob,
                    "Cuota_Justa": _a_float_seguro(fila.get("Cuota_Justa")) or 0.0,
                    "Cuota_BetPlay": cuota,
                    "EV_%": ev,
                })

    if not aprobados:
        return 0

    existentes = set()
    if RUTA_CSV.exists():
        with RUTA_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for r in reader:
                existentes.add((
                    str(r.get("Fecha") or "").strip(),
                    _normalizar_clave(r.get("Partido")),
                    _normalizar_clave(r.get("Pick")),
                ))

    escribir_header = not RUTA_CSV.exists() or RUTA_CSV.stat().st_size == 0
    nuevos = 0
    with RUTA_CSV.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNAS, delimiter=";")
        if escribir_header:
            writer.writeheader()
        for fila in aprobados:
            pick = fila["Mercado"]
            clave = (fecha_hoy, _normalizar_clave(partido), _normalizar_clave(pick))
            if clave in existentes:
                continue
            writer.writerow({
                "Fecha": fecha_hoy,
                "Hora": hora_hoy,
                "Competicion": competicion,
                "Partido": partido,
                "Pick": pick,
                "Prob_Modelo_%": f"{fila['Prob_Modelo_%']:.2f}".replace(".", ","),
                "Cuota_Justa": f"{fila['Cuota_Justa']:.2f}".replace(".", ","),
                "Cuota_Tomada": f"{fila['Cuota_BetPlay']:.2f}".replace(".", ","),
                "EV_%": f"{fila['EV_%']:.2f}".replace(".", ","),
                "Dictamen_Auditor": dictamen,
                "Stake_Sugerido": stake,
                "Cuota_Cierre": "",
                "Resultado": "",
                "Ganancia_Neta": "",
                "Marcador_Real": "",
                "Margen_vs_Linea": "",
                "Lectura_Auditoria": "",
            })
            existentes.add(clave)
            nuevos += 1
    return nuevos