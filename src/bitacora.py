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
    "Stake_COP",
    "Accion_Juez",
    "Regla_Juez",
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
    dictamen_post: str = "",
    accion_juez: str = "",
    regla_juez: str = "",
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

    # El dictamen que manda es el del panel (incluye juez y candado), no el texto suelto de Aleia.
    dictamen = (dictamen_post or "").strip().upper()
    if dictamen == "BLOQUEA":
        return 0
    if not dictamen:
        aud_up = (auditoria_txt or "").upper()
        if "RESPALDA CON RIESGO" in aud_up:
            dictamen = "RESPALDA CON RIESGO"
        elif "DESACUERDO" in aud_up:
            return 0
        else:
            dictamen = "RESPALDA"
    aprobados: List[Dict[str, Any]] = []
    for fila in tabla_completa or []:
        mercado = str(fila.get("Mercado") or "").strip()
        prob = _a_float_seguro(fila.get("Prob_Modelo_%"))
        cuota = _a_float_seguro(fila.get("Cuota_BetPlay"))
        ev = _a_float_seguro(fila.get("EV_%"))
        stake_pct = _a_float_seguro(fila.get("Stake_%"))

        if not mercado or prob is None or cuota is None or ev is None:
            continue
        if stake_pct is None or stake_pct <= 0 or ev <= 0:
            continue

        aprobados.append({
            "Mercado": mercado,
            "Prob_Modelo_%": prob,
            "Cuota_Justa": _a_float_seguro(fila.get("Cuota_Justa")) or 0.0,
            "Cuota_BetPlay": cuota,
            "EV_%": ev,
            "Stake_%": stake_pct,
            "Stake_COP": _a_float_seguro(str(fila.get("Stake_COP") or "").replace("$", "").replace(".", "")) or 0.0,
        })

    if not aprobados:
        return 0

    # Migracion: si el encabezado viejo no coincide, reescribir alineando columnas.
    if RUTA_CSV.exists() and RUTA_CSV.stat().st_size > 0:
        with RUTA_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            lector = csv.DictReader(f, delimiter=";")
            if lector.fieldnames != COLUMNAS:
                filas_viejas = list(lector)
                with RUTA_CSV.open("w", encoding="utf-8-sig", newline="") as fw:
                    w = csv.DictWriter(fw, fieldnames=COLUMNAS, delimiter=";", extrasaction="ignore")
                    w.writeheader()
                    for rv in filas_viejas:
                        w.writerow({c: (rv.get(c) or "") for c in COLUMNAS})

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
                                "Stake_Sugerido": f"{fila['Stake_%']:.2f}%".replace(".", ","),
                "Cuota_Cierre": "",
                "Resultado": "",
                "Ganancia_Neta": "",
                "Marcador_Real": "",
                "Margen_vs_Linea": "",
                "Lectura_Auditoria": "",
                "Stake_COP": f"{fila['Stake_COP']:.0f}",
                "Accion_Juez": accion_juez,
                "Regla_Juez": regla_juez,
            })
            existentes.add(clave)
            nuevos += 1
    return nuevos

RUTA_CONTRA = RUTA_CSV.parent / "contrafactual_picks.csv"
COLUMNAS_CONTRA = COLUMNAS + ["Motivo_Veto"]

def registrar_contrafactual(competicion, equipo_local, equipo_visita, tabla_completa,
                            accion_juez="", regla_juez="", motivo_veto=""):
    """Guarda picks vetados que habrian sido aprobados, para calificar despues si el veto salvo o costo."""
    partido = f"{equipo_local} vs {equipo_visita}".strip()
    ahora = dt.datetime.now(ZONA_CO)
    fecha_hoy, hora_hoy = ahora.strftime("%Y-%m-%d"), ahora.strftime("%H:%M")
    candidatos = []
    for fila in tabla_completa or []:
        if str(fila.get("Motivo_Filtro") or "APROBADO").strip().upper() != "APROBADO":
            continue
        mercado = str(fila.get("Mercado") or "").strip()
        prob = _a_float_seguro(fila.get("Prob_Modelo_%"))
        cuota = _a_float_seguro(fila.get("Cuota_BetPlay"))
        ev = _a_float_seguro(fila.get("EV_%"))
        if not mercado or prob is None or cuota is None or ev is None or ev <= 0:
            continue
        candidatos.append((mercado, prob, cuota, ev, _a_float_seguro(fila.get("Cuota_Justa")) or 0.0))
    if not candidatos:
        return 0
    existentes = set()
    if RUTA_CONTRA.exists():
        with RUTA_CONTRA.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter=";"):
                existentes.add((str(r.get("Fecha") or "").strip(),
                                _normalizar_clave(r.get("Partido")),
                                _normalizar_clave(r.get("Pick"))))
    escribir_header = not RUTA_CONTRA.exists() or RUTA_CONTRA.stat().st_size == 0
    nuevos = 0
    with RUTA_CONTRA.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNAS_CONTRA, delimiter=";")
        if escribir_header:
            writer.writeheader()
        for mercado, prob, cuota, ev, justa in candidatos:
            clave = (fecha_hoy, _normalizar_clave(partido), _normalizar_clave(mercado))
            if clave in existentes:
                continue
            fila_out = {c: "" for c in COLUMNAS_CONTRA}
            fila_out.update({
                "Fecha": fecha_hoy, "Hora": hora_hoy, "Competicion": competicion,
                "Partido": partido, "Pick": mercado,
                "Prob_Modelo_%": f"{prob:.2f}".replace(".", ","),
                "Cuota_Justa": f"{justa:.2f}".replace(".", ","),
                "Cuota_Tomada": f"{cuota:.2f}".replace(".", ","),
                "EV_%": f"{ev:.2f}".replace(".", ","),
                "Dictamen_Auditor": "BLOQUEA", "Stake_Sugerido": "0,00%",
                "Stake_COP": "0", "Accion_Juez": accion_juez or "",
                "Regla_Juez": regla_juez or "", "Motivo_Veto": motivo_veto or "",
            })
            writer.writerow(fila_out)
            existentes.add(clave)
            nuevos += 1
    return nuevos
