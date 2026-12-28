from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

FUENTES_VALIDAS: Set[str] = {
    "oficial_club",
    "liga_oficial",
    "periodista_identificado",
}
ESTADOS_VALIDOS: Set[str] = {"confirmado", "dudoso", "rumor"}
ROLES_VALIDOS: Set[str] = {"titular_sensible", "titular", "suplente", "sin_dato"}
EQUIPOS_VALIDOS: Set[str] = {"LOCAL", "VISITA"}
MERCADOS_VALIDOS: Set[str] = {
    "ambos_marcan",
    "handicap",
    "total",
    "resultado",
    "todos",
}

CSV_CONTRAFACTUAL = Path("data/bitacora_sombra_contrafactual.csv")
COLUMNAS_CONTRAFACTUAL: List[str] = [
    "timestamp_utc",
    "fecha_partido",
    "competicion",
    "partido",
    "modo_perfil",
    "mercado",
    "cuota_betplay",
    "prob_modelo_pct",
    "ev_pct",
    "accion",
    "regla",
    "id_hecho",
    "rol_fuente",
    "motivo",
    "stake_original_pct",
    "stake_final_pct",
    "stake_original_cop",
    "stake_final_cop",
    "unidades_originales",
    "unidades_finales",
    "resultado_final",
    "habria_ganado",
]


def _a_float_seguro(valor: Any, default: Optional[float] = None) -> Optional[float]:
    if valor is None or isinstance(valor, bool):
        return default
    if isinstance(valor, (int, float)):
        return float(valor)
    texto = str(valor).strip().replace(",", ".")
    if not texto:
        return default
    try:
        return float(texto)
    except ValueError:
        return default


def _parsear_bool_estricto(valor: Any) -> bool:
    if isinstance(valor, bool):
        return valor
    if isinstance(valor, (int, float)):
        return valor == 1
    if isinstance(valor, str):
        return valor.strip().lower() in {"true", "si", "sí", "1", "yes"}
    return False


def _parsear_iso_utc(valor: Any) -> Optional[datetime]:
    if not valor or not isinstance(valor, str):
        return None
    texto = valor.strip()
    if texto.endswith("Z"):
        texto = texto[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(texto)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalizar_fecha_iso(valor: Any) -> str:
    txt = str(valor or "").strip()
    if not txt:
        return ""
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y"):
        try:
            return datetime.strptime(txt, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    dt = _parsear_iso_utc(txt)
    if dt is not None:
        return dt.strftime("%Y-%m-%d")
    return txt.lower()


def _clasificar_mercado_detalle(
    mercado_raw: Any,
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Orden estricto:
      1. ambos_marcan
      2. handicap / spread
      3. total (over / under)
      4. resultado
    """
    m = str(mercado_raw or "").strip().lower()
    m_norm = (
        m.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace(",", ".")
    )

    if re.search(r"\b(btts|ambos\s+marcan|ambos\s+anotan)\b", m_norm):
        if re.search(r"\b(si|yes)\b", m_norm):
            lado: Optional[str] = "si"
        elif re.search(r"\bno\b", m_norm):
            lado = "no"
        else:
            lado = None
        return "ambos_marcan", lado, None

    if re.search(r"\b(handicap|h[aá]ndicap|spread)\b", m_norm) or re.search(
        r"\b(local|visita|visitante)\s*[+-]\d+(?:\.\d+)?(?:\s*(?:pts|puntos|goles))?\b",
        m_norm,
    ):
        if "local" in m_norm:
            lado = "LOCAL"
        elif "visita" in m_norm or "visitante" in m_norm:
            lado = "VISITA"
        else:
            lado = None
        return "handicap", lado, None

    es_over = bool(re.search(r"\b(over|mas\s+de)\b", m_norm))
    es_under = bool(re.search(r"\b(under|menos\s+de)\b", m_norm))
    if es_over or es_under or re.search(r"\btotal\b", m_norm):
        dir_tot = "over" if es_over else ("under" if es_under else None)
        if "local" in m_norm:
            lado = "LOCAL"
        elif "visita" in m_norm or "visitante" in m_norm:
            lado = "VISITA"
        else:
            lado = "AMBOS"
        return "total", lado, dir_tot

    if (
        re.search(r"\b(local\s*\(1\)|ganador\s+local|ml\s+local)\b", m_norm)
        or m_norm.strip() == "1"
    ):
        return "resultado", "LOCAL", None
    if (
        re.search(r"\b(visita\s*\(2\)|ganador\s+visita|ml\s+visita)\b", m_norm)
        or m_norm.strip() == "2"
    ):
        return "resultado", "VISITA", None
    if (
        re.search(r"\b(1x|doble\s+oportunidad.*1x|sin\s+empate.*local)\b", m_norm)
    ):
        return "resultado", "LOCAL", None
    if (
        re.search(r"\b(x2|doble\s+oportunidad.*x2|sin\s+empate.*visita)\b", m_norm)
    ):
        return "resultado", "VISITA", None

    return "resultado", "NEUTRAL", None


def _normalizar_mercado(mercado_raw: Any) -> str:
    return _clasificar_mercado_detalle(mercado_raw)[0]


def calcular_direccion_codigo(hecho: Dict[str, Any], pick_mercado: Any) -> str:
    eq_hecho = str(hecho.get("equipo") or "").strip().upper()
    if eq_hecho not in EQUIPOS_VALIDOS:
        return "neutral"

    tipo_mkt, lado_pick, dir_tot = _clasificar_mercado_detalle(pick_mercado)
    es_defensivo = _parsear_bool_estricto(hecho.get("es_defensivo"))

    if tipo_mkt in {"resultado", "handicap"}:
        if lado_pick not in {"LOCAL", "VISITA"}:
            return "neutral"
        return "contra" if eq_hecho == lado_pick else "a_favor"

    if tipo_mkt == "total":
        if dir_tot == "over":
            return "a_favor" if es_defensivo else "contra"
        if dir_tot == "under":
            return "contra" if es_defensivo else "a_favor"
        return "neutral"

    if tipo_mkt == "ambos_marcan":
        if es_defensivo:
            return "neutral"
        if lado_pick == "si":
            return "contra"
        if lado_pick == "no":
            return "a_favor"
        return "neutral"

    return "neutral"


def validar_y_parsear_json_aleia(payload: Any) -> Dict[str, Any]:
    vacio: Dict[str, Any] = {
        "formato_valido": False,
        "partido_verificado": False,
        "partido_ya_arranco": False,
        "meta_partido": {},
        "hechos": [],
        "hechos_recibidos": 0,
        "hechos_aceptados": 0,
    }
    if isinstance(payload, str):
        limpio = payload.strip()
        if limpio.startswith("```"):
            limpio = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                limpio,
                flags=re.IGNORECASE | re.DOTALL,
            ).strip()
        try:
            data = json.loads(limpio)
        except json.JSONDecodeError:
            return vacio
    elif isinstance(payload, dict):
        data = payload
    else:
        return vacio

    if not isinstance(data, dict):
        return vacio

    meta_partido = (
        data.get("meta_partido")
        if isinstance(data.get("meta_partido"), dict)
        else {}
    )
    raw_hechos = (
        data.get("hechos") if isinstance(data.get("hechos"), list) else []
    )

    hechos_validos: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_hechos, start=1):
        if not isinstance(item, dict):
            continue
        equipo = str(item.get("equipo") or "").strip().upper()
        fuente_tipo = str(item.get("fuente_tipo") or "").strip().lower()
        estado = str(item.get("estado") or "").strip().lower()
        hora_hecho_dt = _parsear_iso_utc(item.get("hora_hecho_utc"))

        if equipo not in EQUIPOS_VALIDOS or fuente_tipo not in FUENTES_VALIDAS:
            continue
        if estado not in {"confirmado", "dudoso"}:
            continue

        rol = str(item.get("rol") or "sin_dato").strip().lower()
        rol = rol if rol in ROLES_VALIDOS else "sin_dato"

        mercado_raw = str(item.get("mercado_afectado") or "").strip().lower()
        mercado_afectado = (
            mercado_raw if mercado_raw in MERCADOS_VALIDOS else "todos"
        )

        hechos_validos.append(
            {
                "id_hecho": str(item.get("id_hecho") or f"H-{idx:03d}").strip(),
                "descripcion": str(item.get("descripcion") or "").strip(),
                "equipo": equipo,
                "jugador": str(item.get("jugador") or "").strip(),
                "rol": rol,
                "rol_fuente": "llm_no_verificado",
                "es_defensivo": _parsear_bool_estricto(
                    item.get("es_defensivo")
                ),
                "es_defensivo_fuente": "llm_no_verificado",
                "estado": estado,
                "fuente_tipo": fuente_tipo,
                "hora_hecho_utc": (
                    hora_hecho_dt.isoformat()
                    if hora_hecho_dt is not None
                    else None
                ),
                "mercado_afectado": mercado_afectado,
            }
        )

    return {
        "formato_valido": True,
        "partido_verificado": _parsear_bool_estricto(
            data.get("partido_verificado", False)
        ),
        "partido_ya_arranco": _parsear_bool_estricto(
            data.get("partido_ya_arranco", False)
        ),
        "meta_partido": meta_partido,
        "hechos": hechos_validos,
        "hechos_recibidos": len(raw_hechos),
        "hechos_aceptados": len(hechos_validos),
    }
def _hecho_reflejado_en_pinnacle_por_mercado(
    hecho: Dict[str, Any],
    pick_mercado: Any,
    hora_cuotas_dt: Optional[datetime],
    snapshots_pinnacle: Optional[Dict[str, Dict[str, Any]]],
) -> bool:
    """
    Exige dos capturas de la MISMA magnitud (linea_t1 y linea_t2) para el mercado del pick.
    Sin t1/t2 reales de la misma línea, devuelve False.
    """
    if not isinstance(snapshots_pinnacle, dict) or not snapshots_pinnacle:
        return False
    tipo_mkt, lado_pick, dir_tot = _clasificar_mercado_detalle(pick_mercado)
    snap = snapshots_pinnacle.get(tipo_mkt)
    if not isinstance(snap, dict):
        return False

    t1_val = _a_float_seguro(snap.get("linea_t1"))
    t2_val = _a_float_seguro(snap.get("linea_t2"))
    ts_t1 = _parsear_iso_utc(snap.get("timestamp_t1_utc"))
    ts_t2 = _parsear_iso_utc(snap.get("timestamp_t2_utc"))
    hora_hecho = _parsear_iso_utc(hecho.get("hora_hecho_utc"))
    if None in (t1_val, t2_val, ts_t1, ts_t2, hora_hecho):
        return False
    if not (ts_t1 <= hora_hecho <= ts_t2):
        return False
    if hora_cuotas_dt is not None and ts_t2 > hora_cuotas_dt:
        return False

    delta = t2_val - t1_val
    if delta == 0:
        return False

    eq_hecho = str(hecho.get("equipo") or "").upper()
    if tipo_mkt == "total":
        if dir_tot == "over":
            return delta < 0
        if dir_tot == "under":
            return delta > 0
        return False
    if tipo_mkt in {"resultado", "handicap"}:
        if eq_hecho == "LOCAL" and lado_pick == "LOCAL":
            return delta > 0
        if eq_hecho == "VISITA" and lado_pick == "VISITA":
            return delta < 0
        return False
    return False


def _juez_estatico_v1(
    hechos_aleia: Any,
    pick: Dict[str, Any],
    hora_cuotas: Any,
    contexto_partido: Optional[Dict[str, str]] = None,
    hechos_resimulados: Optional[Set[str]] = None,
    snapshots_pinnacle: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[str, str, float, Dict[str, Any]]:
    stake_orig = float(
        _a_float_seguro(pick.get("Stake_%", pick.get("stake", 0.0)), 0.0)
        or 0.0
    )
    pick_mercado = pick.get("Mercado", pick.get("mercado", "todos"))
    hora_cuotas_dt = _parsear_iso_utc(hora_cuotas)
    resim_ids = set(hechos_resimulados or set())

    parsed = validar_y_parsear_json_aleia(hechos_aleia)
    print(f"[JUEZ] Hechos Aleia: recibidos={parsed.get('hechos_recibidos', 0)} aceptados={parsed.get('hechos_aceptados', 0)}")
    if not parsed["formato_valido"]:
        return (
            "RECORTE_STAKE",
            "S6",
            0.5,
            {
                "id_hecho": "",
                "rol_fuente": "sin_dato",
                "motivo": "S6: Aleia no devolvió JSON válido; no se inventa veto.",
                "stake_original_pct": stake_orig,
                "stake_final_pct": round(stake_orig * 0.5, 4),
                "registrar_contrafactual": False,
                "bajas_confirmadas_no_modeladas": [],
            },
        )

    if parsed["partido_ya_arranco"]:
        return (
            "VETO_DURO",
            "V1",
            0.0,
            {
                "id_hecho": "V1",
                "rol_fuente": "sistema",
                "motivo": "V1: partido_ya_arranco=true.",
                "stake_original_pct": stake_orig,
                "stake_final_pct": 0.0,
                "registrar_contrafactual": True,
                "bajas_confirmadas_no_modeladas": [],
            },
        )

    if contexto_partido:
        meta_p = parsed.get("meta_partido") or {}
        for campo in ("fecha", "torneo"):
            esp = str(contexto_partido.get(campo) or "").strip().lower()
            rec = str(meta_p.get(campo) or "").strip().lower()
            if campo == "fecha" and esp and rec:
                if _normalizar_fecha_iso(esp) != _normalizar_fecha_iso(rec):
                    return (
                        "VETO_DURO",
                        "V2",
                        0.0,
                        {
                            "id_hecho": "V2",
                            "rol_fuente": "sistema",
                            "motivo": f"V2: mismatch en fecha (esperado={esp}, recibido={rec}).",
                            "stake_original_pct": stake_orig,
                            "stake_final_pct": 0.0,
                            "registrar_contrafactual": True,
                            "bajas_confirmadas_no_modeladas": [],
                        },
                    )
            elif esp and rec and esp != rec:
                return (
                    "VETO_DURO",
                    "V2",
                    0.0,
                    {
                        "id_hecho": "V2",
                        "rol_fuente": "sistema",
                        "motivo": f"V2: mismatch en {campo} (esperado={esp}, recibido={rec}).",
                        "stake_original_pct": stake_orig,
                        "stake_final_pct": 0.0,
                        "registrar_contrafactual": True,
                        "bajas_confirmadas_no_modeladas": [],
                    },
                )

    if not parsed["partido_verificado"]:
        return (
            "RECORTE_STAKE",
            "S6",
            0.5,
            {
                "id_hecho": "",
                "rol_fuente": "sin_dato",
                "motivo": "S6: partido_verificado=false; no se vetan hechos no verificados.",
                "stake_original_pct": stake_orig,
                "stake_final_pct": round(stake_orig * 0.5, 4),
                "registrar_contrafactual": False,
                "bajas_confirmadas_no_modeladas": [],
            },
        )

    if not parsed["hechos"]:
        return (
            "RECORTE_STAKE",
            "S7",
            0.5,
            {
                "id_hecho": "",
                "rol_fuente": "sin_dato",
                "motivo": "S7 (0.5x): Aleia no entrego hechos estructurados; juez sin datos para validar bajas.",
                "stake_original_pct": stake_orig,
                "stake_final_pct": round(stake_orig * 0.5, 4),
                "registrar_contrafactual": True,
                "bajas_confirmadas_no_modeladas": [],
            },
        )

    hechos_pendientes = [
        h for h in parsed["hechos"] if h["id_hecho"] not in resim_ids
    ]
    tipo_mkt_pick = _clasificar_mercado_detalle(pick_mercado)[0]

    bajas_confirmadas_contra_no_modeladas: List[str] = []
    for h in hechos_pendientes:
        dir_calc = calcular_direccion_codigo(h, pick_mercado)
        toca = (
            h["mercado_afectado"] == "todos"
            or h["mercado_afectado"] == tipo_mkt_pick
        )
        reflejado = False  # Exencion Pinnacle desactivada: no hay capturas t1/t2 reales (decision A)
        if (
            h["estado"] == "confirmado"
            and dir_calc == "contra"
            and toca
            and not reflejado
        ):
            bajas_confirmadas_contra_no_modeladas.append(
                h["jugador"] or h["descripcion"] or h["id_hecho"]
            )

    for h in hechos_pendientes:
        dir_calc = calcular_direccion_codigo(h, pick_mercado)
        toca = (
            h["mercado_afectado"] == "todos"
            or h["mercado_afectado"] == tipo_mkt_pick
        )
        reflejado = False  # Exencion Pinnacle desactivada: no hay capturas t1/t2 reales (decision A)
        if (
            h["estado"] == "confirmado"
            and h["rol"] == "titular_sensible"
            and dir_calc == "contra"
            and toca
            and not reflejado
        ):
            return (
                "VETO_DURO",
                "V3",
                0.0,
                {
                    "id_hecho": h["id_hecho"],
                    "rol_fuente": h["rol_fuente"],
                    "motivo": f"V3: {h['descripcion']} ({h['jugador']}) [dir={dir_calc}, def={h['es_defensivo']}]",
                    "stake_original_pct": stake_orig,
                    "stake_final_pct": 0.0,
                    "registrar_contrafactual": True,
                    "bajas_confirmadas_no_modeladas": bajas_confirmadas_contra_no_modeladas,
                },
            )

    for h in hechos_pendientes:
        dir_calc = calcular_direccion_codigo(h, pick_mercado)
        toca = (
            h["mercado_afectado"] == "todos"
            or h["mercado_afectado"] == tipo_mkt_pick
        )
        reflejado = False  # Exencion Pinnacle desactivada: no hay capturas t1/t2 reales (decision A)
        if (
            h["estado"] == "dudoso"
            and h["rol"] == "titular_sensible"
            and dir_calc == "contra"
            and h["fuente_tipo"] in {"oficial_club", "liga_oficial"}
            and toca
            and not reflejado
        ):
            return (
                "RECORTE_STAKE",
                "R1",
                0.5,
                {
                    "id_hecho": h["id_hecho"],
                    "rol_fuente": h["rol_fuente"],
                    "motivo": f"R1 (0.5x): {h['descripcion']} ({h['jugador']}) [dir={dir_calc}, def={h['es_defensivo']}]",
                    "stake_original_pct": stake_orig,
                    "stake_final_pct": round(stake_orig * 0.5, 4),
                    "registrar_contrafactual": True,
                    "bajas_confirmadas_no_modeladas": bajas_confirmadas_contra_no_modeladas,
                },
            )

    if not hechos_pendientes:
        return (
            "SEGUIR_NORMAL",
            "S5",
            1.0,
            {
                "id_hecho": "",
                "rol_fuente": "sistema",
                "motivo": "S5: sin hechos pendientes.",
                "stake_original_pct": stake_orig,
                "stake_final_pct": stake_orig,
                "registrar_contrafactual": False,
                "bajas_confirmadas_no_modeladas": bajas_confirmadas_contra_no_modeladas,
            },
        )

    if all(h["rol"] == "suplente" for h in hechos_pendientes):
        return (
            "SEGUIR_NORMAL",
            "S2",
            1.0,
            {
                "id_hecho": hechos_pendientes[0]["id_hecho"],
                "rol_fuente": "llm_no_verificado",
                "motivo": "S2: suplente no veta ni recorta.",
                "stake_original_pct": stake_orig,
                "stake_final_pct": stake_orig,
                "registrar_contrafactual": False,
                "bajas_confirmadas_no_modeladas": bajas_confirmadas_contra_no_modeladas,
            },
        )

    return (
        "SEGUIR_NORMAL",
        "S1",
        1.0,
        {
            "id_hecho": "",
            "rol_fuente": "llm_no_verificado",
            "motivo": "S1: sin veto ni recorte.",
            "stake_original_pct": stake_orig,
            "stake_final_pct": stake_orig,
            "registrar_contrafactual": False,
            "bajas_confirmadas_no_modeladas": bajas_confirmadas_contra_no_modeladas,
        },
    )


def _registrar_contrafactual_csv(
    competicion: str,
    partido: str,
    fecha_partido: str,
    pick: Dict[str, Any],
    accion: str,
    regla: str,
    log_juez: Optional[Dict[str, Any]] = None,
    modo_perfil: str = "N/D",
    banca_cop: Optional[float] = None,
    ruta_csv: Path = CSV_CONTRAFACTUAL,
) -> bool:
    """
    Registra una fila en el CSV contrafactual con deduplicación tolerante.
    Nunca revienta el flujo del panel; devuelve False si falla.
    """
    try:
        log = log_juez if isinstance(log_juez, dict) else {}
        pk = pick if isinstance(pick, dict) else {}

        mercado = str(
            pk.get("Mercado") or pk.get("mercado") or "N/D"
        ).strip()
        cuota = _a_float_seguro(
            pk.get("Cuota_BetPlay") or pk.get("cuota_betplay") or pk.get("cuota")
        )
        prob_pct = _a_float_seguro(
            pk.get("Prob_Modelo_%") or pk.get("prob_modelo_pct") or pk.get("prob_pct")
        )
        ev_pct = _a_float_seguro(
            pk.get("EV_%") or pk.get("ev_pct") or pk.get("ev")
        )

        stake_orig_pct = _a_float_seguro(
            log.get("stake_original_pct"),
            _a_float_seguro(pk.get("Stake_%") or pk.get("stake"), 0.0) or 0.0,
        ) or 0.0
        stake_final_pct = _a_float_seguro(
            log.get("stake_final_pct"),
            stake_orig_pct,
        ) or 0.0

        banca_val = _a_float_seguro(banca_cop)
        stake_orig_cop = (
            round(banca_val * (stake_orig_pct / 100.0), 2)
            if banca_val is not None
            else ""
        )
        stake_final_cop = (
            round(banca_val * (stake_final_pct / 100.0), 2)
            if banca_val is not None
            else ""
        )

        unidades_orig = _a_float_seguro(pk.get("Unidades") or pk.get("unidades"))
        if unidades_orig is None:
            unidades_orig = round(stake_orig_pct, 4)
        factor_stake = (
            (stake_final_pct / stake_orig_pct) if stake_orig_pct > 0 else 0.0
        )
        unidades_finales = round(unidades_orig * factor_stake, 4)

        id_hecho = str(log.get("id_hecho") or "").strip()
        accion_txt = str(accion or "").strip()
        regla_txt = str(regla or "").strip()

        ruta_csv.parent.mkdir(parents=True, exist_ok=True)
        archivo_nuevo_o_vacio = (
            not ruta_csv.exists() or ruta_csv.stat().st_size == 0
        )

        if not archivo_nuevo_o_vacio:
            with ruta_csv.open("r", encoding="utf-8", newline="") as f_read:
                for fila in csv.DictReader(f_read):
                    if (
                        fila.get("fecha_partido") == fecha_partido
                        and fila.get("partido") == partido
                        and fila.get("mercado") == mercado
                        and fila.get("accion") == accion_txt
                        and fila.get("regla") == regla_txt
                        and fila.get("id_hecho") == id_hecho
                    ):
                        return True

        fila_nueva: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "fecha_partido": str(fecha_partido or "").strip(),
            "competicion": str(competicion or "").strip(),
            "partido": str(partido or "").strip(),
            "modo_perfil": str(modo_perfil or "N/D").strip(),
            "mercado": mercado,
            "cuota_betplay": "" if cuota is None else cuota,
            "prob_modelo_pct": "" if prob_pct is None else prob_pct,
            "ev_pct": "" if ev_pct is None else ev_pct,
            "accion": accion_txt,
            "regla": regla_txt,
            "id_hecho": id_hecho,
            "rol_fuente": str(log.get("rol_fuente") or "sin_dato").strip(),
            "motivo": str(log.get("motivo") or "").strip(),
            "stake_original_pct": stake_orig_pct,
            "stake_final_pct": stake_final_pct,
            "stake_original_cop": stake_orig_cop,
            "stake_final_cop": stake_final_cop,
            "unidades_originales": unidades_orig,
            "unidades_finales": unidades_finales,
            "resultado_final": "",
            "habria_ganado": "",
        }

        with ruta_csv.open("a", encoding="utf-8", newline="") as f_write:
            writer = csv.DictWriter(
                f_write,
                fieldnames=COLUMNAS_CONTRAFACTUAL,
                extrasaction="ignore",
            )
            if archivo_nuevo_o_vacio:
                writer.writeheader()
            writer.writerow(fila_nueva)
        return True
    except Exception:
        return False


def liquidar_contrafactual_csv(
    fecha_partido: str,
    partido: str,
    mercado: str,
    resultado_final: str,
    cuota_betplay: float,
    ruta_csv: Path = CSV_CONTRAFACTUAL,
) -> int:
    if not ruta_csv.exists():
        return 0
    res_up = str(resultado_final or "").strip().upper()
    if res_up not in {"GANADO", "PERDIDO", "NULO"}:
        return 0
    try:
        with ruta_csv.open("r", encoding="utf-8", newline="") as f:
            filas = list(csv.DictReader(f))
        actualizadas = 0
        for r in filas:
            if (
                r.get("fecha_partido") == fecha_partido
                and r.get("partido") == partido
                and r.get("mercado") == mercado
            ):
                r["resultado_final"] = res_up
                stake_orig = _a_float_seguro(r.get("stake_original_pct"), 0.0) or 0.0
                if res_up == "GANADO":
                    r["habria_ganado"] = str(
                        round((float(cuota_betplay) - 1.0) * stake_orig, 4)
                    )
                elif res_up == "PERDIDO":
                    r["habria_ganado"] = str(-stake_orig)
                else:
                    r["habria_ganado"] = "0.0"
                actualizadas += 1
        if actualizadas:
            with ruta_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=COLUMNAS_CONTRAFACTUAL,
                    extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerows(filas)
        return actualizadas
    except Exception:
        return 0