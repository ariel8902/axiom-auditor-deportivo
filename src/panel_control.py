import csv
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import time
import unicodedata
import pandas as pd
import requests
import streamlit as st

ZONA_CO = timezone(timedelta(hours=-5))
ARCHIVO_BITACORA_SOMBRA = Path(__file__).resolve().parent.parent / "datos" / "bitacora_sombra_pinnacle.csv"

COLUMNAS_BITACORA_SOMBRA = [
    "timestamp_registro_utc",
    "fecha_partido_cot",
    "liga",
    "equipo_local",
    "equipo_visita",
    "game_id_apisports",
    "fuente_mercado",
    "es_fallback_bet365",
    "timestamp_captura_utc",
    "hubo_resimulacion",
    "axiom_local_puro",
    "axiom_visita_puro",
    "axiom_total_puro",
    "axiom_margen_local_puro",
    "pinnacle_linea_total",
    "pinnacle_cuota_over",
    "pinnacle_cuota_under",
    "prob_sin_vig_over",
    "prob_sin_vig_under",
    "vig_total",
    "mercado_media_total_estimada",
    "delta_total",
    "estado_total",
    "w_total_aplicado",
    "ajuste_total",
    "equilibrada_total_sombra",
    "pinnacle_linea_home",
    "pinnacle_cuota_home_ah",
    "pinnacle_cuota_away_ah",
    "prob_sin_vig_home_ah",
    "prob_sin_vig_away_ah",
    "vig_handicap",
    "pinnacle_linea_margen_local",
    "mercado_media_margen_estimada",
    "delta_margen",
    "estado_margen",
    "w_margen_aplicado",
    "ajuste_margen",
    "equilibrada_margen_local_sombra",
    "equilibrada_local_sombra",
    "equilibrada_visita_sombra",
    "sigma_total",
    "sigma_margen",
    "alerta_auditoria",
    "motivo_sin_consenso",
    "dictamen_final",
    "total_real",
    "margen_local_real",
    "pinnacle_linea_cierre_total",
    "pinnacle_linea_cierre_home",
]


def _cargar_env_local() -> None:
    """Carga variables desde .env en la raíz del proyecto para ejecución local (localhost:8501)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for linea in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            l = linea.strip()
            if not l or l.startswith("#") or "=" not in l:
                continue
            clave, valor = l.split("=", 1)
            clave = clave.strip()
            valor = valor.strip().strip('"').strip("'")
            if clave and clave not in os.environ:
                os.environ[clave] = valor


_cargar_env_local()

from lector_cuotas import calibrar_probabilidad
from gestion_stake import (
    calcular_stake_kelly,
    aplicar_control_exposicion_diaria,
    sanitizar_texto_plano,
)
from puente_aleia import consultar_parte_oficial_aleia

from ingesta_deportiva import (
    LIGAS_SOPORTADAS,
    sincronizar_todas_las_ligas,
    obtener_inteligencia_completa_partido,
    obtener_consenso_pinnacle,
    obtener_consenso_pinnacle_odds_api,
    calcular_proyeccion_equilibrada_sombra,
    _obtener_api_sports_key,
)
from nucleo_montecarlo import (
    cargar_matriz,
    ejecutar_simulacion_montecarlo,
    evaluar_todos_los_mercados,
)
from consejo_ia import (
    REGLA_AUDITORIA_DISCIPLINA,
    consultar_consejo_ia,
    enviar_alerta_telegram,
    evaluar_candado_under_residual,
    extraer_tokens_nombre_baja,
)

_RE_LINEA_BAJA_ALEIA = re.compile(
    r"^\s*[-*•]?\s*.+?-\s*(?:out|baja|doubt|doubtful|questionable|probable)\s*\([^)]+\)",
    re.IGNORECASE,
)


def _a_float_seguro(valor, default=None):
    if valor is None or isinstance(valor, bool):
        return default
    if isinstance(valor, (int, float)):
        return default if valor != valor else float(valor)
    texto = str(valor).strip().replace(",", ".")
    if not texto or texto.lower() in {"none", "nan", "null", "n/a", "-"}:
        return default
    try:
        num = float(texto)
        return default if num != num else num
    except (TypeError, ValueError):
        return default


def _norm_tokens_equipo(nombre: str) -> set[str]:
    s = unicodedata.normalize("NFKD", str(nombre or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return {t for t in s.split() if len(t) >= 3}


def _token_apodo_equipo(nombre: str) -> str:
    """Devuelve el último token distintivo (apodo) normalizado, ej. 'lakers', 'clippers', 'suns'."""
    s = unicodedata.normalize("NFKD", str(nombre or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if len(t) >= 3]
    return tokens[-1] if tokens else ""


def _resolver_game_id_apisports(
    competicion: str,
    eq_loc: str,
    eq_vis: str,
    fecha_str: str,
    ttl_ok_seg: int = 21600,
    ttl_error_seg: int = 120,
) -> str | None:
    """
    Resuelve el game_id de API-Sports en ventana de 3 fechas (ayer, hoy, mañana)
    para cubrir desfase UTC vs. COT. Exige coincidencia del apodo (último token)
    y desempata por cercanía temporal al mediodía COT de `fecha_base`.
    """
    api_key = _obtener_api_sports_key()
    if not api_key:
        return None

    comp_low = str(competicion or "").lower()
    if "nba" in comp_low:
        league_id = "12"
    elif "euroliga" in comp_low or "euroleague" in comp_low:
        league_id = "120"
    else:
        return None

    try:
        fecha_base = datetime.strptime(fecha_str, "%Y-%m-%d").date()
    except ValueError:
        fecha_base = datetime.now(ZONA_CO).date()

    ancla = datetime(fecha_base.year, fecha_base.month, fecha_base.day, 12, 0, tzinfo=ZONA_CO).timestamp()

    fechas_ventana = [
        (fecha_base + timedelta(days=d)).strftime("%Y-%m-%d")
        for d in (-1, 0, 1)
    ]

    cache_games = st.session_state.setdefault("cache_games_apisports", {})
    ahora = time.time()
    juegos_ventana: list[dict] = []
    ids_vistos: set[str] = set()

    for f_txt in fechas_ventana:
        cache_key = f"{league_id}|{f_txt}"
        entry = cache_games.get(cache_key)
        juegos_dia = None

        if isinstance(entry, dict) and "_ts" in entry:
            ttl_activo = ttl_ok_seg if entry.get("ok") else ttl_error_seg
            if (ahora - entry["_ts"]) < ttl_activo:
                juegos_dia = entry.get("juegos") or []

        if juegos_dia is None:
            ok_req = False
            juegos_dia = []
            try:
                r = requests.get(
                    "https://v1.basketball.api-sports.io/games",
                    params={"league": league_id, "date": f_txt},
                    headers={"x-apisports-key": api_key},
                    timeout=10,
                )
                if r.status_code == 200:
                    juegos_dia = r.json().get("response") or []
                    ok_req = True
            except Exception:
                juegos_dia = []
                ok_req = False
            cache_games[cache_key] = {"_ts": ahora, "ok": ok_req and bool(juegos_dia), "juegos": juegos_dia}

        for j in juegos_dia:
            jid = str(j.get("id", "")).strip()
            if jid and jid not in ids_vistos:
                ids_vistos.add(jid)
                juegos_ventana.append(j)

    if not juegos_ventana:
        return None

    apodo_loc = _token_apodo_equipo(eq_loc)
    apodo_vis = _token_apodo_equipo(eq_vis)
    tk_loc = _norm_tokens_equipo(eq_loc)
    tk_vis = _norm_tokens_equipo(eq_vis)
    if not apodo_loc or not apodo_vis:
        return None

    candidatos: list[tuple[int, float, str]] = []
    for j in juegos_ventana:
        teams = j.get("teams") or {}
        home_nom = (teams.get("home") or {}).get("name", "")
        away_nom = (teams.get("away") or {}).get("name", "")

        apodo_h = _token_apodo_equipo(home_nom)
        apodo_a = _token_apodo_equipo(away_nom)

        if apodo_loc == apodo_h and apodo_vis == apodo_a:
            tk_h = _norm_tokens_equipo(home_nom)
            tk_a = _norm_tokens_equipo(away_nom)
            score = len(tk_loc & tk_h) + len(tk_vis & tk_a)
            ts_juego = _a_float_seguro(j.get("timestamp"))
            diff_ts = abs(ts_juego - ancla) if ts_juego is not None else float("inf")
            candidatos.append((score, -diff_ts, str(j.get("id", "")).strip()))

    if not candidatos:
        return None

    candidatos.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if len(candidatos) > 1 and candidatos[0][0] == candidatos[1][0] and candidatos[0][1] == candidatos[1][1]:
        return None
    return candidatos[0][2]


def _calcular_sombra_desde_meta(
    competicion: str,
    eq_loc: str,
    eq_vis: str,
    fecha_str: str,
    meta: dict,
) -> dict | None:
    """Calcula la proyección en sombra desde `meta`, aplana el consenso y no inventa margen 0.0."""
    if not _es_nba(competicion) or not isinstance(meta, dict):
        return None

    total_ax = _a_float_seguro(meta.get("total_proyectado"))
    pts_loc = _a_float_seguro(meta.get("pts_local", meta.get("local_proyectado")))
    pts_vis = _a_float_seguro(meta.get("pts_visita", meta.get("visita_proyectado")))
    margen_ax = _a_float_seguro(meta.get("margen_local", meta.get("spread_local")))

    tiene_margen_real = (pts_loc is not None and pts_vis is not None) or (margen_ax is not None)
    if pts_loc is None or pts_vis is None:
        if total_ax is None:
            return None
        m_ref = margen_ax if margen_ax is not None else 0.0
        pts_loc = (total_ax + m_ref) / 2.0
        pts_vis = (total_ax - m_ref) / 2.0

    # Primario: The Odds API (temporada 2026-2027 en vivo, cuotas Pinnacle)
    consenso = obtener_consenso_pinnacle_odds_api(competicion, eq_loc, eq_vis)
    game_id = str(consenso.get("game_id") or "") if consenso.get("ok") else None

    # Respaldo: API-Sports solo si The Odds API no encontró el partido
    if not consenso.get("ok"):
        gid_ap = _resolver_game_id_apisports(competicion, eq_loc, eq_vis, fecha_str)
        if gid_ap:
            consenso_ap = obtener_consenso_pinnacle(gid_ap)
            if consenso_ap.get("ok"):
                consenso = consenso_ap
                game_id = gid_ap

    sombra = calcular_proyeccion_equilibrada_sombra(
        axiom_local=pts_loc,
        axiom_visita=pts_vis,
        consenso_pinnacle=consenso,
        competicion=competicion,
    )

    # Guardar valores puros originales de AXIOM (evita reconstrucciones frágiles)
    sombra["axiom_local_puro"] = round(float(pts_loc), 2) if tiene_margen_real else None
    sombra["axiom_visita_puro"] = round(float(pts_vis), 2) if tiene_margen_real else None

    # Aplanado de trazabilidad y datos crudos del consenso para la bitácora
    ou = consenso.get("over_under") or {}
    ah = consenso.get("handicap") or {}
    sombra["game_id_apisports"] = game_id
    sombra["es_fallback_bet365"] = bool(consenso.get("es_fallback_bet365", sombra.get("es_fallback_bet365", False)))
    sombra["timestamp_captura"] = consenso.get("timestamp_captura") or sombra.get("timestamp_captura")
    sombra["pinnacle_cuota_over"] = ou.get("over")
    sombra["pinnacle_cuota_under"] = ou.get("under")
    sombra["prob_sin_vig_over"] = ou.get("prob_sin_vig_over")
    sombra["prob_sin_vig_under"] = ou.get("prob_sin_vig_under")
    sombra["vig_total"] = ou.get("vig")
    sombra["pinnacle_linea_home"] = ah.get("linea_home")
    sombra["pinnacle_cuota_home_ah"] = ah.get("home")
    sombra["pinnacle_cuota_away_ah"] = ah.get("away")
    sombra["prob_sin_vig_home_ah"] = ah.get("prob_sin_vig_home")
    sombra["prob_sin_vig_away_ah"] = ah.get("prob_sin_vig_away")
    sombra["vig_handicap"] = ah.get("vig")
    sombra["motivo_sin_consenso"] = consenso.get("motivo") if not consenso.get("ok") else None

    # Si no hubo margen real del modelo, anular toda la reconstrucción dependiente del margen
    if not tiene_margen_real:
        sombra["axiom_margen_local"] = None
        sombra["mercado_media_margen_estimada"] = None
        sombra["estado_margen"] = "SIN_MARGEN_MODELO"
        sombra["ajuste_margen"] = 0.0
        sombra["delta_margen"] = None
        sombra["equilibrada_margen_local"] = None
        sombra["equilibrada_local"] = None
        sombra["equilibrada_visita"] = None

    return sombra


def _registrar_fila_bitacora_sombra_csv(
    competicion: str,
    eq_loc: str,
    eq_vis: str,
    fecha_partido_cot: str,
    sombra: dict | None,
    hubo_resimulacion: bool,
    dictamen_final: str,
) -> tuple[bool, str]:
    """
    Registra una fila en datos/bitacora_sombra_pinnacle.csv (separador ';')
    solo en el Paso 3, con deduplicación tanto con consenso como sin consenso.
    """
    if not sombra or not isinstance(sombra, dict):
        return False, "Sin objeto sombra para registrar."

    ARCHIVO_BITACORA_SOMBRA.parent.mkdir(parents=True, exist_ok=True)
    gid = str(sombra.get("game_id_apisports") or "")
    ts_cap = str(sombra.get("timestamp_captura") or "")
    ax_tot = str(sombra.get("axiom_total") or "")
    motivo_sc = str(sombra.get("motivo_sin_consenso") or "")

    if gid or ts_cap:
        clave_nueva = (gid, ts_cap, ax_tot)
    else:
        clave_nueva = (fecha_partido_cot, eq_loc, eq_vis, ax_tot, motivo_sc)

    archivo_existe = ARCHIVO_BITACORA_SOMBRA.exists() and ARCHIVO_BITACORA_SOMBRA.stat().st_size > 0
    if archivo_existe:
        try:
            with ARCHIVO_BITACORA_SOMBRA.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, delimiter=";")
                if reader.fieldnames != COLUMNAS_BITACORA_SOMBRA:
                    return False, "Encabezado de bitacora_sombra_pinnacle.csv no coincide; no se escribió fila."
                for row in reader:
                    r_gid = str(row.get("game_id_apisports") or "")
                    r_ts = str(row.get("timestamp_captura_utc") or "")
                    r_tot = str(row.get("axiom_total_puro") or "")
                    if r_gid or r_ts:
                        clave_existente = (r_gid, r_ts, r_tot)
                    else:
                        clave_existente = (
                            str(row.get("fecha_partido_cot") or ""),
                            str(row.get("equipo_local") or ""),
                            str(row.get("equipo_visita") or ""),
                            r_tot,
                            str(row.get("motivo_sin_consenso") or ""),
                        )
                    if clave_existente == clave_nueva:
                        return False, "Duplicado omitido en bitácora sombra."
        except Exception as exc:
            return False, f"Error leyendo bitácora sombra: {exc}"

    fila = {
        "timestamp_registro_utc": datetime.now(timezone.utc).isoformat(),
        "fecha_partido_cot": fecha_partido_cot,
        "liga": competicion,
        "equipo_local": eq_loc,
        "equipo_visita": eq_vis,
        "game_id_apisports": gid,
        "fuente_mercado": sombra.get("fuente") or "",
        "es_fallback_bet365": bool(sombra.get("es_fallback_bet365", False)) if sombra.get("ok") else "",
        "timestamp_captura_utc": ts_cap,
        "hubo_resimulacion": bool(hubo_resimulacion),
        "axiom_local_puro": sombra.get("axiom_local_puro") if sombra.get("axiom_local_puro") is not None else "",
        "axiom_visita_puro": sombra.get("axiom_visita_puro") if sombra.get("axiom_visita_puro") is not None else "",
        "axiom_total_puro": sombra.get("axiom_total") if sombra.get("axiom_total") is not None else "",
        "axiom_margen_local_puro": sombra.get("axiom_margen_local") if sombra.get("axiom_margen_local") is not None else "",
        "pinnacle_linea_total": sombra.get("pinnacle_linea_total") if sombra.get("pinnacle_linea_total") is not None else "",
        "pinnacle_cuota_over": sombra.get("pinnacle_cuota_over") if sombra.get("pinnacle_cuota_over") is not None else "",
        "pinnacle_cuota_under": sombra.get("pinnacle_cuota_under") if sombra.get("pinnacle_cuota_under") is not None else "",
        "prob_sin_vig_over": sombra.get("prob_sin_vig_over") if sombra.get("prob_sin_vig_over") is not None else "",
        "prob_sin_vig_under": sombra.get("prob_sin_vig_under") if sombra.get("prob_sin_vig_under") is not None else "",
        "vig_total": sombra.get("vig_total") if sombra.get("vig_total") is not None else "",
        "mercado_media_total_estimada": sombra.get("mercado_media_total_estimada") if sombra.get("mercado_media_total_estimada") is not None else "",
        "delta_total": sombra.get("delta_total") if sombra.get("delta_total") is not None else "",
        "estado_total": sombra.get("estado_total") or "",
        "w_total_aplicado": sombra.get("w_total_aplicado") if sombra.get("w_total_aplicado") is not None else "",
        "ajuste_total": sombra.get("ajuste_total") if sombra.get("ajuste_total") is not None else "",
        "equilibrada_total_sombra": sombra.get("equilibrada_total") if sombra.get("equilibrada_total") is not None else "",
        "pinnacle_linea_home": sombra.get("pinnacle_linea_home") if sombra.get("pinnacle_linea_home") is not None else "",
        "pinnacle_cuota_home_ah": sombra.get("pinnacle_cuota_home_ah") if sombra.get("pinnacle_cuota_home_ah") is not None else "",
        "pinnacle_cuota_away_ah": sombra.get("pinnacle_cuota_away_ah") if sombra.get("pinnacle_cuota_away_ah") is not None else "",
        "prob_sin_vig_home_ah": sombra.get("prob_sin_vig_home_ah") if sombra.get("prob_sin_vig_home_ah") is not None else "",
        "prob_sin_vig_away_ah": sombra.get("prob_sin_vig_away_ah") if sombra.get("prob_sin_vig_away_ah") is not None else "",
        "vig_handicap": sombra.get("vig_handicap") if sombra.get("vig_handicap") is not None else "",
        "pinnacle_linea_margen_local": sombra.get("pinnacle_linea_margen_local") if sombra.get("pinnacle_linea_margen_local") is not None else "",
        "mercado_media_margen_estimada": sombra.get("mercado_media_margen_estimada") if sombra.get("mercado_media_margen_estimada") is not None else "",
        "delta_margen": sombra.get("delta_margen") if sombra.get("delta_margen") is not None else "",
        "estado_margen": sombra.get("estado_margen") or "",
        "w_margen_aplicado": sombra.get("w_margen_aplicado") if sombra.get("w_margen_aplicado") is not None else "",
        "ajuste_margen": sombra.get("ajuste_margen") if sombra.get("ajuste_margen") is not None else "",
        "equilibrada_margen_local_sombra": sombra.get("equilibrada_margen_local") if sombra.get("equilibrada_margen_local") is not None else "",
        "equilibrada_local_sombra": sombra.get("equilibrada_local") if sombra.get("equilibrada_local") is not None else "",
        "equilibrada_visita_sombra": sombra.get("equilibrada_visita") if sombra.get("equilibrada_visita") is not None else "",
        "sigma_total": sombra.get("sigma_total") if sombra.get("sigma_total") is not None else "",
        "sigma_margen": sombra.get("sigma_margen") if sombra.get("sigma_margen") is not None else "",
        "alerta_auditoria": bool(sombra.get("alerta_auditoria", False)),
        "motivo_sin_consenso": motivo_sc,
        "dictamen_final": dictamen_final,
        "total_real": "",
        "margen_local_real": "",
        "pinnacle_linea_cierre_total": "",
        "pinnacle_linea_cierre_home": "",
    }

    with ARCHIVO_BITACORA_SOMBRA.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNAS_BITACORA_SOMBRA, delimiter=";")
        if not archivo_existe:
            writer.writeheader()
        writer.writerow(fila)

    return True, "Registrado en bitacora_sombra_pinnacle.csv"


def _render_bloque_sombra_pinnacle(
    competicion: str,
    eq_loc: str,
    eq_vis: str,
    fecha_str: str,
    meta: dict,
    clave_parte_fecha: str,
    forzar_recalculo: bool = False,
) -> None:
    """Muestra la referencia de Pinnacle (v2.5 modo sombra) sin alterar los filtros de v2.4."""
    if not _es_nba(competicion):
        return

    sombra_map = st.session_state.setdefault("sombra_pinnacle_map", {})
    sombra = sombra_map.get(clave_parte_fecha)

    if forzar_recalculo or sombra is None or not sombra.get("ok"):
        sombra = _calcular_sombra_desde_meta(competicion, eq_loc, eq_vis, fecha_str, meta)
        if sombra is None:
            return
        sombra_map[clave_parte_fecha] = sombra

    with st.expander("👁️ Referencia de Mercado Pinnacle (v2.5 Modo Sombra — No altera filtros v2.4)", expanded=True):
        if not sombra.get("ok"):
            st.caption("Sin consenso de mercado disponible para este partido (AXIOM v2.4 opera al 100%).")
            return

        fuente_txt = sombra.get("fuente") or "Mercado"
        if sombra.get("es_fallback_bet365"):
            fuente_txt += " (fallback)"

        c_s1, c_s2, c_s3, c_s4 = st.columns(4)
        c_s1.metric("AXIOM pura (Total)", f"{sombra['axiom_total']:.1f} pts")
        med_t = sombra.get("mercado_media_total_estimada")
        lin_t = sombra.get("pinnacle_linea_total")
        c_s2.metric(
            f"{fuente_txt} (Media sin vig)",
            f"{med_t:.1f} pts" if med_t is not None else "N/D",
            delta=f"Línea: {lin_t}" if lin_t is not None else None,
            delta_color="off",
        )
        c_s3.metric(
            "Equilibrada (Sombra)",
            f"{sombra['equilibrada_total']:.1f} pts",
            delta=f"{sombra['ajuste_total']:+.1f} pts ({sombra['estado_total']})",
        )
        eq_m = sombra.get("equilibrada_margen_local")
        med_m = sombra.get("mercado_media_margen_estimada")
        c_s4.metric(
            "Margen Local (Sombra)",
            f"{eq_m:+.1f}" if eq_m is not None else "N/D",
            delta=f"{fuente_txt}: {med_m:+.1f} ({sombra['estado_margen']})" if med_m is not None else sombra["estado_margen"],
            delta_color="off",
        )

        if sombra.get("alerta_auditoria"):
            st.warning(
                f"⚠️ **ALERTA DE DIVERGENCIA EXTREMA ({fuente_txt}):** No se promedió la línea. "
                f"Δ Total: {sombra.get('delta_total')} | Δ Margen: {sombra.get('delta_margen')}. "
                "Auditar posible baja no modelada o error de ingesta."
            )

        eq_loc_txt = f"{sombra['equilibrada_local']:.1f}" if sombra.get("equilibrada_local") is not None else "N/D"
        eq_vis_txt = f"{sombra['equilibrada_visita']:.1f}" if sombra.get("equilibrada_visita") is not None else "N/D"
        st.caption(
            f"Reconstrucción coherente (sombra): **{eq_loc} {eq_loc_txt}** vs "
            f"**{eq_vis} {eq_vis_txt}** | "
            f"Captura UTC: `{sombra.get('timestamp_captura') or 'N/D'}` | "
            f"game_id API-Sports: `{sombra.get('game_id_apisports') or 'N/D'}`"
        )


def _es_nba(competicion: str) -> bool:
    comp_low = str(competicion or "").lower()
    return any(k in comp_low for k in ("nba", "baloncesto", "basket", "euroliga", "euroleague", "eurocup", "fiba", "acb"))


def _es_mercado_over(mercado: str) -> bool:
    m = str(mercado or "").lower().replace("á", "a")
    return any(k in m for k in ("mas de", "over"))


def _clasificar_etiqueta_modo(modo_perfil: str) -> str:
    m = str(modo_perfil or "").strip().lower()
    if "backtest" in m:
        return "AXIOM Backtest"
    if any(k in m for k in ("axiom_quant", "bet2invest", "quant")):
        return "AXIOM Quant"
    return "Bitácora (BetPlay)"


def _redondear_stake_cop(monto: float, paso: int = 500, minimo: int = 1000) -> int:
    """Redondea el stake a múltiplos cerrados (ej. $500 COP) para evitar montos atípicos en BetPlay."""
    monto_num = _a_float_seguro(monto, 0.0)
    if monto_num <= 0:
        return 0
    redondeado = int(round(monto_num / paso) * paso)
    return max(minimo, redondeado)


def _es_mercado_prohibido_nba(mercado: str) -> bool:
    m_low = str(mercado or "").strip().lower()
    return bool(re.search(r"\b(empate|1x|x2|12)\b|\(x\)", m_low))


def _familia_mercado_independiente(mercado: str) -> str:
    m = str(mercado or "").strip().lower()
    m_norm = (
        m.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace(",", ".")
    )
    if re.search(r"\b(total|over|under|mas\s+de|menos\s+de|pts|goles|ambos|btts)\b", m_norm):
        return "GOLES"
    if (
        re.search(r"\b(handicap|spread|doble\s+oportunidad|1x|x2|12|sin\s+empate|dnb|draw\s+no\s+bet|ganador|moneyline|1x2|ml)\b", m_norm)
        or any(k in m_norm for k in ("local (1)", "visita (2)", "empate (x)"))
    ):
        return "RESULTADO"
    return re.sub(r"\s+", " ", re.sub(r"[+-]?\d+(?:\.\d+)?", "#", m_norm)).strip().upper()


def _prioridad_estabilidad_mercado(mercado: str) -> int:
    m = str(mercado or "").strip().lower()
    m_norm = (
        m.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
    )
    if re.search(r"\b(handicap|spread|doble\s+oportunidad|1x|x2|12|sin\s+empate|dnb)\b", m_norm):
        return 4
    if re.search(r"\b(ganador|moneyline|ml|local\s*\(1\)|visita\s*\(2\))\b", m_norm):
        return 3
    if re.search(r"\b(total\s+de\s+(?:puntos|goles)\s+de|local\s+over|visita\s+over|ambos|btts)\b", m_norm):
        return 1
    if re.search(r"\b(total|over|under|mas\s+de|menos\s+de)\b", m_norm):
        return 2
    return 0


def _extraer_bajas_nuevas_aleia(texto_parte: str, intel: dict | None) -> list[str]:
    """Extrae líneas de bajas de Aleia y deduplica contra las bajas ya simuladas en intel."""
    if not texto_parte:
        return []

    tokens_simulados: list[frozenset[str]] = []
    if isinstance(intel, dict):
        for lado in ("local", "visita"):
            for baja in (intel.get(lado) or {}).get("bajas") or []:
                toks = extraer_tokens_nombre_baja(baja)
                if toks:
                    tokens_simulados.append(toks)

    pendientes: list[str] = []
    for linea_raw in str(texto_parte).splitlines():
        limpia = linea_raw.strip().lstrip("-*•").strip()
        if not _RE_LINEA_BAJA_ALEIA.match(limpia):
            continue
        toks_linea = extraer_tokens_nombre_baja(limpia)
        if toks_linea and any(
            (toks_linea == t_sim) or (len(toks_linea & t_sim) >= 2) or (len(toks_linea) == 1 and toks_linea.issubset(t_sim))
            for t_sim in tokens_simulados
        ):
            continue
        pendientes.append(limpia)
    return pendientes


def sincronizar_estado_aleia_partido(clave_parte_fecha: str, bajas_aleia_actuales: list[str]) -> None:
    """Sincroniza bajas nuevas de Aleia para el partido activo sin duplicar simulaciones."""
    pendientes_map = st.session_state.setdefault("aleia_bajas_pendientes_map", {})
    incorporadas_map = st.session_state.setdefault("aleia_bajas_incorporadas_map", {})

    previas = pendientes_map.get(clave_parte_fecha, [])
    if bajas_aleia_actuales != previas:
        pendientes_map[clave_parte_fecha] = list(bajas_aleia_actuales)
        incorporadas_map[clave_parte_fecha] = len(bajas_aleia_actuales) == 0


def marcar_bajas_aleia_simuladas(clave_parte_fecha: str) -> None:
    """Marca las bajas pendientes de Aleia como ya incorporadas tras re-simular."""
    incorporadas_map = st.session_state.setdefault("aleia_bajas_incorporadas_map", {})
    incorporadas_map[clave_parte_fecha] = True


def _render_bloque_auditoria(auditoria_txt: str, resultado_candado: dict | None) -> None:
    """Renderiza el recuadro azul intacto y, solo si aplica, el bloque post-auditoría."""
    st.info(auditoria_txt)
    if not resultado_candado or not resultado_candado.get("aplico_evaluacion"):
        return
    if resultado_candado.get("veto_activo"):
        st.warning(f"[POST-AUDITORÍA PYTHON] {resultado_candado['motivo']}")
    else:
        st.caption(f"[POST-AUDITORÍA PYTHON] {resultado_candado['motivo']}")


def _obtener_webhook_sheets() -> str:
    url = (os.getenv("GOOGLE_SHEETS_WEBHOOK_URL") or "").strip()
    if not url:
        try:
            url = str(st.secrets.get("GOOGLE_SHEETS_WEBHOOK_URL", "")).strip()
        except Exception:
            url = ""
    return url.strip('"').strip("'").strip()


def _enviar_fila_apps_script(webhook_url: str, fila_gs: list) -> tuple[bool, str]:
    try:
        resp = requests.post(
            webhook_url,
            data=json.dumps({"row": fila_gs}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "text/plain;charset=utf-8"},
            allow_redirects=True,
            timeout=15,
        )
        if resp.status_code == 200:
            try:
                data_resp = resp.json()
                if data_resp.get("ok"):
                    return True, f"POST OK (fila {data_resp.get('total_rows', '')})"
            except Exception:
                pass

        resp_get = requests.get(
            webhook_url,
            params={"row": json.dumps(fila_gs, ensure_ascii=False)},
            allow_redirects=True,
            timeout=15,
        )
        if resp_get.status_code == 200:
            try:
                data_get = resp_get.json()
                if data_get.get("ok"):
                    return True, f"GET_APPEND OK (fila {data_get.get('total_rows', '')})"
                return False, f"Apps Script error: {data_get.get('error', 'sin detalle')}"
            except Exception:
                return False, "Respuesta no JSON desde Apps Script"
        return False, f"HTTP {resp_get.status_code}"
    except Exception as exc:
        return False, str(exc)


def _sincronizar_picks_google_sheets(
    competicion: str,
    equipo_local: str,
    equipo_visita: str,
    tabla_final: list[dict],
    dictamen: str = "",
    confianza: str = "",
    modo_perfil: str = "Bitácora (BetPlay)",
) -> tuple[int, str]:
    webhook_url = "".join(_obtener_webhook_sheets().split())
    if not webhook_url:
        return 0, "Falta GOOGLE_SHEETS_WEBHOOK_URL en Secrets/.env"

    dict_up = (dictamen or "").upper()
    if "BLOQUEA" in dict_up or "RECHAZA" in dict_up or "DESACUERDO" in dict_up or "NO OPERAR" in dict_up:
        return 0, "NO OPERAR / BLOQUEADO (bitácora limpia, sin registro)"

    filas_aprobadas = [f for f in tabla_final if (_a_float_seguro(f.get("Stake_%"), 0.0)) > 0]
    if not filas_aprobadas:
        return 0, "NO OPERAR (0 picks aprobados; bitácora limpia)"

    origen_puerta = "WEB" if os.path.exists("/mount/src") else "LOCAL"
    etiqueta_modo = _clasificar_etiqueta_modo(modo_perfil)
    origen_etiquetado = f"{origen_puerta} | {etiqueta_modo}"

    ahora = datetime.now(ZONA_CO)
    fecha_txt = ahora.strftime("%d/%m/%Y")
    hora_txt = ahora.strftime("%H:%M")
    partido_txt = f"{equipo_local} vs {equipo_visita}"
    enviados = 0
    ultimo_estado = ""

    stake_label = "Bajo / Minimo" if ("RIESGO" in dict_up or confianza.lower() == "baja") else "Estandar"
    enviados_sesion = st.session_state.setdefault("picks_enviados_gs", set())

    for fila in filas_aprobadas:
        llave_pick = f"{fecha_txt}|{partido_txt}|{fila.get('Mercado', '')}|{etiqueta_modo}"
        if llave_pick in enviados_sesion:
            ultimo_estado = f"Ya registrado en esta sesión ({etiqueta_modo}, omitido)"
            continue

        fila_gs = [
            fecha_txt,
            hora_txt,
            competicion,
            partido_txt,
            fila.get("Mercado", ""),
            str(fila.get("Prob_Modelo_%", "")).replace(".", ","),
            str(fila.get("Cuota_Justa", "")).replace(".", ","),
            str(fila.get("Cuota_BetPlay", "")).replace(".", ","),
            str(fila.get("EV_%", "")).replace(".", ","),
            f"{dictamen} [{etiqueta_modo}]",
            f"{stake_label} ({fila.get('Unidades', 0)}u / {fila.get('Stake_COP', '$0')})",
            "",
            "",
            "",
            origen_etiquetado,
            str(fila.get("Prob_Cruda_%", "")).replace(".", ","),
        ]
        ok_envio, estado = _enviar_fila_apps_script(webhook_url, fila_gs)
        if ok_envio:
            enviados += 1
            enviados_sesion.add(llave_pick)
        ultimo_estado = estado

    return enviados, ultimo_estado


def _leer_bitacora_google_sheets() -> tuple[pd.DataFrame | None, str]:
    webhook_url = "".join(_obtener_webhook_sheets().split())
    if not webhook_url:
        return None, "Falta GOOGLE_SHEETS_WEBHOOK_URL en Secrets/.env"
    try:
        resp = requests.get(webhook_url, allow_redirects=True, timeout=15)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        data = resp.json()
        if not data.get("ok"):
            return None, str(data.get("error", "Respuesta sin ok=true"))
        rows = data.get("rows", [])
        if len(rows) < 2:
            return pd.DataFrame(), "Hoja sin registros aún."
        df_gs = pd.DataFrame(rows[1:], columns=rows[0])
        return df_gs, "OK"
    except Exception as exc:
        return None, str(exc)


def _actualizar_resultado_google_sheets(
    fecha: str, hora: str, partido: str, pick: str, resultado: str
) -> tuple[bool, str]:
    """Envía el cambio de la celda Resultado (GANADO / PERDIDO / NULO) a Bitacora_AXIOM."""
    webhook_url = "".join(_obtener_webhook_sheets().split())
    if not webhook_url:
        return False, "Falta GOOGLE_SHEETS_WEBHOOK_URL"
    try:
        payload = {
            "Fecha": str(fecha).strip(),
            "Hora": str(hora).strip(),
            "Partido": str(partido).strip(),
            "Pick": str(pick).strip(),
            "Resultado": str(resultado).strip(),
        }
        resp = requests.get(
            webhook_url,
            params={"update_resultado": json.dumps(payload, ensure_ascii=False)},
            allow_redirects=True,
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("ok") and int(data.get("actualizados", 0)) > 0:
                return True, "Actualizado"
            return False, f"Fila no encontrada o Apps Script sin actualizar ({data})"
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def _parsear_cuotas_texto(texto_raw: str) -> dict:
    if not isinstance(texto_raw, str) or not texto_raw.strip():
        return {}
    s = texto_raw.strip()

    m_json = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m_json:
        try:
            data = json.loads(m_json.group(0))
            if isinstance(data, dict) and "cuotas" in data and isinstance(data["cuotas"], dict):
                data = data["cuotas"]
            out_j = {}
            for k, v in data.items():
                val = _a_float_seguro(v)
                if val is not None and 1.01 < val <= 35.0:
                    out_j[str(k).strip()] = val
            if out_j:
                return out_j
        except Exception:
            pass

    out = {}
    for linea in s.splitlines():
        l = linea.strip().lstrip("-*•").strip()
        if not l or re.match(r"^\d{1,2}:\d{2}$", l):
            continue
        m = re.match(r"^(.+?)\s*(?:[:=|@]|->|\t)\s*(\d+[.,]\d+)\s*$", l)
        if m:
            clave = m.group(1).strip()
            if clave.isdigit():
                continue
            cuota = _a_float_seguro(m.group(2))
            if cuota is not None and 1.01 < cuota <= 35.0 and clave:
                out[clave] = cuota

    if out:
        return out

    lineas_limpias = [ln.strip() for ln in s.splitlines() if ln.strip()]
    etiqueta_pendiente = None
    titulos_ignorar = {
        "resultado final",
        "doble oportunidad",
        "total de goles",
        "ambos equipos marcarán",
        "ambos equipos marcan",
        "1x2",
        "tiempo reglamentario",
        "ganador del partido",
    }
    for ln in lineas_limpias:
        if re.match(r"^\d{1,2}:\d{2}$", ln) or re.match(r"^[+-]?\d+$", ln):
            continue
        if re.match(r"^\d+[.,]\d{1,3}$", ln):
            if etiqueta_pendiente:
                cuota = _a_float_seguro(ln)
                if cuota is not None and 1.01 < cuota <= 35.0:
                    out[etiqueta_pendiente] = cuota
                etiqueta_pendiente = None
        else:
            if ln.lower() not in titulos_ignorar:
                etiqueta_pendiente = ln

    return out


def _normalizar_nombres_cuotas(cuotas: dict, eq_loc: str, eq_vis: str, es_nba: bool = False) -> dict:
    alias_nba = {
        "Los Angeles Lakers": "LA Lakers",
        "Los Angeles Clippers": "LA Clippers",
        "New York Knicks": "NY Knicks",
        "New Orleans Pelicans": "NO Pelicans",
        "San Antonio Spurs": "SA Spurs",
        "Golden State Warriors": "GS Warriors",
        "Oklahoma City Thunder": "OKC Thunder",
    }
    loc_low = eq_loc.strip().lower()
    vis_low = eq_vis.strip().lower()
    ap_loc = loc_low.split()[-1] if loc_low else ""
    ap_vis = vis_low.split()[-1] if vis_low else ""

    cuotas_norm = {}
    for k, v in cuotas.items():
        k_clean = str(k).strip()
        k_low = k_clean.lower()

        for largo, corto in alias_nba.items():
            if largo.lower() in k_low:
                k_clean = re.sub(re.escape(largo), corto, k_clean, flags=re.IGNORECASE)
        for eq_panel in (eq_loc, eq_vis):
            apellido = eq_panel.split()[-1]
            if apellido.lower() in k_clean.lower() and eq_panel not in k_clean:
                for largo in alias_nba:
                    if apellido.lower() in largo.lower():
                        k_clean = re.sub(re.escape(largo), eq_panel, k_clean, flags=re.IGNORECASE)

        k_low = k_clean.lower()

        es_mercado_compuesto = any(
            w in k_low
            for w in (
                "primera parte", "1ra parte", "2da parte", "segunda parte",
                "descanso", "mitad", "ambas mitades", "tiempo reglamentario/",
                "/", "handicap", "hándicap", "spread", "total", "over", "under",
                "mas de", "más de", "menos de", "puntos", "pts", "goles",
                "cuarto", "margen", "doble", "1x", "x2", "12",
                "ambos", "btts", "sin empate", "dnb", "victoria de", "gol en",
                "+", "-0.", "-1", "-2", "-3", "-4", "-5", "-6", "-7", "-8", "-9",
            )
        )

        k_sin_prefijo = re.sub(
            r"^(?:resultado\s+final|1x2|ganador(?:\s+del\s+partido)?)\s*[-:|]\s*",
            "",
            k_low,
        ).strip()

        es_ml_local = (not es_mercado_compuesto) and (
            k_low.startswith("local (1)")
            or k_sin_prefijo in ("1", "local", f"gana {loc_low}", loc_low, f"{loc_low} (1)", ap_loc, f"gana {ap_loc}")
            or (
                es_nba
                and any(w in k_low for w in ("ganador", "moneyline", "ml", "prorroga", "prórroga", "incl."))
                and (loc_low in k_low or (ap_loc and ap_loc in k_low) or "local" in k_low)
            )
        )
        es_ml_visita = (not es_mercado_compuesto) and (
            k_low.startswith("visita (2)")
            or k_sin_prefijo in ("2", "visita", "visitante", f"gana {vis_low}", vis_low, f"{vis_low} (2)", ap_vis, f"gana {ap_vis}")
            or (
                es_nba
                and any(w in k_low for w in ("ganador", "moneyline", "ml", "prorroga", "prórroga", "incl."))
                and (vis_low in k_low or (ap_vis and ap_vis in k_low) or "visita" in k_low)
            )
        )
        es_ml_empate = (not es_mercado_compuesto) and (
            k_low.startswith("empate (x)") or k_sin_prefijo in ("x", "empate", "draw")
        )

        if loc_low and vis_low and loc_low in k_low and vis_low in k_low:
            continue

        if es_ml_local:
            clave_dest = "Ganador Local (Incl. Prórroga)" if es_nba else "Local (1)"
            cuotas_norm.setdefault(clave_dest, v)
            continue
        elif es_ml_empate:
            cuotas_norm.setdefault("Empate (X)", v)
            continue
        elif es_ml_visita:
            clave_dest = "Ganador Visita (Incl. Prórroga)" if es_nba else "Visita (2)"
            cuotas_norm.setdefault(clave_dest, v)
            continue
        elif (
            k_low in ("1x", "local o empate", "1x (local o empate)", f"{loc_low} o empate", "doble oportunidad - 1x", "doble oportunidad 1x")
            or re.search(r"\bdoble\s+oportunidad\b.*\b1x\b", k_low)
        ):
            k_clean = "1X (Local o Empate)"
        elif (
            k_low in ("x2", "visita o empate", "visitante o empate", "x2 (visita o empate)", f"{vis_low} o empate", "doble oportunidad - x2", "doble oportunidad x2")
            or re.search(r"\bdoble\s+oportunidad\b.*\bx2\b", k_low)
        ):
            k_clean = "X2 (Visita o Empate)"
        elif (
            k_low in ("12", "cualquiera gana", "12 (cualquiera gana)", "local o visita", "doble oportunidad - 12", "doble oportunidad 12")
            or re.search(r"\bdoble\s+oportunidad\b.*\b12\b", k_low)
        ):
            k_clean = "12 (Cualquiera Gana)"
        elif (
            ("ambos" in k_low and ("marcar" in k_low or "anot" in k_low) and ("si" in k_low or "sí" in k_low))
            or k_low in ("btts si", "btts sí", "ambos marcan (si)", "ambos marcan (sí)")
        ) and "victoria" not in k_low:
            k_clean = "Ambos Marcan (SI)"
        elif (
            ("ambos" in k_low and ("marcar" in k_low or "anot" in k_low) and "no" in k_low)
            or k_low in ("btts no", "ambos marcan (no)")
        ) and "victoria" not in k_low:
            k_clean = "Ambos Marcan (NO)"
        else:
            m_eq_ov = re.match(r"^total\s+de\s+goles\s+de\s+(.+?)\s*-\s*(?:más|mas|over)\s+de\s+(\d+(?:[.,]\d+)?)$", k_low)
            m_eq_un = re.match(r"^total\s+de\s+goles\s+de\s+(.+?)\s*-\s*(?:menos|under)\s+de\s+(\d+(?:[.,]\d+)?)$", k_low)
            m_ov = re.match(r"^(?:total\s+de\s+goles\s*-\s*)?(?:más|mas|over)\s+(?:de\s+)?(\d+(?:[.,]\d+)?)\s*(?:goles)?$", k_low)
            m_un = re.match(r"^(?:total\s+de\s+goles\s*-\s*)?(?:menos|under)\s+(?:de\s+)?(\d+(?:[.,]\d+)?)\s*(?:goles)?$", k_low)
            if m_eq_ov:
                eq_txt = m_eq_ov.group(1).strip()
                ln_txt = m_eq_ov.group(2).replace(",", ".")
                if loc_low in eq_txt or eq_txt in loc_low:
                    k_clean = f"Local Over {ln_txt} Goles"
                elif vis_low in eq_txt or eq_txt in vis_low:
                    k_clean = f"Visita Over {ln_txt} Goles"
            elif m_eq_un:
                eq_txt = m_eq_un.group(1).strip()
                ln_txt = m_eq_un.group(2).replace(",", ".")
                if loc_low in eq_txt or eq_txt in loc_low:
                    k_clean = f"Local Under {ln_txt} Goles"
                elif vis_low in eq_txt or eq_txt in vis_low:
                    k_clean = f"Visita Under {ln_txt} Goles"
            elif m_ov:
                k_clean = f"Over {m_ov.group(1).replace(',', '.')} Goles"
            elif m_un:
                k_clean = f"Under {m_un.group(1).replace(',', '.')} Goles"

        cuotas_norm[k_clean] = v
    return cuotas_norm


def _extraer_linea_limpia(mercado: str) -> float:
    m = str(mercado or "").lower()
    tiene_linea = any(k in m for k in ("over", "under", "más", "mas", "menos", "handicap", "hándicap", "margen"))
    if not tiene_linea:
        return 0.0
    match = re.search(r"[-+]?\d*\.?\d+", m)
    return _a_float_seguro(match.group(), 0.0) if match else 0.0


def _buscar_cuota_mercado_flexible(mercado: str, cuotas_leidas: dict, equipo_local: str, equipo_visita: str) -> float | None:
    if not cuotas_leidas:
        return None
    if mercado in cuotas_leidas:
        return _a_float_seguro(cuotas_leidas[mercado])

    m_low = str(mercado).strip().lower()
    for k, v in cuotas_leidas.items():
        if str(k).strip().lower() == m_low:
            return _a_float_seguro(v)

    loc_low = equipo_local.strip().lower()
    vis_low = equipo_visita.strip().lower()
    ap_loc = loc_low.split()[-1] if loc_low else ""
    ap_vis = vis_low.split()[-1] if vis_low else ""

    if "ganador local" in m_low:
        for k, v in cuotas_leidas.items():
            kl = str(k).strip().lower()
            if kl in ("ganador local (incl. prórroga)", "ganador local (incl. prorroga)", "ganador local", "local (1)", "1", loc_low, ap_loc):
                return _a_float_seguro(v)
            if any(w in kl for w in ("ganador", "moneyline", "ml", "prorroga", "prórroga")) and not any(
                b in kl for b in ("handicap", "hándicap", "spread", "total", "over", "under", "pts", "puntos")
            ) and ("local" in kl or loc_low in kl or (ap_loc and ap_loc in kl)):
                return _a_float_seguro(v)

    if "ganador visita" in m_low:
        for k, v in cuotas_leidas.items():
            kl = str(k).strip().lower()
            if kl in ("ganador visita (incl. prórroga)", "ganador visita (incl. prorroga)", "ganador visita", "visita (2)", "2", vis_low, ap_vis):
                return _a_float_seguro(v)
            if any(w in kl for w in ("ganador", "moneyline", "ml", "prorroga", "prórroga")) and not any(
                b in kl for b in ("handicap", "hándicap", "spread", "total", "over", "under", "pts", "puntos")
            ) and ("visita" in kl or vis_low in kl or (ap_vis and ap_vis in kl)):
                return _a_float_seguro(v)

    return None


def _buscar_cuota_opuesta(mercado: str, cuotas_leidas: dict, equipo_local: str, equipo_visita: str) -> float | None:
    if not cuotas_leidas:
        return None
    m = str(mercado or "").strip()
    m_low = m.lower()
    clave_op = None

    if "ganador local" in m_low:
        clave_op = "Ganador Visita (Incl. Prórroga)"
    elif "ganador visita" in m_low:
        clave_op = "Ganador Local (Incl. Prórroga)"
    elif m_low == "ambos marcan (si)":
        clave_op = "Ambos Marcan (NO)"
    elif m_low == "ambos marcan (no)":
        clave_op = "Ambos Marcan (SI)"
    elif "over" in m_low:
        clave_op = re.sub(r"\bover\b", "Under", m, flags=re.IGNORECASE)
    elif "under" in m_low:
        clave_op = re.sub(r"\bunder\b", "Over", m, flags=re.IGNORECASE)
    elif "más de" in m_low or "mas de" in m_low:
        clave_op = re.sub(r"\bm[aá]s de\b", "Menos de", m, flags=re.IGNORECASE)
    elif "menos de" in m_low:
        clave_op = re.sub(r"\bmenos de\b", "Más de", m, flags=re.IGNORECASE)
    else:
        m_sp = re.match(r"^(.+?)\s+([+-])(\d+(?:\.\d+)?)$", m)
        if m_sp:
            eq_txt, signo, linea_txt = m_sp.group(1).strip(), m_sp.group(2), m_sp.group(3)
            signo_op = "+" if signo == "-" else "-"
            eq_low = eq_txt.lower()
            loc_low = equipo_local.strip().lower()
            vis_low = equipo_visita.strip().lower()
            if loc_low in eq_low or eq_low in loc_low:
                clave_op = f"{equipo_visita} {signo_op}{linea_txt}"
            elif vis_low in eq_low or eq_low in vis_low:
                clave_op = f"{equipo_local} {signo_op}{linea_txt}"

    if clave_op:
        val = _a_float_seguro(
            _buscar_cuota_mercado_flexible(clave_op, cuotas_leidas, equipo_local, equipo_visita)
        )
        if val is not None and val > 1.0:
            return val
    return None


def _aplicar_calibracion_segura(
    fila_norm: dict,
    cuota_f: float,
    cuota_op: float | None,
    prob_base: float,
    deporte_norm: str,
) -> None:
    fila_norm.setdefault("Prob_Cruda_%", prob_base)
    res_cal = calibrar_probabilidad(
        prob_modelo_cruda=prob_base,
        cuota_betplay=cuota_f,
        deporte=deporte_norm,
        cuota_opuesta=cuota_op,
    )
    if isinstance(res_cal, (tuple, list)) and len(res_cal) == 4:
        p_cal, p_imp, c_justa, ev_d = res_cal
        fila_norm["Cuota_BetPlay"] = round(cuota_f, 2)
        if _a_float_seguro(c_justa) is not None:
            fila_norm["Cuota_Justa"] = c_justa
        if _a_float_seguro(p_cal) is not None:
            fila_norm["Prob_Modelo_%"] = p_cal
        if _a_float_seguro(p_imp) is not None:
            fila_norm["Prob_Implicita_%"] = p_imp
        if _a_float_seguro(ev_d) is not None:
            fila_norm["EV_%"] = ev_d


def _completar_cuotas_faltantes_en_tabla(
    tabla: list[dict],
    cuotas_leidas: dict,
    deporte_norm: str,
    equipo_local: str,
    equipo_visita: str,
) -> list[dict]:
    tabla_out = []
    for fila in tabla:
        fila_norm = dict(fila)
        mercado = str(fila_norm.get("Mercado", ""))
        if deporte_norm == "nba" and _es_mercado_prohibido_nba(mercado):
            continue

        cuota_actual = _a_float_seguro(fila_norm.get("Cuota_BetPlay"))
        sin_cuota = cuota_actual is None or cuota_actual <= 0.0

        prob_raw = fila_norm.get("Prob_Cruda_%", fila_norm.get("Prob_Modelo_%"))
        prob_base = _a_float_seguro(prob_raw)

        if sin_cuota and prob_base is not None:
            cuota_encontrada = _a_float_seguro(
                _buscar_cuota_mercado_flexible(mercado, cuotas_leidas, equipo_local, equipo_visita)
            )
            if cuota_encontrada is not None and cuota_encontrada > 1.0:
                cuota_op = _a_float_seguro(
                    _buscar_cuota_opuesta(mercado, cuotas_leidas, equipo_local, equipo_visita)
                )
                _aplicar_calibracion_segura(
                    fila_norm=fila_norm,
                    cuota_f=cuota_encontrada,
                    cuota_op=cuota_op,
                    prob_base=prob_base,
                    deporte_norm=deporte_norm,
                )

        cuota_val = _a_float_seguro(fila_norm.get("Cuota_BetPlay"))
        prob_imp_actual = _a_float_seguro(fila_norm.get("Prob_Implicita_%"))
        if prob_imp_actual is None or prob_imp_actual <= 0.0:
            fila_norm["Prob_Implicita_%"] = (
                round(100.0 / cuota_val, 2)
                if cuota_val is not None and cuota_val > 0.0
                else 0.0
            )
        equipo_ref = (
            equipo_local
            if equipo_local.lower() in mercado.lower() or "local" in mercado.lower()
            else (equipo_visita if equipo_visita.lower() in mercado.lower() or "visita" in mercado.lower() else "Partido")
        )
        fila_norm.setdefault("Equipo", equipo_ref)
        fila_norm.setdefault("Linea", _extraer_linea_limpia(mercado))
        tabla_out.append(fila_norm)

    tabla_out.sort(key=lambda x: _a_float_seguro(x.get("EV_%"), -999.0), reverse=True)
    return tabla_out


def _construir_tabla_calibrada(
    cuotas_leidas: dict,
    probs_base,
    meta: dict,
    movimientos: dict,
    equipo_local: str,
    equipo_visita: str,
    competicion: str,
) -> list[dict]:
    dep_meta = str(meta.get("deporte", meta.get("motor", competicion))).lower()
    deporte_norm = "nba" if any(k in dep_meta for k in ("nba", "baloncesto", "basket", "euroliga", "euroleague", "eurocup", "fiba", "acb")) else "futbol"

    if isinstance(probs_base, list):
        try:
            filas_sync = evaluar_todos_los_mercados(
                probs_base,
                cuotas_betplay=cuotas_leidas,
                movimientos=movimientos,
                deporte=deporte_norm,
                eq_local=equipo_local,
                eq_visita=equipo_visita,
            )
        except TypeError:
            filas_sync = evaluar_todos_los_mercados(
                probs_base,
                cuotas_betplay=cuotas_leidas,
                movimientos=movimientos,
            )

        tabla_lista = []
        for f in filas_sync:
            mercado = str(f.get("Mercado", ""))
            if deporte_norm == "nba" and _es_mercado_prohibido_nba(mercado):
                continue

            fila_norm = dict(f)
            cuota_f = _a_float_seguro(fila_norm.get("Cuota_BetPlay"))
            if cuota_f is None or cuota_f <= 0.0:
                cuota_f = _a_float_seguro(
                    _buscar_cuota_mercado_flexible(mercado, cuotas_leidas, equipo_local, equipo_visita)
                )

            if cuota_f is not None and cuota_f > 1.0:
                cuota_op = _a_float_seguro(
                    _buscar_cuota_opuesta(mercado, cuotas_leidas, equipo_local, equipo_visita)
                )
                prob_raw = fila_norm.get("Prob_Cruda_%", fila_norm.get("Prob_Modelo_%"))
                prob_base = _a_float_seguro(prob_raw)
                if prob_base is not None:
                    _aplicar_calibracion_segura(
                        fila_norm=fila_norm,
                        cuota_f=cuota_f,
                        cuota_op=cuota_op,
                        prob_base=prob_base,
                        deporte_norm=deporte_norm,
                    )

            tabla_lista.append(fila_norm)

        return _completar_cuotas_faltantes_en_tabla(
            tabla_lista, cuotas_leidas, deporte_norm, equipo_local, equipo_visita
        )

    tabla = []
    for mercado, cuota in cuotas_leidas.items():
        cuota_f = _a_float_seguro(cuota)
        if cuota_f is None or cuota_f <= 1.0:
            continue

        prob_cruda = probs_base.get(mercado)
        if prob_cruda is None:
            for k_p, v_p in probs_base.items():
                if k_p.strip().lower() == mercado.strip().lower():
                    prob_cruda = v_p
                    break

        prob_num = _a_float_seguro(prob_cruda)
        if prob_num is None:
            continue

        if deporte_norm == "nba" and _es_mercado_prohibido_nba(mercado):
            continue

        cuota_op = _a_float_seguro(
            _buscar_cuota_opuesta(mercado, cuotas_leidas, equipo_local, equipo_visita)
        )
        prob_cal_pct, prob_imp_pct, cuota_justa, ev_pct = calibrar_probabilidad(
            prob_modelo_cruda=prob_num,
            cuota_betplay=cuota_f,
            deporte=deporte_norm,
            cuota_opuesta=cuota_op,
        )

        equipo_ref = (
            equipo_local
            if equipo_local.lower() in mercado.lower() or "local" in mercado.lower()
            else (equipo_visita if equipo_visita.lower() in mercado.lower() or "visita" in mercado.lower() else "Partido")
        )

        tabla.append({
            "Equipo": equipo_ref,
            "Mercado": mercado,
            "Linea": _extraer_linea_limpia(mercado),
            "Cuota_BetPlay": round(cuota_f, 2),
            "Cuota_Justa": cuota_justa,
            "Prob_Cruda_%": round(prob_num * 100.0 if prob_num <= 1.0 else prob_num, 2),
            "Prob_Modelo_%": prob_cal_pct,
            "Prob_Implicita_%": prob_imp_pct,
            "EV_%": ev_pct,
        })

    tabla.sort(key=lambda x: _a_float_seguro(x.get("EV_%"), -999.0), reverse=True)
    return tabla


def _detectar_dictamen_y_confianza(texto_auditoria: str, texto_veredicto: str) -> tuple[str, str]:
    aud_up = (texto_auditoria or "").upper()
    ver_up = (texto_veredicto or "").upper()

    m_dict = re.search(
        r"\*{0,2}DICTAMEN_CONTEXTO\s*:\*{0,2}\s*\*{0,2}(DESACUERDO|BLOQUEA|RECHAZA|RESPALDA\s+CON\s+RIESGO|RESPALDA)\*{0,2}",
        aud_up,
    )
    if m_dict:
        valor_d = re.sub(r"\s+", " ", m_dict.group(1)).strip()
        if valor_d in ("DESACUERDO", "BLOQUEA", "RECHAZA"):
            dictamen = "BLOQUEA"
        elif valor_d == "RESPALDA CON RIESGO":
            dictamen = "RESPALDA CON RIESGO"
        else:
            dictamen = "RESPALDA"
    elif (
        re.search(r"^\s*\*{0,2}(?:DESACUERDO|BLOQUEA|RECHAZA)\*{0,2}\b", aud_up, flags=re.MULTILINE)
        or re.search(r"(?:DICTAMEN|VEREDICTO)\s*[:\-]\s*\*{0,2}(?:DESACUERDO|BLOQUEA|RECHAZA|NO\s+OPERAR)\*{0,2}", aud_up)
    ):
        dictamen = "BLOQUEA"
    elif re.search(r"\bRESPALDA\s+CON\s+RIESGO\b", aud_up):
        dictamen = "RESPALDA CON RIESGO"
    else:
        dictamen = "RESPALDA"

    if re.search(r"\bNO\s+OPERAR\b", ver_up):
        dictamen = "BLOQUEA"

    m_conf = re.search(
        r"\*{0,2}CONFIANZA\s*:\*{0,2}\s*\*{0,2}(MEDIA[-\s]ALTA|ALTA|MEDIA|BAJA)\*{0,2}",
        ver_up,
    )
    confianza = m_conf.group(1).lower().replace(" ", "-") if m_conf else "media"
    return dictamen, confianza


def _enriquecer_tabla_con_kelly(
    tabla_completa: list[dict],
    banca_cop: float,
    dictamen: str,
    confianza: str,
    competicion: str = "",
    modo_perfil: str = "Bitácora (BetPlay)",
) -> list[dict]:
    es_nba = _es_nba(competicion)
    es_b2i = "AXIOM_Quant" in str(modo_perfil)

    if es_b2i:
        cuota_minima = 1.65
        cuota_maxima = 999.0
        prob_minima = 62.5
        ev_minimo = 3.0
        ev_maximo = 16.0
        div_maxima = 20.0
    else:
        cuota_minima = 1.45 if es_nba else 1.50
        cuota_maxima = 1.64 if es_nba else 999.0
        prob_minima = 66.5 if es_nba else 65.0
        ev_minimo = 0.0
        ev_maximo = 18.0
        div_maxima = 25.0

    max_picks_partido = 2 if (es_b2i and es_nba) else 1
    permitir_misma_familia = False

    def _clave_orden_pick(i: int) -> tuple:
        fila = tabla_completa[i]
        prob = round(_a_float_seguro(fila.get("Prob_Modelo_%"), 0.0), 4)
        ev = round(_a_float_seguro(fila.get("EV_%"), -999.0), 4)
        estabilidad = _prioridad_estabilidad_mercado(fila.get("Mercado", ""))
        cuota_bp = _a_float_seguro(fila.get("Cuota_BetPlay"), 0.0)
        cuota_jt = _a_float_seguro(fila.get("Cuota_Justa"), cuota_bp)
        holgura_cuota = round(cuota_bp - cuota_jt, 4)
        return (prob, ev, estabilidad, holgura_cuota)

    indices_ordenados = sorted(
        range(len(tabla_completa)),
        key=_clave_orden_pick,
        reverse=True,
    )

    tabla_con_stake = [dict(f) for f in tabla_completa]
    picks_candidatos = []
    familias_aprobadas = set()

    for idx in indices_ordenados:
        fila_out = tabla_con_stake[idx]
        mercado_txt = str(fila_out.get("Mercado", ""))
        cuota_val = _a_float_seguro(fila_out.get("Cuota_BetPlay"), 0.0)
        ev_val = _a_float_seguro(fila_out.get("EV_%"), -1.0)
        prob_mod = _a_float_seguro(fila_out.get("Prob_Modelo_%"), 0.0)
        prob_imp_raw = _a_float_seguro(fila_out.get("Prob_Implicita_%"))
        prob_imp = prob_imp_raw if prob_imp_raw is not None else (round(100.0 / cuota_val, 2) if cuota_val > 0 else 0.0)
        familia_mkt = _familia_mercado_independiente(mercado_txt)

        div = abs(prob_mod - prob_imp)

        es_over_nba_bloqueado = (not es_b2i) and es_nba and _es_mercado_over(mercado_txt) and cuota_val >= 1.65
        cond_ev = (ev_minimo <= ev_val <= ev_maximo) if es_b2i else (0.0 < ev_val <= ev_maximo)

        apto_filtro = (
            cuota_minima <= cuota_val <= cuota_maxima
            and not es_over_nba_bloqueado
            and cond_ev
            and div <= div_maxima
            and prob_mod >= prob_minima
        )

        if (
            apto_filtro
            and len(picks_candidatos) < max_picks_partido
            and (permitir_misma_familia or familia_mkt not in familias_aprobadas)
        ):
            st_info = calcular_stake_kelly(
                prob_modelo_pct=prob_mod,
                cuota_betplay=cuota_val,
                banca_cop=banca_cop,
                confianza=confianza,
                dictamen_contexto=dictamen,
            )
            fila_out["stake"] = st_info
            picks_candidatos.append(fila_out)
            familias_aprobadas.add(familia_mkt)
        else:
            op_ev = ">=" if es_b2i else ">"
            if es_over_nba_bloqueado:
                motivo_rechazo = "Bloqueo Bitácora: Over/Más de en NBA con cuota >= 1.65"
            elif apto_filtro:
                motivo_rechazo = f"Superado por opción(es) principal(es) (máx {max_picks_partido} pick(s) en {modo_perfil})"
            else:
                rango_c = f"{cuota_minima:.2f}-{cuota_maxima:.2f}" if cuota_maxima < 999 else f">={cuota_minima:.2f}"
                motivo_rechazo = (
                    f"No cumple filtro {modo_perfil} (Prob>={prob_minima}%, Cuota {rango_c}, "
                    f"EV{op_ev}{ev_minimo}% y <={ev_maximo}%, Div<={div_maxima})"
                )
            fila_out["stake"] = {
                "ejecutable": False,
                "stake_pct": 0.0,
                "stake_cop": 0,
                "unidades": 0.0,
                "motivo": motivo_rechazo,
            }

    aplicar_control_exposicion_diaria(picks_candidatos, banca_cop)

    for fila_out in tabla_con_stake:
        st_info = fila_out.pop("stake")
        fila_out["Stake_%"] = st_info["stake_pct"]
        fila_out["Unidades"] = st_info["unidades"]
        if st_info["ejecutable"]:
            stake_redondeado = _redondear_stake_cop(st_info["stake_cop"], paso=500, minimo=1000)
            fila_out["Stake_COP"] = f"${stake_redondeado:,}".replace(",", ".")
        else:
            fila_out["Stake_COP"] = "$0"

    return tabla_con_stake


def _axiom_reset_partido(clave_partido_actual: str, clave_parte_fecha_actual: str) -> None:
    st.session_state.get("filtro_cuantitativo_map", {}).pop(clave_partido_actual, None)
    st.session_state.get("ultimo_resultado_sim", {}).pop(clave_partido_actual, None)
    st.session_state.get("parte_aleia_map", {}).pop(clave_parte_fecha_actual, None)
    st.session_state.get("aleia_bajas_pendientes_map", {}).pop(clave_parte_fecha_actual, None)
    st.session_state.get("aleia_bajas_incorporadas_map", {}).pop(clave_parte_fecha_actual, None)
    st.session_state.get("sombra_pinnacle_map", {}).pop(clave_parte_fecha_actual, None)


st.set_page_config(page_title="Auditor Deportivo Contextual", layout="wide")
st.title("Auditor Deportivo Cuantitativo & Contextual (AXIOM v2.4)")

with st.sidebar:
    st.header("Gestión de Banca (Kelly Blindado)")
    banca_cop = st.number_input(
        "Banca Base (COP)",
        min_value=50000,
        max_value=500000000,
        value=100000,
        step=10000,
    )
    st.caption("AXIOM v2.4 | Bitácora: máx 1 pick/partido (Fútbol >=65%, Cuota>=1.50 | NBA >=66.5%, Cuota 1.45-1.64 sin Over>=1.65).")

    st.divider()
    modo_perfil = st.radio(
        "Modo de Filtrado",
        ["Bitácora (BetPlay)", "AXIOM_Quant | Bet2Invest"],
        index=0,
        key="modo_perfil_axiom",
    )
    if "AXIOM_Quant" in modo_perfil:
        st.caption(
            "Pinnacle/Bet2Invest: Cuota>=1.65 | Prob>=62.5% | 3.0%<=EV<=16.0% | Div<=20 pts | "
            "Máx 2 picks indep. en NBA / 1 en Fútbol (Se registra en Google Sheets etiquetado como AXIOM Quant)."
        )
    else:
        st.caption("Bitácora BetPlay: Fútbol >=1.50 | NBA 1.45-1.64 (sin Over>=1.65) | Máx 1 pick/partido | Stake redondeado a $500.")

    st.divider()
    st.header("Base de Datos ESPN")
    if st.button("Sincronizar 14 Ligas (ESPN)", width="stretch"):
        with st.spinner("Descargando estadísticas oficiales..."):
            df_sync = sincronizar_todas_las_ligas()
            st.success(f"Sincronizados {len(df_sync)} equipos.")

try:
    df_matriz = cargar_matriz()
except FileNotFoundError:
    with st.spinner("Inicializando base de datos por primera vez..."):
        df_matriz = sincronizar_todas_las_ligas()

comp_sel = st.selectbox("Competición", list(LIGAS_SOPORTADAS.keys()))
df_comp = df_matriz[df_matriz["competicion"] == comp_sel]
equipos = sorted(df_comp["equipo"].unique().tolist())

c1, c2 = st.columns(2)
with c1:
    eq_loc = st.selectbox("Equipo Local", equipos, index=0)
with c2:
    eq_vis = st.selectbox("Equipo Visitante", equipos, index=min(1, len(equipos) - 1))

if "intel" not in st.session_state:
    st.session_state["intel"] = {}
if "parte_aleia_map" not in st.session_state:
    st.session_state["parte_aleia_map"] = {}
if "filtro_cuantitativo_map" not in st.session_state:
    st.session_state["filtro_cuantitativo_map"] = {}
if "ultimo_resultado_sim" not in st.session_state:
    st.session_state["ultimo_resultado_sim"] = {}
if "picks_enviados_gs" not in st.session_state:
    st.session_state["picks_enviados_gs"] = set()
if "aleia_bajas_pendientes_map" not in st.session_state:
    st.session_state["aleia_bajas_pendientes_map"] = {}
if "aleia_bajas_incorporadas_map" not in st.session_state:
    st.session_state["aleia_bajas_incorporadas_map"] = {}
if "sombra_pinnacle_map" not in st.session_state:
    st.session_state["sombra_pinnacle_map"] = {}

clave_partido = f"{comp_sel}|{eq_loc}|{eq_vis}"
fecha_partido_txt = st.date_input("Fecha del partido", value=datetime.now(ZONA_CO)).strftime("%Y-%m-%d")
clave_parte_fecha = f"{clave_partido}|{fecha_partido_txt}"

# ==============================================================================
# PASO 1: FILTRO CUANTITATIVO RÁPIDO (CUOTAS + MONTE CARLO)
# ==============================================================================
st.divider()
st.subheader("1️⃣ Filtro Cuantitativo Rápido (Cuotas BetPlay + Monte Carlo)")
st.caption("Primero filtramos los números. Si ningún mercado supera tus reglas, descartamos el partido sin perder tiempo buscando bajas en Aleia.")

texto_cuotas_pegadas = st.text_area(
        "Pega aquí las cuotas de BetPlay (una por línea: Mercado: Cuota, bloque copiado de BetPlay o JSON)",
        height=130,
        placeholder="",
    )
cuotas_manuales = _parsear_cuotas_texto(texto_cuotas_pegadas)

intel = st.session_state["intel"].get(clave_partido)
with st.expander("Ajustes Tácticos Opcionales (si deseas mover ataque/defensa antes de simular)", expanded=False):
    a1, a2, a3, a4 = st.columns(4)
    aj_atq_loc = a1.number_input("Ataque Local %", value=_a_float_seguro(intel.get("ajuste_ataque_local") if intel else None, 0.0), step=1.0)
    aj_def_loc = a2.number_input("Defensa Local %", value=_a_float_seguro(intel.get("ajuste_defensa_local") if intel else None, 0.0), step=1.0)
    aj_atq_vis = a3.number_input("Ataque Visita %", value=_a_float_seguro(intel.get("ajuste_ataque_visita") if intel else None, 0.0), step=1.0)
    aj_def_vis = a4.number_input("Defensa Visita %", value=_a_float_seguro(intel.get("ajuste_defensa_visita") if intel else None, 0.0), step=1.0)

if st.button("⚡ 1. Evaluar Cuotas y Correr Monte Carlo", type="primary", width="stretch"):
    if not cuotas_manuales:
        st.error("Primero pega al menos una cuota válida con decimales (ej. 1.85) en el cuadro de texto.")
        st.stop()

    _axiom_reset_partido(clave_partido, clave_parte_fecha)

with st.spinner("Calculando probabilidades Monte Carlo y aplicando filtro matemático..."):
        if not intel:
            intel = obtener_inteligencia_completa_partido(comp_sel, eq_loc, eq_vis)
            st.session_state["intel"][clave_partido] = intel

        # Anclaje en vivo a Pinnacle (The Odds API) antes de correr Monte Carlo
        if _es_nba(comp_sel) and intel is not None:
            try:
                consenso_pin = obtener_consenso_pinnacle_odds_api(comp_sel, eq_loc, eq_vis)
                if isinstance(consenso_pin, dict) and consenso_pin.get("ok"):
                    ou = consenso_pin.get("over_under") or {}
                    hc = consenso_pin.get("handicap") or {}
                    if ou.get("linea") is not None:
                        intel["pinnacle_total"] = float(ou["linea"])
                    if hc.get("linea_home") is not None:
                        intel["pinnacle_spread_local"] = float(hc["linea_home"])
            except Exception as e:
                st.warning(f"No se pudo anclar a Pinnacle: {e}")

        if aj_atq_loc == 0.0 and aj_def_loc == 0.0 and aj_atq_vis == 0.0 and aj_def_vis == 0.0 and intel:
            aj_atq_loc = _a_float_seguro(intel.get("ajuste_ataque_local"), 0.0)
            aj_def_loc = _a_float_seguro(intel.get("ajuste_defensa_local"), 0.0)
            aj_atq_vis = _a_float_seguro(intel.get("ajuste_ataque_visita"), 0.0)
            aj_def_vis = _a_float_seguro(intel.get("ajuste_defensa_visita"), 0.0)

        cuotas_leidas = _normalizar_nombres_cuotas(
            dict(cuotas_manuales),
            eq_loc,
            eq_vis,
            es_nba=_es_nba(comp_sel),
        )

        row_loc = df_comp[df_comp["equipo"] == eq_loc].iloc[0].to_dict() if not df_comp[df_comp["equipo"] == eq_loc].empty else {"nombre": eq_loc}
        row_vis = df_comp[df_comp["equipo"] == eq_vis].iloc[0].to_dict() if not df_comp[df_comp["equipo"] == eq_vis].empty else {"nombre": eq_vis}
        row_loc["nombre"] = eq_loc
        row_vis["nombre"] = eq_vis

        probs, meta = ejecutar_simulacion_montecarlo(
            competicion=comp_sel,
            datos_local=row_loc,
            datos_visita=row_vis,
            inteligencia=intel,
            cuotas_betplay=cuotas_leidas,
            ajuste_ataque_local=aj_atq_loc,
            ajuste_defensa_local=aj_def_loc,
            ajuste_ataque_visita=aj_atq_vis,
            ajuste_defensa_visita=aj_def_vis,
        )
        tabla_completa = _construir_tabla_calibrada(
            cuotas_leidas=cuotas_leidas,
            probs_base=probs,
            meta=meta,
            movimientos={},
            equipo_local=eq_loc,
            equipo_visita=eq_vis,
            competicion=comp_sel,
        )

        st.session_state["filtro_cuantitativo_map"][clave_partido] = {
            "cuotas_leidas": cuotas_leidas,
            "tabla_completa": tabla_completa,
            "meta": meta,
            "intel": intel,
            "aj_base": {
                "atq_loc": aj_atq_loc,
                "def_loc": aj_def_loc,
                "atq_vis": aj_atq_vis,
                "def_vis": aj_def_vis,
            },
        }

filtro_res = st.session_state["filtro_cuantitativo_map"].get(clave_partido)
picks_candidatos_activos = []
tabla_pre_kelly = []

if filtro_res:
    tabla_pre_kelly = _enriquecer_tabla_con_kelly(
        tabla_completa=filtro_res["tabla_completa"],
        banca_cop=banca_cop,
        dictamen="RESPALDA",
        confianza="alta",
        competicion=comp_sel,
        modo_perfil=modo_perfil,
    )
    picks_candidatos_activos = [r for r in tabla_pre_kelly if _a_float_seguro(r.get("Stake_%"), 0.0) > 0]

    if len(filtro_res["cuotas_leidas"]) > 0:
        st.success(
            f"Cuotas leídas: {len(filtro_res['cuotas_leidas'])} | "
            f"Mercados modelados en tabla: {len(tabla_pre_kelly)} | "
            f"Filtro activo: **{modo_perfil}**"
        )
        st.dataframe(pd.DataFrame(tabla_pre_kelly), width="stretch", hide_index=True)
    else:
        st.info("Pega las cuotas reales de BetPlay arriba y presiona '1. Evaluar Cuotas y Correr Monte Carlo' para ver la tabla.")

    # v2.5 Modo Sombra: referencia visual de Pinnacle (no registra CSV en Paso 1 ni altera v2.4)
    _render_bloque_sombra_pinnacle(comp_sel, eq_loc, eq_vis, fecha_partido_txt, filtro_res["meta"], clave_parte_fecha)

    if picks_candidatos_activos:
        cand = picks_candidatos_activos[0]
        st.success(
            f"✅ **VALOR MATEMÁTICO DETECTADO ({len(picks_candidatos_activos)} pick(s)):** `{cand['Mercado']}` @ **{cand['Cuota_BetPlay']}** "
            f"(Prob: {cand['Prob_Modelo_%']}% | EV: +{cand['EV_%']}%). "
            "Ya puedes avanzar al **Paso 2 (Parte Oficial en Aleia)** para verificar bajas."
        )
    else:
        st.error(
            f"⛔ **NO HAY VALOR MATEMÁTICO EN `{modo_perfil}` — DESCARTAR PARTIDO.** "
            "Ningún mercado superó los filtros de Prob/Cuota/EV. No es necesario consultar a Aleia."
        )

# ==============================================================================
# PASO 2: PARTE OFICIAL EN ALEIA (SOLO SI HAY VALOR MATEMÁTICO)
# ==============================================================================
st.divider()
st.subheader("2️⃣ Parte Oficial en Aleia (Solo para partidos con valor)")

parte = st.session_state["parte_aleia_map"].get(clave_parte_fecha)
parte_editado = ""
contexto_manual = ""
resim_atq_loc = 0.0
resim_def_loc = 0.0
resim_atq_vis = 0.0
resim_def_vis = 0.0

if not filtro_res:
    st.info("Ejecuta primero el **Paso 1** para saber si este partido tiene valor matemático antes de consultar a Aleia.")
elif not picks_candidatos_activos:
    st.caption("Paso 2 omitido automáticamente porque ningún mercado aprobó el filtro cuantitativo en el modo activo.")
else:
    forzar_aleia = st.checkbox("Forzar actualización en vivo (ignorar caché 2h)", value=False)
    if st.button("🔍 2. Consultar Parte Oficial en Aleia", type="primary", width="stretch"):
        with st.spinner("Aleia verificando calendario oficial, sede y parte médico por equipo..."):
            deporte_txt = "NBA" if _es_nba(comp_sel) else "Fútbol"
            res_parte = consultar_parte_oficial_aleia(
                deporte=deporte_txt,
                competicion=comp_sel,
                equipo_local=eq_loc,
                equipo_visitante=eq_vis,
                fecha_partido=fecha_partido_txt,
                forzar_actualizacion=forzar_aleia,
            )
            st.session_state["parte_aleia_map"][clave_parte_fecha] = res_parte
            parte = res_parte

    if parte:
        if not parte.get("ok"):
            st.error(parte.get("mensaje_estado", "Error en el puente con Aleia."))
        else:
            if parte.get("alerta_critica"):
                st.warning(
                    f"⚠️ AVISO ALEIA (revisa o pega el parte real abajo antes del Paso 3):\n\n{parte.get('reporte_tactico', '')[:400]}"
                )
            elif parte.get("desde_cache"):
                st.caption(f"⚡ Reporte desde caché compartida (válido 2h) | {parte.get('timestamp', '')} | Ruta: {parte.get('ruta_usada', '')}")
            else:
                st.caption(f"🌐 Reporte verificado en vivo | Ruta: {parte.get('ruta_usada', '')}")

            parte_editado = st.text_area(
                "Reporte oficial verificado (puedes pegar aquí bajas/alineaciones confirmadas antes de auditar):",
                value=parte.get("reporte_tactico", ""),
                height=210,
                key=f"txt_parte_{clave_parte_fecha}",
            )
    else:
        parte_editado = st.text_area(
            "¿Tienes ya el parte oficial de la web? Pégalo aquí directo o pulsa '2. Consultar Parte Oficial en Aleia':",
            value="",
            height=140,
            key=f"txt_parte_manual_{clave_parte_fecha}",
        )

    bajas_nuevas_aleia = _extraer_bajas_nuevas_aleia(parte_editado, filtro_res.get("intel"))
    sincronizar_estado_aleia_partido(clave_parte_fecha, bajas_nuevas_aleia)

    if intel:
        st.info(f"**Tipo de Partido Detectado:** {intel['tipo_partido']} | **Sede ESPN:** {intel['sede']}")
        tiene_respaldo_web = any(
            k in (parte_editado or "").upper()
            for k in ("RESPALDO WEB FILTRADO POR ALEIA", "FUENTES DE RESPALDO WEB VERIFICADAS")
        )
        txt_sin_bajas = "Sin bajas en ESPN (ver respaldo web de Aleia arriba)" if tiene_respaldo_web else "Sin bajas reportadas"
        col_l, col_v = st.columns(2)
        with col_l:
            st.markdown(f"**Últimos 5 {eq_loc}:** {', '.join(intel['local']['ultimos_5']) or 'Sin registro'}")
            st.markdown(f"**Bajas ESPN {eq_loc}:** {', '.join(intel['local']['bajas']) or txt_sin_bajas}")
        with col_v:
            st.markdown(f"**Últimos 5 {eq_vis}:** {', '.join(intel['visita']['ultimos_5']) or 'Sin registro'}")
            st.markdown(f"**Bajas ESPN {eq_vis}:** {', '.join(intel['visita']['bajas']) or txt_sin_bajas}")

    c_rj1, c_rj2 = st.columns(2)
    with c_rj1:
        resim_atq_loc = st.number_input(
            f"Ajuste extra ataque {eq_loc} % por bajas nuevas de Aleia (0 = sin cambios)",
            value=0.0,
            step=1.0,
            key=f"resim_loc_{clave_parte_fecha}",
        )
        resim_def_loc = st.number_input(
            f"Ajuste extra defensa {eq_loc} % por bajas nuevas de Aleia (0 = sin cambios)",
            value=0.0,
            step=1.0,
            key=f"resim_def_loc_{clave_parte_fecha}",
        )
    with c_rj2:
        resim_atq_vis = st.number_input(
            f"Ajuste extra ataque {eq_vis} % por bajas nuevas de Aleia (0 = sin cambios)",
            value=0.0,
            step=1.0,
            key=f"resim_vis_{clave_parte_fecha}",
        )
        resim_def_vis = st.number_input(
            f"Ajuste extra defensa {eq_vis} % por bajas nuevas de Aleia (0 = sin cambios)",
            value=0.0,
            step=1.0,
            key=f"resim_def_vis_{clave_parte_fecha}",
        )

    contexto_manual = st.text_input(
        "Dato Táctico Adicional del Operador (opcional, ej: 'Visita con rotación' o 'Final de vuelta')",
        value="",
    )

# ==============================================================================
# PASO 3: AUDITORÍA CONTEXTUAL FINAL (JUEZ + BITÁCORA + TELEGRAM)
# ==============================================================================
ejecutar_auditoria = False
if filtro_res and picks_candidatos_activos:
    st.divider()
    st.subheader("3️⃣ Auditoría Contextual Final (Juez Cuantitativo)")
    ejecutar_auditoria = st.button(
        "⚖️ 3. Emitir Veredicto Final (Auditar con Parte Oficial)",
        type="primary",
        width="stretch",
    )

    if ejecutar_auditoria:
        if not (parte_editado or "").strip() and not (contexto_manual or "").strip():
            st.error("Primero consulta a Aleia o pega el parte oficial/bajas en el cuadro del **Paso 2** antes de auditar.")
            st.stop()

        tabla_para_auditar = filtro_res["tabla_completa"]
        meta_para_auditar = filtro_res["meta"]

        hubo_resimulacion = any(
            v != 0.0 for v in (resim_atq_loc, resim_def_loc, resim_atq_vis, resim_def_vis)
        )
        if hubo_resimulacion:
            with st.spinner("Re-simulando Monte Carlo con el ajuste de bajas de Aleia..."):
                row_loc = df_comp[df_comp["equipo"] == eq_loc].iloc[0].to_dict() if not df_comp[df_comp["equipo"] == eq_loc].empty else {"nombre": eq_loc}
                row_vis = df_comp[df_comp["equipo"] == eq_vis].iloc[0].to_dict() if not df_comp[df_comp["equipo"] == eq_vis].empty else {"nombre": eq_vis}
                row_loc["nombre"] = eq_loc
                row_vis["nombre"] = eq_vis
                intel_base = filtro_res["intel"]
                aj_base = filtro_res.get("aj_base", {})
                probs_re, meta_re = ejecutar_simulacion_montecarlo(
                    competicion=comp_sel,
                    datos_local=row_loc,
                    datos_visita=row_vis,
                    inteligencia=intel_base,
                    cuotas_betplay=filtro_res["cuotas_leidas"],
                    ajuste_ataque_local=_a_float_seguro(aj_base.get("atq_loc"), _a_float_seguro(intel_base.get("ajuste_ataque_local"), 0.0)) + resim_atq_loc,
                    ajuste_defensa_local=_a_float_seguro(aj_base.get("def_loc"), _a_float_seguro(intel_base.get("ajuste_defensa_local"), 0.0)) + resim_def_loc,
                    ajuste_ataque_visita=_a_float_seguro(aj_base.get("atq_vis"), _a_float_seguro(intel_base.get("ajuste_ataque_visita"), 0.0)) + resim_atq_vis,
                    ajuste_defensa_visita=_a_float_seguro(aj_base.get("def_vis"), _a_float_seguro(intel_base.get("ajuste_defensa_visita"), 0.0)) + resim_def_vis,
                )
                tabla_para_auditar = _construir_tabla_calibrada(
                    cuotas_leidas=filtro_res["cuotas_leidas"],
                    probs_base=probs_re,
                    meta=meta_re,
                    movimientos={},
                    equipo_local=eq_loc,
                    equipo_visita=eq_vis,
                    competicion=comp_sel,
                )
                meta_para_auditar = meta_re
                tabla_pre_kelly = _enriquecer_tabla_con_kelly(
                    tabla_completa=tabla_para_auditar,
                    banca_cop=banca_cop,
                    dictamen="RESPALDA",
                    confianza="alta",
                    competicion=comp_sel,
                    modo_perfil=modo_perfil,
                )
                marcar_bajas_aleia_simuladas(clave_parte_fecha)

        contexto_consolidado = (
            f"PARTE OFICIAL VERIFICADO POR ALEIA Y APROBADO POR OPERADOR ({fecha_partido_txt}):\n"
            f"{parte_editado.strip()}\n\n"
            f"NOTA TÁCTICA ADICIONAL DEL OPERADOR: {contexto_manual.strip() or 'Ninguna.'}"
        ).strip()

        with st.spinner("Auditando tabla completa con contexto real y emitiendo veredicto..."):
            auditoria, veredicto = consultar_consejo_ia(
                comp_sel,
                eq_loc,
                eq_vis,
                meta_para_auditar,
                filtro_res["intel"],
                tabla_pre_kelly,
                contexto_consolidado,
                regla_disciplina=REGLA_AUDITORIA_DISCIPLINA,
                modo_perfil=modo_perfil,
            )
            dictamen_ctx, confianza_ctx = _detectar_dictamen_y_confianza(auditoria, veredicto)

            bajas_pendientes_actuales = st.session_state.get("aleia_bajas_pendientes_map", {}).get(clave_parte_fecha, [])
            bajas_incorporadas = st.session_state.get("aleia_bajas_incorporadas_map", {}).get(clave_parte_fecha, True)
            bajas_nuevas_sin_simular = bool(bajas_pendientes_actuales) and (not bool(bajas_incorporadas))

            cand_principal = picks_candidatos_activos[0]
            proy_candado = meta_para_auditar.get("total_proyectado") if _es_nba(comp_sel) else None
            resultado_candado = evaluar_candado_under_residual(
                mercado=cand_principal.get("Mercado", ""),
                linea=_extraer_linea_limpia(cand_principal.get("Mercado", "")),
                proyeccion_total=_a_float_seguro(proy_candado),
                bajas_nuevas_sin_simular=bajas_nuevas_sin_simular,
                bajas_no_modeladas=bajas_pendientes_actuales,
                liga=comp_sel,
            )

            dictamen_post = "BLOQUEA" if resultado_candado.get("veto_activo") else dictamen_ctx
            tabla_final_aud = _enriquecer_tabla_con_kelly(
                tabla_completa=tabla_para_auditar,
                banca_cop=banca_cop,
                dictamen=dictamen_post,
                confianza=confianza_ctx,
                competicion=comp_sel,
                modo_perfil=modo_perfil,
            )

            msg_sync = ""
            # Registro único en bitácora sombra CSV (solo en Paso 3, con dictamen_post ya resuelto)
            if _es_nba(comp_sel):
                sombra_map = st.session_state.setdefault("sombra_pinnacle_map", {})
                sombra_final = sombra_map.get(clave_parte_fecha)
                if hubo_resimulacion or sombra_final is None or not sombra_final.get("ok"):
                    sombra_final = _calcular_sombra_desde_meta(
                        comp_sel, eq_loc, eq_vis, fecha_partido_txt, meta_para_auditar
                    )
                    if sombra_final is not None:
                        sombra_map[clave_parte_fecha] = sombra_final
                _, msg_sombra = _registrar_fila_bitacora_sombra_csv(
                    competicion=comp_sel,
                    eq_loc=eq_loc,
                    eq_vis=eq_vis,
                    fecha_partido_cot=fecha_partido_txt,
                    sombra=sombra_final,
                    hubo_resimulacion=hubo_resimulacion,
                    dictamen_final=dictamen_post,
                )
                msg_sync += f"Sombra CSV: {msg_sombra}. "

            try:
                from bitacora import registrar_picks_aprobados
                n_reg = registrar_picks_aprobados(comp_sel, eq_loc, eq_vis, tabla_final_aud, auditoria, veredicto)
                if n_reg > 0:
                    msg_sync += f"Bitácora local: {n_reg} pick(s) guardado(s). "
            except Exception as _e_bit:
                msg_sync += f"Bitácora local aviso: {_e_bit}. "

            n_gs, estado_gs = _sincronizar_picks_google_sheets(
                comp_sel,
                eq_loc,
                eq_vis,
                tabla_final_aud,
                dictamen_post,
                confianza_ctx,
                modo_perfil=modo_perfil,
            )
            puerta_txt = "WEB" if os.path.exists("/mount/src") else "LOCAL"
            etiqueta_sync = _clasificar_etiqueta_modo(modo_perfil)
            if n_gs > 0:
                msg_sync += f"Google Sheets [{puerta_txt} | {etiqueta_sync}]: {n_gs} pick(s) enviado(s) ({estado_gs})."
            else:
                msg_sync += f"Google Sheets [{puerta_txt} | {etiqueta_sync}]: {estado_gs}."

            st.session_state["ultimo_resultado_sim"][clave_partido] = {
                "cuotas_leidas": filtro_res["cuotas_leidas"],
                "tabla_completa": tabla_para_auditar,
                "meta": meta_para_auditar,
                "intel": filtro_res["intel"],
                "auditoria": auditoria,
                "veredicto": veredicto,
                "dictamen_ctx": dictamen_ctx,
                "dictamen_post": dictamen_post,
                "resultado_candado": resultado_candado,
                "confianza_ctx": confianza_ctx,
                "modo_auditado": modo_perfil,
                "msg_sync": msg_sync,
            }

res_sim = st.session_state["ultimo_resultado_sim"].get(clave_partido)
if res_sim:
    dictamen_ctx = res_sim["dictamen_ctx"]
    dictamen_post = res_sim.get("dictamen_post", dictamen_ctx)
    resultado_candado = res_sim.get("resultado_candado")
    dictamen_efectivo = "BLOQUEA" if (resultado_candado and resultado_candado.get("veto_activo")) else dictamen_post

    tabla_final = _enriquecer_tabla_con_kelly(
        tabla_completa=res_sim["tabla_completa"],
        banca_cop=banca_cop,
        dictamen=dictamen_efectivo,
        confianza=res_sim["confianza_ctx"],
        competicion=comp_sel,
        modo_perfil=modo_perfil,
    )
    meta = res_sim["meta"]
    auditoria = res_sim["auditoria"]
    veredicto = res_sim["veredicto"]
    confianza_ctx = res_sim["confianza_ctx"]
    modo_auditado = res_sim.get("modo_auditado", modo_perfil)
    es_vista_previa = (modo_perfil != modo_auditado)

    if es_vista_previa:
        st.warning(
            f"⚠️ Vista previa en **{modo_perfil}**: el Juez auditó originalmente **{modo_auditado}**. "
            "Google Sheets queda bloqueado hasta que re-ejecutes el Paso 3 en el modo que vas a registrar."
        )

    if any(k in comp_sel.lower() for k in ("champions", "europa league", "conference")) and any(
        "under" in str(r.get("Mercado", "")).lower() and _a_float_seguro(r.get("Stake_%"), 0.0) > 0 for r in tabla_final
    ):
        st.warning("Aviso AXIOM v2.4 (Torneo UEFA): Mercado Under en competición continental. Verificar ritmo eliminatorio antes de ejecutar.")

    c_aud, c_ver = st.columns(2)
    with c_aud:
        st.subheader("Auditoría Contextual y Táctica")
        _render_bloque_auditoria(auditoria, resultado_candado)
    with c_ver:
        st.subheader("Veredicto Final (Juez Cuantitativo)")
        if dictamen_efectivo == "BLOQUEA":
            st.error(veredicto)
        else:
            st.success(veredicto)
        if res_sim.get("msg_sync"):
            st.caption(res_sim["msg_sync"])

    stakes_activos = [
        f"📍 - {r['Mercado']} @ {r['Cuota_BetPlay']}\n"
        f"Prob: {r['Prob_Modelo_%']}% | EV: +{r['EV_%']}% | Stake: {r['Unidades']} u ({r['Stake_COP']} COP)"
        for r in tabla_final
        if _a_float_seguro(r.get("Stake_%"), 0.0) > 0
    ]
    hay_aprobadas = len(stakes_activos) > 0
    icono_estado = "✅" if hay_aprobadas else "⛔"
    etiqueta_modo = f"{modo_auditado} [VISTA PREVIA -> {modo_perfil}]" if es_vista_previa else modo_perfil
    estado_titulo = f"APROBADO [{etiqueta_modo}]" if hay_aprobadas else f"NO OPERAR [{etiqueta_modo}]"
    titulo_seccion = "APUESTA SUGERIDA" if hay_aprobadas else "PRONOSTICO"
    bloque_stakes = (
        "\n".join(stakes_activos)
        if hay_aprobadas
        else "📍 - Sin ejecucion (ningun mercado supero filtros de riesgo)."
    )

    veredicto_limpio = re.sub(r"\[Modelo:[^\]]+\]\s*", "", str(veredicto or "")).strip()
    m_conf = re.search(r"\*{0,2}Confianza:\*{0,2}\s*([^\n•]+)", veredicto_limpio, flags=re.IGNORECASE)
    m_riesgo = re.search(r"\*{0,2}Riesgo principal:\*{0,2}\s*([^\n•]+)", veredicto_limpio, flags=re.IGNORECASE)

    confianza_linea = m_conf.group(1).strip() if m_conf else confianza_ctx.capitalize()
    riesgo_linea = (
        m_riesgo.group(1).strip()
        if m_riesgo
        else "Sin riesgos criticos adicionales."
    )

    proy_val = meta.get("goles_esperados_totales", meta.get("total_proyectado"))
    unidad_proy = " pts" if _es_nba(comp_sel) else " goles"
    proy_txt = f"{proy_val}{unidad_proy}" if proy_val is not None else "N/D"

    encabezado_limpio = sanitizar_texto_plano(
        f"Partido: {eq_loc} vs {eq_vis}\n"
        f"Liga: {comp_sel} | Dictamen: {dictamen_efectivo}\n"
        f"Proyeccion: {proy_txt}\n\n"
        f"{titulo_seccion} (Banca ${int(banca_cop):,} COP):".replace(",", ".")
    )
    pie_limpio = sanitizar_texto_plano(
        f"- Confianza: {confianza_linea}\n"
        f"- Riesgo: {riesgo_linea}"
    )

    msg_tg = f"{icono_estado} {estado_titulo}\n{encabezado_limpio}\n{bloque_stakes}\n\n{pie_limpio}"

    st.subheader("Reporte Limpio para Telegram / WhatsApp (Copiar / Pegar)")
    st.code(msg_tg, language="text")

    if ejecutar_auditoria:
        ok_tg, resp_tg = enviar_alerta_telegram(msg_tg)
        if ok_tg:
            st.caption(f"Telegram: {resp_tg}")
        else:
            st.warning(f"Telegram: {resp_tg}")

# ==============================================================================
# VISOR Y LIQUIDACIÓN TÁCTIL EN GOOGLE DRIVE (PC Y CELULAR)
# ==============================================================================
st.divider()
with st.expander("📊 Ver Bitácora Sincronizada en Google Drive (Bitacora_AXIOM)", expanded=False):
    if st.button("🔄 Actualizar Bitácora desde Google Drive", width="stretch"):
        with st.spinner("Consultando Bitacora_AXIOM en Google Sheets..."):
            df_gs, msg_gs = _leer_bitacora_google_sheets()
            if df_gs is not None and not df_gs.empty:
                st.session_state["df_bitacora_gs"] = df_gs
            elif df_gs is not None:
                st.info(msg_gs)
            else:
                st.error(f"No se pudo leer Bitacora_AXIOM: {msg_gs}")

    df_gs_cache = st.session_state.get("df_bitacora_gs")
    if df_gs_cache is not None and not df_gs_cache.empty:
        st.success(f"Total registros sincronizados en Drive: {len(df_gs_cache)} (mostrando los 25 más recientes arriba)")
        df_vista = df_gs_cache.iloc[::-1].head(25).copy().reset_index(drop=True)

        st.markdown("#### 📱 Actualizar Resultado (Táctil Móvil / PC)")
        opciones_filas = [
            f"{i + 1}. [{df_vista.loc[i, 'Fecha']} {df_vista.loc[i, 'Hora']}] {df_vista.loc[i, 'Partido']} — {df_vista.loc[i, 'Pick']} (Actual: {df_vista.loc[i, 'Resultado'] or 'PENDIENTE'})"
            for i in range(len(df_vista))
        ]
        sel_txt = st.selectbox(
            "1️⃣ Selecciona el partido / pick a liquidar:",
            opciones_filas,
            key="sel_pick_liquidar_movil",
        )
        idx_sel = opciones_filas.index(sel_txt)
        fila_sel = df_vista.loc[idx_sel]

        res_actual = str(fila_sel.get("Resultado", "")).strip().upper()
        opciones_estado = ["GANADO", "PERDIDO", "NULO"]
        idx_radio = opciones_estado.index(res_actual) if res_actual in opciones_estado else 0

        nuevo_estado = st.radio(
            "2️⃣ Elige cómo cerró el pick:",
            opciones_estado,
            index=idx_radio,
            horizontal=True,
            key=f"radio_res_{idx_sel}_{fila_sel.get('Fecha', '')}_{fila_sel.get('Hora', '')}",
        )

        if st.button("💾 Guardar Resultado en Google Sheets", type="primary", width="stretch"):
            with st.spinner("Actualizando celda Resultado en Bitacora_AXIOM..."):
                ok_u, msg_u = _actualizar_resultado_google_sheets(
                    fecha=fila_sel.get("Fecha", ""),
                    hora=fila_sel.get("Hora", ""),
                    partido=fila_sel.get("Partido", ""),
                    pick=fila_sel.get("Pick", ""),
                    resultado=nuevo_estado,
                )
                if ok_u:
                    df_recarga, _ = _leer_bitacora_google_sheets()
                    if df_recarga is not None and not df_recarga.empty:
                        st.session_state["df_bitacora_gs"] = df_recarga
                    st.success(f"✅ {fila_sel.get('Partido', '')} actualizado a **{nuevo_estado}** en Bitacora_AXIOM.")
                    st.rerun()
                else:
                    st.error(f"Error al actualizar: {msg_u}")

        st.divider()
        st.dataframe(df_vista, width="stretch", hide_index=True)