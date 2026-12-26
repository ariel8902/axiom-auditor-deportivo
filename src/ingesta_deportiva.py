import copy
import datetime as dt
import json
import os
import re
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, List

import pandas as pd
import requests

DIR_DATOS = Path(__file__).resolve().parent.parent / "datos"
DIR_DATOS.mkdir(parents=True, exist_ok=True)
ARCHIVO_MATRIZ = DIR_DATOS / "matriz_rendimiento.csv"
ARCHIVO_ENV = Path(__file__).resolve().parent.parent / ".env"

LIGAS_SOPORTADAS = {
    "Colombia - Liga BetPlay": ("soccer", "col.1"),
    "Inglaterra - Premier League": ("soccer", "eng.1"),
    "España - LaLiga": ("soccer", "esp.1"),
    "Italia - Serie A": ("soccer", "ita.1"),
    "Alemania - Bundesliga": ("soccer", "ger.1"),
    "Francia - Ligue 1": ("soccer", "fra.1"),
    "UEFA - Champions League": ("soccer", "uefa.champions"),
    "UEFA - Europa League": ("soccer", "uefa.europa"),
    "CONMEBOL - Copa Libertadores": ("soccer", "conmebol.libertadores"),
    "CONMEBOL - Copa Sudamericana": ("soccer", "conmebol.sudamericana"),
    "Argentina - Liga Profesional": ("soccer", "arg.1"),
    "Brasil - Brasileirao Serie A": ("soccer", "bra.1"),
    "México - Liga MX": ("soccer", "mex.1"),
    "EE.UU. - NBA": ("basketball", "nba"),
    "Europa - Euroliga": ("basketball_apisports", "120"),
}

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# Caché en memoria de modelos Gemini (evita consultar /v1beta/models en cada partido)
_CACHE_MODELOS_GEMINI: Dict[str, Any] = {"ts": 0.0, "modelos": []}

# Caché en memoria de consenso Pinnacle (TTL 10 min positivos, 120 s negativos)
_CACHE_CONSENSO_PINNACLE: Dict[str, Dict[str, Any]] = {}
_CACHE_ODDS_API_DEPORTE: Dict[str, Dict[str, Any]] = {}


def _es_baloncesto(texto: str) -> bool:
    t = str(texto or "").lower()
    return any(k in t for k in ("nba", "baloncesto", "basketball", "euroliga", "wnba", "acb"))


def _leer_env_key(nombre: str) -> str:
    val = os.environ.get(nombre, "").strip()
    if val:
        return val
    if ARCHIVO_ENV.exists():
        for ln in ARCHIVO_ENV.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln.startswith(f"{nombre}="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _obtener_api_sports_key() -> str:
    return _leer_env_key("API_SPORTS_KEY")


def _obtener_the_odds_api_key() -> str:
    return _leer_env_key("THE_ODDS_API_KEY") or _leer_env_key("ODDS_API_KEY")


def _obtener_gemini_key() -> str:
    return _leer_env_key("GEMINI_API_KEY")


def _obtener_modelos_gemini(gk: str) -> List[str]:
    ahora = time.time()
    if _CACHE_MODELOS_GEMINI["modelos"] and (ahora - _CACHE_MODELOS_GEMINI["ts"]) < 21600:
        return _CACHE_MODELOS_GEMINI["modelos"]
    try:
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": gk},
            timeout=8,
        )
        if resp.status_code == 200:
            mods = [
                m["name"].replace("models/", "")
                for m in resp.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])
                and "gemini" in m.get("name", "")
                and "embedding" not in m.get("name", "")
            ]
            if mods:
                _CACHE_MODELOS_GEMINI["ts"] = ahora
                _CACHE_MODELOS_GEMINI["modelos"] = mods
                return mods
    except Exception:
        pass
    return _CACHE_MODELOS_GEMINI["modelos"] or ["gemini-2.0-flash", "gemini-1.5-flash"]


def _extraer_stat(stats: List[Dict[str, Any]], nombres: List[str], default: float = 0.0) -> float:
    for s in stats:
        if s.get("name") in nombres or s.get("abbreviation") in nombres:
            try:
                return float(s.get("value", default))
            except (ValueError, TypeError):
                pass
    return default


def _aplicar_regresion_media(media_equipo: float, pj: float, media_liga: float, k_prior: float) -> float:
    """
    Aplica shrinkage / regresión a la media de la liga para evitar distorsiones
    al inicio de temporada o torneo cuando hay pocos partidos jugados (pj).
    """
    pj_pos = max(float(pj or 0.0), 0.0)
    return ((pj_pos * float(media_equipo)) + (float(k_prior) * float(media_liga))) / (pj_pos + float(k_prior))


def _sincronizar_euroliga_apisports(nombre_liga: str, league_id: str) -> List[Dict[str, Any]]:
    api_key = _obtener_api_sports_key()
    if not api_key:
        return []

    headers_ap = {"x-apisports-key": api_key}
    anio_actual = dt.date.today().year
    temporadas_prueba = [str(anio_actual), str(anio_actual - 1)]

    filas = []
    for season in temporadas_prueba:
        try:
            resp = requests.get(
                "https://v1.basketball.api-sports.io/standings",
                headers=headers_ap,
                params={"league": league_id, "season": season},
                timeout=12,
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("response", [])
            if not data:
                continue
            grupos = data if isinstance(data[0], list) else [data]
            vistos = set()
            for grupo in grupos:
                for ent in grupo:
                    team = ent.get("team", {})
                    equipo_id = str(team.get("id", ""))
                    equipo_nombre = team.get("name", "")
                    if not equipo_nombre or equipo_id in vistos:
                        continue
                    vistos.add(equipo_id)

                    games = ent.get("games", {})
                    pj = max(float(games.get("played", 1) or 1), 1.0)
                    points = ent.get("points", {})
                    pf_total = float(points.get("for", 0) or 0)
                    pa_total = float(points.get("against", 0) or 0)

                    media_anotada_cruda = (pf_total / pj) if pf_total > 0 else 82.0
                    media_recibida_cruda = (pa_total / pj) if pa_total > 0 else 82.0

                    # Regresión a la media de Euroliga (82.0 pts, k=6 juegos fantasma)
                    media_anotada = _aplicar_regresion_media(media_anotada_cruda, pj, 82.0, 6.0)
                    media_recibida = _aplicar_regresion_media(media_recibida_cruda, pj, 82.0, 6.0)

                    # Medias NEUTRAS: la localía la aplica únicamente nucleo_montecarlo.py
                    filas.append({
                        "competicion": nombre_liga,
                        "deporte": "BALONCESTO",
                        "slug_espn": f"apisports:{league_id}:{season}",
                        "equipo_id": equipo_id,
                        "equipo": equipo_nombre,
                        "pj": int(pj),
                        "media_anotada": round(media_anotada, 3),
                        "media_recibida": round(media_recibida, 3),
                        "indice_ataque_local": round(media_anotada, 2),
                        "indice_defensa_local": round(media_recibida, 2),
                        "indice_ataque_visita": round(media_anotada, 2),
                        "indice_defensa_visita": round(media_recibida, 2),
                    })
            if filas:
                break
        except Exception:
            continue

    return filas


def sincronizar_todas_las_ligas() -> pd.DataFrame:
    filas = []
    for nombre_liga, (deporte_api, slug) in LIGAS_SOPORTADAS.items():
        if deporte_api == "basketball_apisports":
            filas.extend(_sincronizar_euroliga_apisports(nombre_liga, slug))
            continue

        deporte_norm = "FUTBOL" if deporte_api == "soccer" else "BALONCESTO"
        url = f"https://site.api.espn.com/apis/v2/sports/{deporte_api}/{slug}/standings"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            data = resp.json()
        except Exception:
            continue

        grupos = data.get("children", [])
        if not grupos and "standings" in data:
            grupos = [{"standings": data["standings"]}]

        vistos = set()
        for g in grupos:
            entries = g.get("standings", {}).get("entries", [])
            for ent in entries:
                team = ent.get("team", {})
                equipo_id = str(team.get("id", ""))
                equipo_nombre = team.get("displayName") or team.get("name", "")
                if not equipo_nombre or equipo_id in vistos:
                    continue
                vistos.add(equipo_id)

                stats = ent.get("stats", [])
                pj = max(_extraer_stat(stats, ["gamesPlayed", "GP"], 1.0), 1.0)
                gf = _extraer_stat(stats, ["pointsFor", "PF", "goalsFor"], 0.0)
                gc = _extraer_stat(stats, ["pointsAgainst", "PA", "goalsAgainst"], 0.0)

                if deporte_norm == "BALONCESTO":
                    avg_pf = _extraer_stat(stats, ["avgPointsFor", "PPG"], 0.0)
                    avg_pa = _extraer_stat(stats, ["avgPointsAgainst", "OPPG"], 0.0)
                    if avg_pf > 70:
                        media_anotada_cruda = avg_pf
                    elif gf > 250:
                        media_anotada_cruda = gf / pj
                    elif gf > 70:
                        media_anotada_cruda = gf
                    else:
                        media_anotada_cruda = 112.0

                    if avg_pa > 70:
                        media_recibida_cruda = avg_pa
                    elif gc > 250:
                        media_recibida_cruda = gc / pj
                    elif gc > 70:
                        media_recibida_cruda = gc
                    else:
                        media_recibida_cruda = 112.0

                    # Regresión a la media NBA (112.0 pts, k=8 juegos fantasma)
                    media_anotada = _aplicar_regresion_media(media_anotada_cruda, pj, 112.0, 8.0)
                    media_recibida = _aplicar_regresion_media(media_recibida_cruda, pj, 112.0, 8.0)
                else:
                    media_anotada_cruda = gf / pj if gf > 0 else 1.35
                    media_recibida_cruda = gc / pj if gc > 0 else 1.35

                    # Regresión a la media Fútbol (1.35 goles, k=5 juegos fantasma)
                    media_anotada = _aplicar_regresion_media(media_anotada_cruda, pj, 1.35, 5.0)
                    media_recibida = _aplicar_regresion_media(media_recibida_cruda, pj, 1.35, 5.0)

                # Medias NEUTRAS: la localía la aplica únicamente nucleo_montecarlo.py
                decimales = 3 if deporte_norm == "FUTBOL" else 2
                filas.append({
                    "competicion": nombre_liga,
                    "deporte": deporte_norm,
                    "slug_espn": slug,
                    "equipo_id": equipo_id,
                    "equipo": equipo_nombre,
                    "pj": int(pj),
                    "media_anotada": round(media_anotada, 3),
                    "media_recibida": round(media_recibida, 3),
                    "indice_ataque_local": round(media_anotada, decimales),
                    "indice_defensa_local": round(media_recibida, decimales),
                    "indice_ataque_visita": round(media_anotada, decimales),
                    "indice_defensa_visita": round(media_recibida, decimales),
                })

    df = pd.DataFrame(filas)
    if not df.empty:
        df.to_csv(ARCHIVO_MATRIZ, sep=";", index=False, encoding="utf-8-sig")
    return df


def _consultar_forma_apisports(league_id: str, season: str, equipo_id: str) -> Dict[str, Any]:
    res = {
        "ultimos_5": [],
        "gf_5": 0.0,
        "gc_5": 0.0,
        "pj_5": 0,
        "dias_descanso": None,
        "es_back_to_back": False,
        "bajas": [],
        "ajuste_atq": 0.0,
        "ajuste_def": 0.0,
    }
    api_key = _obtener_api_sports_key()
    if not api_key:
        return res

    try:
        r = requests.get(
            "https://v1.basketball.api-sports.io/games",
            headers={"x-apisports-key": api_key},
            params={"league": league_id, "season": season, "team": equipo_id},
            timeout=10,
        )
        if r.status_code == 200:
            juegos = r.json().get("response", [])
            finalizados = []
            for j in juegos:
                st = (j.get("status") or {}).get("short", "")
                if st not in ("FT", "AOT"):
                    continue
                teams = j.get("teams", {})
                scores = j.get("scores", {})
                es_home = str(teams.get("home", {}).get("id", "")) == str(equipo_id)
                sc_h = (scores.get("home") or {}).get("total")
                sc_a = (scores.get("away") or {}).get("total")
                if sc_h is None or sc_a is None:
                    continue
                g_pro = float(sc_h if es_home else sc_a)
                g_riv = float(sc_a if es_home else sc_h)
                rival_nom = teams.get("away" if es_home else "home", {}).get("name", "")
                marca = "G" if g_pro > g_riv else "P"
                ts = j.get("timestamp", 0) or 0
                finalizados.append((ts, marca, g_pro, g_riv, rival_nom))

            finalizados.sort(key=lambda x: x[0])
            # Ventana de hasta 10 partidos para suavizar ruido manteniendo compatibilidad con clave *_5
            ult10 = finalizados[-10:]
            ult5_visual = finalizados[-5:]
            res["ultimos_5"] = [f"{m} ({int(gp)}-{int(gr)} vs {rv})" for _, m, gp, gr, rv in ult5_visual]
            res["pj_5"] = len(ult10)
            if ult10:
                res["gf_5"] = round(sum(x[2] for x in ult10) / len(ult10), 3)
                res["gc_5"] = round(sum(x[3] for x in ult10) / len(ult10), 3)
                ultimo_ts = ult10[-1][0]
                if ultimo_ts:
                    dias = (datetime.now(timezone.utc) - datetime.fromtimestamp(ultimo_ts, tz=timezone.utc)).days
                    res["dias_descanso"] = max(0, dias)
                    res["es_back_to_back"] = (dias <= 1)
    except Exception:
        pass

    return res


def _consultar_forma_y_bajas_equipo(deporte_api: str, slug: str, equipo_id: str) -> Dict[str, Any]:
    res = {
        "ultimos_5": [],
        "gf_5": 0.0,
        "gc_5": 0.0,
        "pj_5": 0,
        "dias_descanso": None,
        "es_back_to_back": False,
        "bajas": [],
        "ajuste_atq": 0.0,
        "ajuste_def": 0.0,
    }
    es_basket = (deporte_api == "basketball") or _es_baloncesto(slug)

    try:
        url_sched = f"https://site.api.espn.com/apis/site/v2/sports/{deporte_api}/{slug}/teams/{equipo_id}/schedule"
        r = requests.get(url_sched, headers=HEADERS, timeout=8)
        if r.status_code == 200:
            eventos = r.json().get("events", [])
            finalizados = []
            for ev in eventos:
                comp = (ev.get("competitions") or [{}])[0]
                if not comp.get("status", {}).get("type", {}).get("completed", False):
                    continue
                fecha_str = ev.get("date") or comp.get("date") or ""
                dt_ev = None
                if fecha_str:
                    try:
                        dt_ev = datetime.fromisoformat(fecha_str.replace("Z", "+00:00"))
                    except Exception:
                        dt_ev = None
                competitors = comp.get("competitors", [])
                propio = next((c for c in competitors if str(c.get("id")) == str(equipo_id)), None)
                rival = next((c for c in competitors if str(c.get("id")) != str(equipo_id)), None)
                if propio and rival:
                    g_pro = float(propio.get("score", {}).get("value", 0))
                    g_riv = float(rival.get("score", {}).get("value", 0))
                    marca = "G" if g_pro > g_riv else ("E" if g_pro == g_riv else "P")
                    finalizados.append((dt_ev, marca, g_pro, g_riv, rival.get("team", {}).get("shortDisplayName", "")))

            # Ventana de hasta 10 juegos para reducir ruido estadístico frente a Pinnacle
            ult10 = finalizados[-10:]
            ult5_visual = finalizados[-5:]
            res["ultimos_5"] = [f"{m} ({int(gp)}-{int(gr)} vs {rv})" for _, m, gp, gr, rv in ult5_visual]
            res["pj_5"] = len(ult10)
            if ult10:
                res["gf_5"] = round(sum(x[2] for x in ult10) / len(ult10), 3)
                res["gc_5"] = round(sum(x[3] for x in ult10) / len(ult10), 3)
                ultima_fecha = ult10[-1][0]
                if ultima_fecha:
                    dias = (datetime.now(timezone.utc) - ultima_fecha).days
                    res["dias_descanso"] = max(0, dias)
                    # En NBA/baloncesto jugar con <= 1 día calendario desde el último juego suele ser back-to-back
                    res["es_back_to_back"] = es_basket and (dias <= 1)
    except Exception:
        pass

    try:
        url_team = f"https://site.api.espn.com/apis/site/v2/sports/{deporte_api}/{slug}/teams/{equipo_id}"
        rt = requests.get(url_team, headers=HEADERS, timeout=8)
        if rt.status_code == 200:
            injuries = rt.json().get("team", {}).get("injuries", [])
            for inj in injuries:
                nombre = inj.get("athlete", {}).get("displayName", "Jugador")
                estado = inj.get("status", "Out")
                if str(estado).lower() not in ("out", "doubtful", "questionable"):
                    continue
                pos = inj.get("athlete", {}).get("position", {}).get("abbreviation", "")
                res["bajas"].append(f"{nombre} ({pos} - {estado})")
                if not es_basket:
                    peso = 3.0 if str(estado).lower() == "out" else 1.2
                    res["ajuste_atq"] -= peso
                    res["ajuste_def"] += peso * 0.8
    except Exception:
        pass

    res["ajuste_atq"] = max(-18.0, round(res["ajuste_atq"], 1))
    res["ajuste_def"] = min(18.0, round(res["ajuste_def"], 1))
    return res


def _detectar_contexto_partido_espn(
    deporte_api: str, slug: str, id_loc: str, id_vis: str, eq_loc: str, eq_vis: str
) -> Dict[str, Any]:
    ctx = {
        "tipo_partido": "Liga Regular / Jornada Estándar",
        "es_instancia_decisiva": False,
        "detalle_ronda": "No especificada en calendario próximo",
        "sede": "Estadio / Pabellón Local",
        "titulares_previa": [],
    }
    if deporte_api != "basketball_apisports":
        try:
            url_sb = f"https://site.api.espn.com/apis/v2/sports/{deporte_api}/{slug}/scoreboard"
            rs = requests.get(url_sb, headers=HEADERS, timeout=8)
            if rs.status_code == 200:
                for ev in rs.json().get("events", []):
                    comp = (ev.get("competitions") or [{}])[0]
                    ids = [str(c.get("id")) for c in comp.get("competitors", [])]
                    if str(id_loc) in ids and str(id_vis) in ids:
                        season_type = ev.get("season", {}).get("slug", "")
                        notas = " | ".join([n.get("headline", "") for n in comp.get("notes", []) if n.get("headline")])
                        semana = ev.get("week", {}).get("text", "")
                        sede = comp.get("venue", {}).get("fullName", "Estadio Local")
                        texto_ronda = f"{notas} {semana} {season_type}".strip()
                        ctx["detalle_ronda"] = texto_ronda or ev.get("name", "")
                        ctx["sede"] = sede
                        palabras_clave = (
                            "final", "semifinal", "cuadrangular", "playoff", "eliminat",
                            "knockout", "quarterfinal", "octavos", "cuartos", "vuelta", "ida",
                        )
                        if any(pk in texto_ronda.lower() for pk in palabras_clave):
                            ctx["tipo_partido"] = f"INSTANCIA DECISIVA ({texto_ronda})"
                            ctx["es_instancia_decisiva"] = True
                        else:
                            ctx["tipo_partido"] = f"Fase Regular ({texto_ronda or 'Jornada'})"
                        break
        except Exception:
            pass

    try:
        q = urllib.parse.quote(f'"{eq_loc}" "{eq_vis}" (previa OR alineacion OR bajas OR convocatoria) when:3d')
        url_rss = f"https://news.google.com/rss/search?q={q}&hl=es-419&gl=CO&ceid=CO:es-419"
        rn = requests.get(url_rss, headers=HEADERS, timeout=8)
        if rn.status_code == 200:
            root = ET.fromstring(rn.text)
            for it in root.findall(".//item")[:4]:
                title = (it.findtext("title") or "").strip()
                if title:
                    ctx["titulares_previa"].append(title)
    except Exception:
        pass

    return ctx


def _aplicar_penalizacion_bajas_nba(info_equipo: Dict[str, Any], es_local: bool) -> float:
    """Aplica descuento estructurado por bajas OUT/DOUBTFUL en NBA si no hay ajuste previo."""
    bajas = info_equipo.get("bajas") or []
    if not bajas:
        return 0.0

    pen_pts = 0.0
    for item in bajas:
        txt = str(item).lower()
        if "out" in txt:
            pen_pts += 3.5 if ("alto" in txt or "star" in txt or "questionable" not in txt) else 2.5
        elif "doubtful" in txt:
            pen_pts += 1.5
        elif "questionable" in txt or "day-to-day" in txt:
            pen_pts += 0.5

    pen_pts = min(12.0, pen_pts)
    if pen_pts > 0:
        info_equipo["ajuste_atq"] = max(-18.0, round(float(info_equipo.get("ajuste_atq", 0.0)) - pen_pts, 1))
        info_equipo["penalizacion_bajas_pts"] = round(pen_pts, 1)
    return pen_pts


def obtener_inteligencia_completa_partido(
    competicion: str, equipo_local: str, equipo_visita: str
) -> Dict[str, Any]:
    vacio = {
        "tipo_partido": "Liga Regular / Jornada Estándar",
        "es_instancia_decisiva": False,
        "detalle_ronda": "No especificada",
        "sede": "Estadio / Pabellón Local",
        "titulares_previa": [],
        "local": {"ultimos_5": [], "gf_5": 0.0, "gc_5": 0.0, "pj_5": 0, "dias_descanso": None, "es_back_to_back": False, "bajas": [], "ajuste_atq": 0.0, "ajuste_def": 0.0},
        "visita": {"ultimos_5": [], "gf_5": 0.0, "gc_5": 0.0, "pj_5": 0, "dias_descanso": None, "es_back_to_back": False, "bajas": [], "ajuste_atq": 0.0, "ajuste_def": 0.0},
        "ajuste_ataque_local": 0.0,
        "ajuste_defensa_local": 0.0,
        "ajuste_ataque_visita": 0.0,
        "ajuste_defensa_visita": 0.0,
        "penalizacion_bajas_local_pts": 0.0,
        "penalizacion_bajas_visita_pts": 0.0,
    }
    if not ARCHIVO_MATRIZ.exists():
        return vacio

    es_basket = _es_baloncesto(competicion)
    deporte_api, slug = LIGAS_SOPORTADAS.get(competicion, ("soccer", "col.1"))
    df = pd.read_csv(ARCHIVO_MATRIZ, sep=";", encoding="utf-8-sig")
    df_liga = df[df["competicion"] == competicion]

    df_loc = df_liga[df_liga["equipo"] == equipo_local]
    df_vis = df_liga[df_liga["equipo"] == equipo_visita]
    if df_loc.empty or df_vis.empty:
        return vacio

    fila_loc = df_loc.iloc[0]
    fila_vis = df_vis.iloc[0]
    id_loc = str(fila_loc["equipo_id"])
    id_vis = str(fila_vis["equipo_id"])

    if deporte_api == "basketball_apisports":
        partes = str(fila_loc.get("slug_espn", f"apisports:{slug}:{dt.date.today().year}")).split(":")
        season = partes[2] if len(partes) >= 3 else str(dt.date.today().year)
        info_loc = _consultar_forma_apisports(slug, season, id_loc)
        info_vis = _consultar_forma_apisports(slug, season, id_vis)
    else:
        info_loc = _consultar_forma_y_bajas_equipo(deporte_api, slug, id_loc)
        info_vis = _consultar_forma_y_bajas_equipo(deporte_api, slug, id_vis)

    contexto = _detectar_contexto_partido_espn(deporte_api, slug, id_loc, id_vis, equipo_local, equipo_visita)

    try:
        noticias_of = obtener_noticias_previas(equipo_local, equipo_visita, competicion)
        if noticias_of:
            contexto["titulares_previa"] = list(dict.fromkeys(noticias_of + contexto.get("titulares_previa", [])))[:6]
    except Exception:
        pass

    try:
        _enriquecer_con_fuentes_oficiales(competicion, equipo_local, equipo_visita, info_loc, info_vis, contexto)
    except Exception:
        pass

    aj_atq_loc = info_loc["ajuste_atq"]
    aj_def_loc = info_loc["ajuste_def"]
    aj_atq_vis = info_vis["ajuste_atq"]
    aj_def_vis = info_vis["ajuste_def"]

    # Peso suavizado de forma reciente (ventana hasta 10 juegos, tope ±8.0) escalado por muestra
    if info_loc["pj_5"] >= 3 and float(fila_loc["media_anotada"]) > 0:
        peso_muestra_l = min(1.0, info_loc["pj_5"] / 10.0)
        ratio_atq_l = (info_loc["gf_5"] / float(fila_loc["media_anotada"])) - 1.0
        ratio_def_l = (info_loc["gc_5"] / max(float(fila_loc["media_recibida"]), 0.4)) - 1.0
        aj_atq_loc += max(-8.0, min(8.0, ratio_atq_l * 35.0 * peso_muestra_l))
        aj_def_loc += max(-8.0, min(8.0, ratio_def_l * 35.0 * peso_muestra_l))

    if info_vis["pj_5"] >= 3 and float(fila_vis["media_anotada"]) > 0:
        peso_muestra_v = min(1.0, info_vis["pj_5"] / 10.0)
        ratio_atq_v = (info_vis["gf_5"] / float(fila_vis["media_anotada"])) - 1.0
        ratio_def_v = (info_vis["gc_5"] / max(float(fila_vis["media_recibida"]), 0.4)) - 1.0
        aj_atq_vis += max(-8.0, min(8.0, ratio_atq_v * 35.0 * peso_muestra_v))
        aj_def_vis += max(-8.0, min(8.0, ratio_def_v * 35.0 * peso_muestra_v))

    # Ajuste por fatiga (Back-to-Back) en baloncesto
    if es_basket:
        if info_loc.get("es_back_to_back"):
            aj_atq_loc -= 2.5
            aj_def_loc += 1.5
            contexto["titulares_previa"].insert(0, f"[Fatiga Calendario] {equipo_local} juega en Back-to-Back (sin descanso).")
        if info_vis.get("es_back_to_back"):
            aj_atq_vis -= 2.5
            aj_def_vis += 1.5
            contexto["titulares_previa"].insert(0, f"[Fatiga Calendario] {equipo_visita} juega en Back-to-Back (sin descanso).")

    if contexto["es_instancia_decisiva"]:
        aj_atq_loc -= 6.0
        aj_atq_vis -= 6.0

    pen_bajas_loc = 0.0
    pen_bajas_vis = 0.0
    if es_basket:
        pen_bajas_loc = _aplicar_penalizacion_bajas_nba(info_loc, es_local=True)
        pen_bajas_vis = _aplicar_penalizacion_bajas_nba(info_vis, es_local=False)
        aj_atq_loc = round(aj_atq_loc - pen_bajas_loc, 1)
        aj_atq_vis = round(aj_atq_vis - pen_bajas_vis, 1)

    return {
        "tipo_partido": contexto["tipo_partido"],
        "es_instancia_decisiva": contexto["es_instancia_decisiva"],
        "detalle_ronda": contexto["detalle_ronda"],
        "sede": contexto["sede"],
        "titulares_previa": contexto["titulares_previa"],
        "local": info_loc,
        "visita": info_vis,
        "ajuste_ataque_local": round(aj_atq_loc, 1),
        "ajuste_defensa_local": round(aj_def_loc, 1),
        "ajuste_ataque_visita": round(aj_atq_vis, 1),
        "ajuste_defensa_visita": round(aj_def_vis, 1),
        "penalizacion_bajas_local_pts": round(pen_bajas_loc, 1),
        "penalizacion_bajas_visita_pts": round(pen_bajas_vis, 1),
    }


def obtener_noticias_previas(equipo_local: str, equipo_visita: str, competicion: str = "") -> list:
    medios_oficiales = (
        "(site:espn.com.co OR site:espn.com OR site:winsports.co OR "
        "site:colombia.as.com OR site:as.com OR site:antena2.com OR "
        "site:caracol.com.co OR site:marca.com OR site:bbc.com OR site:skysports.com)"
    )
    consulta = f'"{equipo_local}" "{equipo_visita}" {medios_oficiales} when:2d'
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(consulta)}&hl=es-419&gl=CO&ceid=CO:es-419"

    titulares_limpios = []
    ahora = datetime.now(timezone.utc)
    tok_l = _norm_txt(equipo_local).split()
    tok_v = _norm_txt(equipo_visita).split()
    clave_l = tok_l[-1] if tok_l else ""
    clave_v = tok_v[-1] if tok_v else ""

    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return []

        root = ET.fromstring(r.content)
        for item in root.findall(".//item"):
            titulo = (item.findtext("title") or "").strip()
            pub_date_str = (item.findtext("pubDate") or "").strip()
            desc_raw = (item.findtext("description") or "").strip()
            fuente = (item.findtext("source") or "").strip()

            if pub_date_str:
                try:
                    dt_pub = parsedate_to_datetime(pub_date_str)
                    if (ahora - dt_pub) > timedelta(hours=40):
                        continue
                except Exception:
                    pass

            t_norm = _norm_txt(titulo)
            if (clave_l and clave_l in t_norm) or (clave_v and clave_v in t_norm):
                desc_limpia = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", desc_raw)).strip()
                extracto = f" — {desc_limpia[:160]}..." if len(desc_limpia) > 30 else ""
                entrada = f"[{fuente or 'Prensa Oficial'}] {titulo}{extracto}"
                if entrada not in titulares_limpios:
                    titulares_limpios.append(entrada)
                if len(titulares_limpios) >= 5:
                    break
    except Exception:
        pass

    return titulares_limpios


def _norm_txt(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", s)


def _tokens_nombre_jugador(item_o_nombre: str) -> List[str]:
    nombre_raw = str(item_o_nombre or "").split("(")[0].split(" - ")[0].strip()
    return [t for t in _norm_txt(nombre_raw).split() if len(t) >= 2]


def _cubre_bajas_espn(lista_espn: List[str], lista_ia: List[str]) -> bool:
    if not lista_espn:
        return True
    if not lista_ia:
        return False

    tokens_espn = [_tokens_nombre_jugador(x) for x in lista_espn]
    tokens_ia = [_tokens_nombre_jugador(x) for x in lista_ia]

    for tks_esp in tokens_espn:
        if not tks_esp:
            continue
        req = 1 if len(tks_esp) == 1 else 2
        if not any(len(set(tks_esp) & set(tks_ia)) >= req for tks_ia in tokens_ia if tks_ia):
            return False

    for tks_ia in tokens_ia:
        if not tks_ia:
            continue
        req = 1 if len(tks_ia) == 1 else 2
        if not any(len(set(tks_ia) & set(tks_esp)) >= req for tks_esp in tokens_espn if tks_esp):
            return False

    return True


def _extraer_json_objeto(texto: str) -> Dict[str, Any] | None:
    limpio = re.sub(r"```(?:json)?|```", "", texto or "", flags=re.IGNORECASE).strip()
    inicio = limpio.find("{")
    if inicio == -1:
        return None
    profundidad = 0
    for idx in range(inicio, len(limpio)):
        ch = limpio[idx]
        if ch == "{":
            profundidad += 1
        elif ch == "}":
            profundidad -= 1
            if profundidad == 0:
                try:
                    return json.loads(limpio[inicio : idx + 1])
                except Exception:
                    return None
    return None


def _enriquecer_con_fuentes_oficiales(competicion, equipo_local, equipo_visita, info_loc, info_vis, contexto):
    es_basket = _es_baloncesto(competicion)
    ya_tenia_loc = bool(info_loc.get("bajas"))
    ya_tenia_vis = bool(info_vis.get("bajas"))

    def _set_bajas(
        bl,
        bv,
        res="",
        reemplazar_loc: bool = False,
        reemplazar_vis: bool = False,
        aplicar_pen_futbol_loc: bool = False,
        aplicar_pen_futbol_vis: bool = False,
    ):
        if bl and (reemplazar_loc or not info_loc.get("bajas")):
            info_loc["bajas"] = bl
            if not es_basket and aplicar_pen_futbol_loc:
                pen_l = min(14.0, len(bl) * 2.5)
                info_loc["ajuste_atq"] = max(-18.0, round(info_loc.get("ajuste_atq", 0.0) - pen_l, 1))
                info_loc["ajuste_def"] = min(18.0, round(info_loc.get("ajuste_def", 0.0) + pen_l * 0.8, 1))
        if bv and (reemplazar_vis or not info_vis.get("bajas")):
            info_vis["bajas"] = bv
            if not es_basket and aplicar_pen_futbol_vis:
                pen_v = min(14.0, len(bv) * 2.5)
                info_vis["ajuste_atq"] = max(-18.0, round(info_vis.get("ajuste_atq", 0.0) - pen_v, 1))
                info_vis["ajuste_def"] = min(18.0, round(info_vis.get("ajuste_def", 0.0) + pen_v * 0.8, 1))
        if res:
            contexto.setdefault("titulares_previa", []).insert(0, f"[Parte Oficial Verificado] {res}")

    bajas_espn_loc, bajas_espn_vis = [], []
    if "nba" in competicion.lower():
        try:
            ri = requests.get(
                "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
                timeout=10,
            ).json()
            lt = [t for t in _norm_txt(equipo_local).split() if len(t) > 3]
            vt = [t for t in _norm_txt(equipo_visita).split() if len(t) > 3]
            for tb in ri.get("injuries", []):
                tn = _norm_txt(tb.get("displayName", ""))
                el = any(re.search(rf"\b{re.escape(x)}\b", tn) for x in lt)
                ev = any(re.search(rf"\b{re.escape(x)}\b", tn) for x in vt)
                if not (el or ev):
                    continue
                for ij in tb.get("injuries", []):
                    st = str(ij.get("status", "")).strip()
                    if st.lower() not in ("out", "doubtful", "questionable"):
                        continue
                    et = f"{ij.get('athlete', {}).get('displayName', 'Jugador')} ({st})"
                    (bajas_espn_loc if el else bajas_espn_vis).append(et)
        except Exception:
            pass

    gk = _obtener_gemini_key()
    if gk:
        mods = _obtener_modelos_gemini(gk)
        if bajas_espn_loc or bajas_espn_vis:
            pr = (
                f"Partido NBA: {equipo_local} vs {equipo_visita}. "
                f"Clasifica el impacto y perfil tactico de estas bajas oficiales de ESPN:\n"
                f"- {equipo_local}: {', '.join(bajas_espn_loc) or 'Sin bajas'}\n"
                f"- {equipo_visita}: {', '.join(bajas_espn_vis) or 'Sin bajas'}\n\n"
                "Responde SOLO JSON con claves bajas_local, bajas_visita y resumen_oficial. "
                "Cada elemento en bajas_local y bajas_visita debe tener el formato exacto: "
                "'Nombre - ESTADO (impacto, perfil)' donde ESTADO es OUT, DOUBTFUL o QUESTIONABLE, "
                "impacto es alto/medio/bajo (usa 'alto' para estrellas/titulares clave), "
                "y perfil es ofensivo/defensivo/mixto."
            )
            payload_base = {"contents": [{"parts": [{"text": pr}]}]}
        else:
            pr = (
                f"Fecha {dt.date.today()}. {equipo_local} vs {equipo_visita} ({competicion}). "
                "Busca injury report o bajas oficiales hoy y responde SOLO JSON con claves "
                "bajas_local, bajas_visita y resumen_oficial. "
                "Cada elemento en bajas_local y bajas_visita debe ser un string con formato exacto: "
                "'Nombre - ESTADO (impacto, perfil)' donde ESTADO es OUT, DOUBTFUL o QUESTIONABLE, "
                "impacto es alto/medio/bajo segun importancia en rotacion, "
                "y perfil es ofensivo/defensivo/mixto."
            )
            payload_base = {"contents": [{"parts": [{"text": pr}]}], "tools": [{"google_search": {}}]}

        for md in mods[:4]:
            try:
                rp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{md}:generateContent",
                    params={"key": gk},
                    json=payload_base,
                    timeout=20,
                )
                if rp.status_code == 200:
                    rw = "".join(
                        x.get("text", "")
                        for x in rp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    )
                    d = _extraer_json_objeto(rw)
                    if d:
                        bl_ia = [str(x) for x in d.get("bajas_local", []) if x]
                        bv_ia = [str(x) for x in d.get("bajas_visita", []) if x]

                        cubre_loc = (not es_basket) or _cubre_bajas_espn(bajas_espn_loc, bl_ia)
                        cubre_vis = (not es_basket) or _cubre_bajas_espn(bajas_espn_vis, bv_ia)

                        bl_ok = bl_ia if cubre_loc else bajas_espn_loc
                        bv_ok = bv_ia if cubre_vis else bajas_espn_vis

                        pen_loc = (not es_basket) and (not ya_tenia_loc) and bool(bl_ok)
                        pen_vis = (not es_basket) and (not ya_tenia_vis) and bool(bv_ok)

                        _set_bajas(
                            bl_ok,
                            bv_ok,
                            str(d.get("resumen_oficial", "")),
                            reemplazar_loc=es_basket and cubre_loc,
                            reemplazar_vis=es_basket and cubre_vis,
                            aplicar_pen_futbol_loc=pen_loc,
                            aplicar_pen_futbol_vis=pen_vis,
                        )
                        return
            except Exception:
                continue

    if bajas_espn_loc or bajas_espn_vis:
        _set_bajas(
            bajas_espn_loc,
            bajas_espn_vis,
            f"{equipo_local}: {', '.join(bajas_espn_loc) or 'Sin bajas'} | {equipo_visita}: {', '.join(bajas_espn_vis) or 'Sin bajas'}",
            reemplazar_loc=es_basket,
            reemplazar_vis=es_basket,
            aplicar_pen_futbol_loc=False,
            aplicar_pen_futbol_vis=False,
        )


def _probabilidades_sin_vig(cuota_a: float, cuota_b: float) -> Dict[str, float] | None:
    """Elimina el margen (vig) de una pareja de cuotas decimales."""
    if cuota_a <= 1.0 or cuota_b <= 1.0:
        return None
    p_a_raw = 1.0 / cuota_a
    p_b_raw = 1.0 / cuota_b
    suma = p_a_raw + p_b_raw
    if suma <= 0:
        return None
    return {
        "prob_a": round(p_a_raw / suma, 4),
        "prob_b": round(p_b_raw / suma, 4),
        "vig": round(suma - 1.0, 4),
    }


def _media_implicita(linea: float, prob_sin_vig_over_o_home: float, sigma: float = 12.0) -> float:
    """Estima la media implícita de mercado a partir de la línea y la probabilidad sin vig."""
    p = min(max(float(prob_sin_vig_over_o_home), 0.01), 0.99)
    return float(linea) + float(sigma) * NormalDist().inv_cdf(p)


def _obtener_sigmas_por_liga(competicion: str) -> Dict[str, float]:
    """Devuelve desviaciones estándar aproximadas de total y margen por liga."""
    c = str(competicion or "").lower()
    if "euroliga" in c or "euroleague" in c or "acb" in c:
        return {"sigma_total": 10.5, "sigma_margen": 10.0}
    # Default NBA / baloncesto general
    return {"sigma_total": 12.0, "sigma_margen": 12.0}


def _token_equipo_odds(nombre: str) -> str:
    partes = [p for p in _norm_txt(nombre).split() if p]
    return partes[-1] if partes else ""


def obtener_consenso_pinnacle_odds_api(
    competicion: str,
    equipo_local: str,
    equipo_visita: str,
    ttl_segundos: int = 600,
    ttl_negativo_segundos: int = 120,
) -> Dict[str, Any]:
    """
    Consulta The Odds API para NBA / Euroliga y extrae la línea de consenso de
    Pinnacle (home_away, over_under y handicap con prob. sin vig) usando la
    misma estructura que espera calcular_proyeccion_equilibrada_sombra.
    """
    k = _obtener_the_odds_api_key()
    if not k:
        return {"ok": False, "motivo": "sin_THE_ODDS_API_KEY"}

    comp = str(competicion or "").lower()
    if "nba" in comp:
        sport_key = "basketball_nba"
    elif "euro" in comp:
        sport_key = "basketball_euroleague"
    else:
        return {"ok": False, "motivo": f"liga_no_soportada:{competicion}"}

    ahora = time.time()
    cached = _CACHE_ODDS_API_DEPORTE.get(sport_key)
    eventos: List[Dict[str, Any]] = []
    if cached:
        ttl_activo = ttl_segundos if cached.get("ok") else ttl_negativo_segundos
        if (ahora - cached.get("_ts", 0.0)) < ttl_activo:
            eventos = cached.get("eventos", [])
        else:
            cached = None

    if not cached:
        try:
            r = requests.get(
                f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds",
                params={
                    "apiKey": k,
                    "regions": "eu,us",
                    "markets": "h2h,spreads,totals",
                    "bookmakers": "pinnacle",
                },
                timeout=12,
            )
            if r.status_code != 200:
                _CACHE_ODDS_API_DEPORTE[sport_key] = {"_ts": ahora, "ok": False, "eventos": []}
                return {"ok": False, "motivo": f"http_{r.status_code}"}
            data = r.json()
            eventos = data if isinstance(data, list) else []
            _CACHE_ODDS_API_DEPORTE[sport_key] = {"_ts": ahora, "ok": True, "eventos": eventos}
        except Exception as e:
            _CACHE_ODDS_API_DEPORTE[sport_key] = {"_ts": ahora, "ok": False, "eventos": []}
            return {"ok": False, "motivo": str(e)}

    tok_loc = _token_equipo_odds(equipo_local)
    tok_vis = _token_equipo_odds(equipo_visita)
    if not tok_loc or not tok_vis:
        return {"ok": False, "motivo": "equipos_invalidos"}

    evento_match = None
    for ev in eventos:
        h_tok = _token_equipo_odds(ev.get("home_team", ""))
        a_tok = _token_equipo_odds(ev.get("away_team", ""))
        if {tok_loc, tok_vis} == {h_tok, a_tok}:
            evento_match = ev
            break

    if not evento_match:
        return {"ok": False, "motivo": "partido_no_encontrado_en_odds_api"}

    bookmakers = evento_match.get("bookmakers") or []
    casa = next((b for b in bookmakers if str(b.get("key", "")).lower() == "pinnacle"), None)
    if not casa:
        return {"ok": False, "motivo": "sin_cuotas_pinnacle"}

    home_away = None
    over_under = None
    handicap = None

    for mkt in casa.get("markets") or []:
        mkey = mkt.get("key")
        outcomes = mkt.get("outcomes") or []
        if mkey == "h2h" and len(outcomes) == 2:
            out_h = next((o for o in outcomes if _token_equipo_odds(o.get("name", "")) == tok_loc), None)
            out_a = next((o for o in outcomes if _token_equipo_odds(o.get("name", "")) == tok_vis), None)
            if out_h and out_a:
                ch, ca = float(out_h["price"]), float(out_a["price"])
                sv = _probabilidades_sin_vig(ch, ca)
                home_away = {
                    "home": ch,
                    "away": ca,
                    "prob_sin_vig_home": sv["prob_a"] if sv else None,
                    "prob_sin_vig_away": sv["prob_b"] if sv else None,
                    "vig": sv["vig"] if sv else None,
                }
        elif mkey == "totals" and len(outcomes) == 2:
            out_ov = next((o for o in outcomes if str(o.get("name", "")).lower() == "over"), None)
            out_un = next((o for o in outcomes if str(o.get("name", "")).lower() == "under"), None)
            if out_ov and out_un and out_ov.get("point") is not None:
                ov, un = float(out_ov["price"]), float(out_un["price"])
                sv = _probabilidades_sin_vig(ov, un)
                if sv:
                    over_under = {
                        "linea": float(out_ov["point"]),
                        "over": ov,
                        "under": un,
                        "prob_sin_vig_over": sv["prob_a"],
                        "prob_sin_vig_under": sv["prob_b"],
                        "vig": sv["vig"],
                    }
        elif mkey == "spreads" and len(outcomes) == 2:
            out_h = next((o for o in outcomes if _token_equipo_odds(o.get("name", "")) == tok_loc), None)
            out_a = next((o for o in outcomes if _token_equipo_odds(o.get("name", "")) == tok_vis), None)
            if out_h and out_a and out_h.get("point") is not None:
                ch, ca = float(out_h["price"]), float(out_a["price"])
                sv = _probabilidades_sin_vig(ch, ca)
                if sv:
                    handicap = {
                        "linea_home": float(out_h["point"]),
                        "home": ch,
                        "away": ca,
                        "prob_sin_vig_home": sv["prob_a"],
                        "prob_sin_vig_away": sv["prob_b"],
                        "vig": sv["vig"],
                    }

    if not over_under and not handicap:
        return {"ok": False, "motivo": "sin_mercados_ou_ni_ah", "fuente": "Pinnacle"}

    return {
        "ok": True,
        "game_id": str(evento_match.get("id", "")),
        "fuente": "Pinnacle (The Odds API)",
        "es_fallback_bet365": False,
        "timestamp_captura": datetime.now(timezone.utc).isoformat(),
        "home_away": home_away,
        "over_under": over_under,
        "handicap": handicap,
    }


def obtener_consenso_pinnacle(
    game_id: int | str,
    ttl_segundos: int = 600,
    ttl_negativo_segundos: int = 120,
) -> Dict[str, Any]:
    """
    Consulta /odds en API-Sports y extrae la línea de consenso más equilibrada
    de Pinnacle (con Bet365 como respaldo) usando claves numéricas y prob. sin vig.
    """
    k = _obtener_api_sports_key()
    gid = str(game_id or "").strip()
    if not k or not gid:
        return {"ok": False, "motivo": "sin_key_o_game_id"}

    ahora = time.time()
    cached = _CACHE_CONSENSO_PINNACLE.get(gid)
    if cached:
        ttl_activo = ttl_segundos if cached["data"].get("ok") else ttl_negativo_segundos
        if (ahora - cached.get("_ts", 0.0)) < ttl_activo:
            return copy.deepcopy(cached["data"])

    def _guardar_cache(payload: Dict[str, Any]) -> Dict[str, Any]:
        _CACHE_CONSENSO_PINNACLE[gid] = {"_ts": ahora, "data": payload}
        return copy.deepcopy(payload)

    try:
        r = requests.get(
            "https://v1.basketball.api-sports.io/odds",
            params={"game": gid},
            headers={"x-apisports-key": k},
            timeout=10,
        )
        if r.status_code != 200:
            return _guardar_cache({"ok": False, "motivo": f"http_{r.status_code}"})

        data = r.json()
        resp = data.get("response") or []
        if not resp:
            return _guardar_cache({"ok": False, "motivo": "sin_cuotas"})

        bookmakers = resp[0].get("bookmakers") or []
        casa = next(
            (b for b in bookmakers if str(b.get("name", "")).strip().lower() == "pinnacle"),
            None,
        )
        fuente = "Pinnacle"
        es_fallback_bet365 = False
        if not casa:
            casa = next(
                (b for b in bookmakers if str(b.get("name", "")).strip().lower() == "bet365"),
                None,
            )
            fuente = "Bet365"
            es_fallback_bet365 = True
        if not casa:
            return _guardar_cache({"ok": False, "motivo": "sin_pinnacle_ni_bet365"})

        bets = casa.get("bets") or []

        def _home_away(lista_bets: List[Dict[str, Any]]) -> Dict[str, Any] | None:
            ha = next((b for b in lista_bets if str(b.get("name", "")).strip().lower() == "home/away"), None)
            if not ha:
                return None
            out: Dict[str, float] = {}
            for v in ha.get("values") or []:
                lbl = str(v.get("value", "")).strip().lower()
                try:
                    odd = float(v.get("odd", 0) or 0)
                except (ValueError, TypeError):
                    continue
                if lbl == "home":
                    out["home"] = odd
                elif lbl == "away":
                    out["away"] = odd
            if "home" in out and "away" in out:
                sv = _probabilidades_sin_vig(out["home"], out["away"])
                return {
                    "home": out["home"],
                    "away": out["away"],
                    "prob_sin_vig_home": sv["prob_a"] if sv else None,
                    "prob_sin_vig_away": sv["prob_b"] if sv else None,
                    "vig": sv["vig"] if sv else None,
                }
            return None

        def _mejor_linea_ou(lista_bets: List[Dict[str, Any]]) -> Dict[str, Any] | None:
            ou = next((b for b in lista_bets if str(b.get("name", "")).strip().lower() == "over/under"), None)
            if not ou:
                return None
            pares: Dict[float, Dict[str, float]] = {}
            for v in ou.get("values") or []:
                lbl = str(v.get("value", "")).strip()
                try:
                    odd = float(v.get("odd", 0) or 0)
                except (ValueError, TypeError):
                    continue
                if lbl.startswith("Over "):
                    try:
                        linea_num = float(lbl.replace("Over ", "", 1).strip())
                        pares.setdefault(linea_num, {})["over"] = odd
                    except ValueError:
                        continue
                elif lbl.startswith("Under "):
                    try:
                        linea_num = float(lbl.replace("Under ", "", 1).strip())
                        pares.setdefault(linea_num, {})["under"] = odd
                    except ValueError:
                        continue
            candidatos = []
            for linea_val, p in pares.items():
                if "over" in p and "under" in p:
                    sv = _probabilidades_sin_vig(p["over"], p["under"])
                    if not sv:
                        continue
                    es_media = abs((linea_val % 1) - 0.5) < 0.01
                    criterio = abs(sv["prob_a"] - 0.5) + (0.0 if es_media else 0.03)
                    candidatos.append((criterio, linea_val, p["over"], p["under"], sv))
            if not candidatos:
                return None
            _, linea_val, ov, un, sv = min(candidatos, key=lambda x: x[0])
            return {
                "linea": linea_val,
                "over": ov,
                "under": un,
                "prob_sin_vig_over": sv["prob_a"],
                "prob_sin_vig_under": sv["prob_b"],
                "vig": sv["vig"],
            }

        def _mejor_linea_ah(lista_bets: List[Dict[str, Any]]) -> Dict[str, Any] | None:
            ah = next((b for b in lista_bets if str(b.get("name", "")).strip().lower() == "asian handicap"), None)
            if not ah:
                return None
            pares: Dict[float, Dict[str, float]] = {}
            for v in ah.get("values") or []:
                lbl = str(v.get("value", "")).strip()
                try:
                    odd = float(v.get("odd", 0) or 0)
                except (ValueError, TypeError):
                    continue
                if lbl.startswith("Home "):
                    try:
                        h = float(lbl.replace("Home ", "", 1).strip())
                        h = 0.0 if h == 0.0 else h
                        pares.setdefault(h, {})["home"] = odd
                    except ValueError:
                        continue
                elif lbl.startswith("Away "):
                    try:
                        a = float(lbl.replace("Away ", "", 1).strip())
                        h = -a
                        h = 0.0 if h == 0.0 else h
                        pares.setdefault(h, {})["away"] = odd
                    except ValueError:
                        continue
            candidatos = []
            for linea_h, p in pares.items():
                if "home" in p and "away" in p:
                    sv = _probabilidades_sin_vig(p["home"], p["away"])
                    if not sv:
                        continue
                    es_media = abs((abs(linea_h) % 1) - 0.5) < 0.01
                    criterio = abs(sv["prob_a"] - 0.5) + (0.0 if es_media else 0.03)
                    candidatos.append((criterio, linea_h, p["home"], p["away"], sv))
            if not candidatos:
                return None
            _, linea_h, hm, aw, sv = min(candidatos, key=lambda x: x[0])
            return {
                "linea_home": linea_h,
                "home": hm,
                "away": aw,
                "prob_sin_vig_home": sv["prob_a"],
                "prob_sin_vig_away": sv["prob_b"],
                "vig": sv["vig"],
            }

        home_away = _home_away(bets)
        over_under = _mejor_linea_ou(bets)
        handicap = _mejor_linea_ah(bets)

        if not over_under and not handicap:
            return _guardar_cache({"ok": False, "motivo": "sin_mercados_ou_ni_ah", "fuente": fuente})

        resultado = {
            "ok": True,
            "game_id": gid,
            "fuente": fuente,
            "es_fallback_bet365": es_fallback_bet365,
            "timestamp_captura": datetime.now(timezone.utc).isoformat(),
            "home_away": home_away,
            "over_under": over_under,
            "handicap": handicap,
        }
        return _guardar_cache(resultado)
    except Exception as e:
        return _guardar_cache({"ok": False, "motivo": str(e)})


def calcular_proyeccion_equilibrada_sombra(
    axiom_local: float,
    axiom_visita: float,
    consenso_pinnacle: Dict[str, Any] | None,
    competicion: str = "EE.UU. - NBA",
    w_total: float = 0.25,
    tope_total: float = 3.0,
    zona_muerta_total: float = 1.5,
    alerta_extrema_total: float = 8.0,
    w_margen: float = 0.18,
    tope_margen: float = 2.0,
    zona_muerta_margen: float = 1.0,
    alerta_extrema_margen: float = 6.0,
) -> Dict[str, Any]:
    """
    Calcula la proyección equilibrada v2.5 en MODO SOMBRA usando la media implícita
    de mercado (línea + sigma * inv_cdf(prob_sin_vig)), zona muerta, tope máximo,
    alerta por divergencia extrema y reconstrucción coherente de Local/Visita.
    """
    axiom_total = round(float(axiom_local) + float(axiom_visita), 2)
    axiom_margen_local = round(float(axiom_local) - float(axiom_visita), 2)
    sigmas = _obtener_sigmas_por_liga(competicion)
    sigma_total = sigmas["sigma_total"]
    sigma_margen = sigmas["sigma_margen"]

    salida: Dict[str, Any] = {
        "ok": False,
        "fuente": None,
        "es_fallback_bet365": False,
        "timestamp_captura": None,
        "competicion": competicion,
        "sigma_total": sigma_total,
        "sigma_margen": sigma_margen,
        "axiom_total": axiom_total,
        "axiom_margen_local": axiom_margen_local,
        "pinnacle_linea_total": None,
        "mercado_media_total_estimada": None,
        "pinnacle_linea_margen_local": None,
        "mercado_media_margen_estimada": None,
        "delta_total": None,
        "delta_margen": None,
        "w_total_aplicado": 0.0,
        "ajuste_total": 0.0,
        "estado_total": "SIN_DATO_PINNACLE",
        "w_margen_aplicado": 0.0,
        "ajuste_margen": 0.0,
        "estado_margen": "SIN_DATO_PINNACLE",
        "equilibrada_total": axiom_total,
        "equilibrada_margen_local": axiom_margen_local,
        "equilibrada_local": round(float(axiom_local), 2),
        "equilibrada_visita": round(float(axiom_visita), 2),
        "alerta_auditoria": False,
    }

    if not consenso_pinnacle or not consenso_pinnacle.get("ok"):
        return salida

    salida["ok"] = True
    salida["fuente"] = consenso_pinnacle.get("fuente")
    salida["es_fallback_bet365"] = bool(consenso_pinnacle.get("es_fallback_bet365", False))
    salida["timestamp_captura"] = consenso_pinnacle.get("timestamp_captura")

    # 1) Total (Over/Under) contra media implícita sin vig
    ou = consenso_pinnacle.get("over_under")
    if ou and ou.get("linea") is not None:
        linea_total = float(ou["linea"])
        prob_over = float(ou.get("prob_sin_vig_over") or 0.5)
        media_total = round(_media_implicita(linea_total, prob_over, sigma_total), 2)
        delta_t = round(axiom_total - media_total, 2)

        salida["pinnacle_linea_total"] = linea_total
        salida["mercado_media_total_estimada"] = media_total
        salida["delta_total"] = delta_t

        if abs(delta_t) <= zona_muerta_total:
            salida["estado_total"] = "ZONA_MUERTA"
        elif abs(delta_t) > alerta_extrema_total:
            salida["estado_total"] = "ALERTA_DIVERGENCIA_EXTREMA"
            salida["alerta_auditoria"] = True
        else:
            raw_aj = w_total * (media_total - axiom_total)
            aj_t = round(max(-tope_total, min(tope_total, raw_aj)), 2)
            salida["w_total_aplicado"] = w_total
            salida["ajuste_total"] = aj_t
            salida["estado_total"] = "AJUSTE_SUAVE"
            salida["equilibrada_total"] = round(axiom_total + aj_t, 2)

    # 2) Margen / Hándicap contra media implícita sin vig
    ah = consenso_pinnacle.get("handicap")
    if ah and ah.get("linea_home") is not None:
        linea_home = float(ah["linea_home"])
        prob_home = float(ah.get("prob_sin_vig_home") or 0.5)
        linea_margen_local = round(-linea_home, 2)
        media_margen = round(_media_implicita(linea_margen_local, prob_home, sigma_margen), 2)
        delta_m = round(axiom_margen_local - media_margen, 2)

        salida["pinnacle_linea_margen_local"] = linea_margen_local
        salida["mercado_media_margen_estimada"] = media_margen
        salida["delta_margen"] = delta_m

        if abs(delta_m) <= zona_muerta_margen:
            salida["estado_margen"] = "ZONA_MUERTA"
        elif abs(delta_m) > alerta_extrema_margen:
            salida["estado_margen"] = "ALERTA_DIVERGENCIA_EXTREMA"
            salida["alerta_auditoria"] = True
        else:
            raw_aj_m = w_margen * (media_margen - axiom_margen_local)
            aj_m = round(max(-tope_margen, min(tope_margen, raw_aj_m)), 2)
            salida["w_margen_aplicado"] = w_margen
            salida["ajuste_margen"] = aj_m
            salida["estado_margen"] = "AJUSTE_SUAVE"
            salida["equilibrada_margen_local"] = round(axiom_margen_local + aj_m, 2)

    # 3) Reconstrucción coherente Local/Visita
    eq_tot = salida["equilibrada_total"]
    eq_mar = salida["equilibrada_margen_local"]
    salida["equilibrada_local"] = round((eq_tot + eq_mar) / 2.0, 2)
    salida["equilibrada_visita"] = round((eq_tot - eq_mar) / 2.0, 2)

    return salida