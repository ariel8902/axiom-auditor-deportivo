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

                    media_anotada = (pf_total / pj) if pf_total > 0 else 82.0
                    media_recibida = (pa_total / pj) if pa_total > 0 else 82.0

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
                        media_anotada = avg_pf
                    elif gf > 250:
                        media_anotada = gf / pj
                    elif gf > 70:
                        media_anotada = gf
                    else:
                        media_anotada = 112.0

                    if avg_pa > 70:
                        media_recibida = avg_pa
                    elif gc > 250:
                        media_recibida = gc / pj
                    elif gc > 70:
                        media_recibida = gc
                    else:
                        media_recibida = 112.0
                else:
                    media_anotada = gf / pj if gf > 0 else 1.35
                    media_recibida = gc / pj if gc > 0 else 1.35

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
                finalizados.append((j.get("timestamp", 0), marca, g_pro, g_riv, rival_nom))

            finalizados.sort(key=lambda x: x[0])
            ult5 = finalizados[-5:]
            res["ultimos_5"] = [f"{m} ({int(gp)}-{int(gr)} vs {rv})" for _, m, gp, gr, rv in ult5]
            res["pj_5"] = len(ult5)
            if ult5:
                res["gf_5"] = round(sum(x[2] for x in ult5) / len(ult5), 3)
                res["gc_5"] = round(sum(x[3] for x in ult5) / len(ult5), 3)
    except Exception:
        pass

    return res


def _consultar_forma_y_bajas_equipo(deporte_api: str, slug: str, equipo_id: str) -> Dict[str, Any]:
    res = {
        "ultimos_5": [],
        "gf_5": 0.0,
        "gc_5": 0.0,
        "pj_5": 0,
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
                competitors = comp.get("competitors", [])
                propio = next((c for c in competitors if str(c.get("id")) == str(equipo_id)), None)
                rival = next((c for c in competitors if str(c.get("id")) != str(equipo_id)), None)
                if propio and rival:
                    g_pro = float(propio.get("score", {}).get("value", 0))
                    g_riv = float(rival.get("score", {}).get("value", 0))
                    marca = "G" if g_pro > g_riv else ("E" if g_pro == g_riv else "P")
                    finalizados.append((marca, g_pro, g_riv, rival.get("team", {}).get("shortDisplayName", "")))
            ult5 = finalizados[-5:]
            res["ultimos_5"] = [f"{m} ({int(gp)}-{int(gr)} vs {rv})" for m, gp, gr, rv in ult5]
            res["pj_5"] = len(ult5)
            if ult5:
                res["gf_5"] = round(sum(x[1] for x in ult5) / len(ult5), 3)
                res["gc_5"] = round(sum(x[2] for x in ult5) / len(ult5), 3)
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


def obtener_inteligencia_completa_partido(
    competicion: str, equipo_local: str, equipo_visita: str
) -> Dict[str, Any]:
    vacio = {
        "tipo_partido": "Liga Regular / Jornada Estándar",
        "es_instancia_decisiva": False,
        "detalle_ronda": "No especificada",
        "sede": "Estadio / Pabellón Local",
        "titulares_previa": [],
        "local": {"ultimos_5": [], "gf_5": 0.0, "gc_5": 0.0, "pj_5": 0, "bajas": [], "ajuste_atq": 0.0, "ajuste_def": 0.0},
        "visita": {"ultimos_5": [], "gf_5": 0.0, "gc_5": 0.0, "pj_5": 0, "bajas": [], "ajuste_atq": 0.0, "ajuste_def": 0.0},
        "ajuste_ataque_local": 0.0,
        "ajuste_defensa_local": 0.0,
        "ajuste_ataque_visita": 0.0,
        "ajuste_defensa_visita": 0.0,
    }
    if not ARCHIVO_MATRIZ.exists():
        return vacio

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

    if info_loc["pj_5"] >= 3 and float(fila_loc["media_anotada"]) > 0:
        ratio_atq_l = (info_loc["gf_5"] / float(fila_loc["media_anotada"])) - 1.0
        ratio_def_l = (info_loc["gc_5"] / max(float(fila_loc["media_recibida"]), 0.4)) - 1.0
        aj_atq_loc += max(-15.0, min(15.0, ratio_atq_l * 70.0))
        aj_def_loc += max(-15.0, min(15.0, ratio_def_l * 70.0))

    if info_vis["pj_5"] >= 3 and float(fila_vis["media_anotada"]) > 0:
        ratio_atq_v = (info_vis["gf_5"] / float(fila_vis["media_anotada"])) - 1.0
        ratio_def_v = (info_vis["gc_5"] / max(float(fila_vis["media_recibida"]), 0.4)) - 1.0
        aj_atq_vis += max(-15.0, min(15.0, ratio_atq_v * 70.0))
        aj_def_vis += max(-15.0, min(15.0, ratio_def_v * 70.0))

    if contexto["es_instancia_decisiva"]:
        aj_atq_loc -= 6.0
        aj_atq_vis -= 6.0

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