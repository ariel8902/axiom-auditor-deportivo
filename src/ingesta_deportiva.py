import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

DIR_DATOS = Path(__file__).resolve().parent.parent / "datos"
DIR_DATOS.mkdir(parents=True, exist_ok=True)
ARCHIVO_MATRIZ = DIR_DATOS / "matriz_rendimiento.csv"

# 13 ligas de Fútbol + 1 de NBA (14 en total)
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
    "Argentina - Liga Profesional de Fútbol": ("soccer", "arg.1"),
    "Brasil - Brasileirao Serie A (Fútbol)": ("soccer", "bra.1"),
    "México - Liga MX (Fútbol)": ("soccer", "mex.1"),
    "EE.UU. - NBA": ("basketball", "nba"),
}

COLUMNAS_MATRIZ = [
    "competicion",
    "deporte",
    "slug_espn",
    "equipo_id",
    "equipo",
    "pj",
    "media_anotada",
    "media_recibida",
    "indice_ataque_local",
    "indice_defensa_local",
    "indice_ataque_visita",
    "indice_defensa_visita",
]

COLUMNAS_MINIMAS_CONSERVACION = (
    "competicion",
    "equipo",
    "media_anotada",
    "media_recibida",
)

UMBRAL_PARCIAL_ESPN = 0.80
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def _extraer_stat(stats: List[Dict[str, Any]], nombres: List[str], default: float = 0.0) -> float:
    for s in stats:
        if s.get("name") in nombres or s.get("abbreviation") in nombres:
            try:
                val = float(s.get("value", default))
                return default if (val != val) else val
            except (ValueError, TypeError):
                pass
    return default


def _aplicar_regresion_media(media_equipo: float, pj: float, media_prior: float, k_prior: float) -> float:
    """
    Aplica shrinkage / regresión hacia un prior fijo de referencia
    (112.0 en NBA, 1.35 en Fútbol) para evitar distorsiones cuando hay pocos partidos jugados (pj).
    """
    pj_pos = max(float(pj or 0.0), 0.0)
    return ((pj_pos * float(media_equipo)) + (float(k_prior) * float(media_prior))) / (pj_pos + float(k_prior))


def _cargar_matriz_previa() -> pd.DataFrame:
    if not ARCHIVO_MATRIZ.exists() or ARCHIVO_MATRIZ.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNAS_MATRIZ)
    try:
        df_prev = pd.read_csv(ARCHIVO_MATRIZ, sep=";", encoding="utf-8-sig")
        df_prev.columns = [str(c).replace("\ufeff", "").strip() for c in df_prev.columns]
        if all(col in df_prev.columns for col in COLUMNAS_MINIMAS_CONSERVACION):
            return df_prev
    except Exception:
        pass
    return pd.DataFrame(columns=COLUMNAS_MATRIZ)


def sincronizar_todas_las_ligas() -> pd.DataFrame:
    df_prev = _cargar_matriz_previa()
    filas_finales: List[Dict[str, Any]] = []
    ligas_conservadas: List[str] = []

    for nombre_liga, (deporte_api, slug) in LIGAS_SOPORTADAS.items():
        deporte_norm = "FUTBOL" if deporte_api == "soccer" else "BALONCESTO"
        url = f"https://site.api.espn.com/apis/v2/sports/{deporte_api}/{slug}/standings"
        filas_liga: List[Dict[str, Any]] = []

        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code == 200:
                data = resp.json()
                grupos = data.get("children", [])
                if not grupos and "standings" in data:
                    grupos = [{"standings": data["standings"]}]

                vistos = set()
                for g in grupos:
                    entries = g.get("standings", {}).get("entries", [])
                    for ent in entries:
                        team = ent.get("team", {})
                        equipo_id = str(team.get("id", "")).strip()
                        equipo_nombre = str(team.get("displayName") or team.get("name", "")).strip()
                        if not equipo_nombre or not equipo_id or equipo_id in vistos:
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

                            media_anotada = _aplicar_regresion_media(media_anotada_cruda, pj, 112.0, 8.0)
                            media_recibida = _aplicar_regresion_media(media_recibida_cruda, pj, 112.0, 8.0)
                        else:
                            # Fallback 1.35 si gf == 0 para evitar lambda = 0 al inicio de torneo
                            media_anotada_cruda = gf / pj if gf > 0 else 1.35
                            media_recibida_cruda = gc / pj if gc > 0 else 1.35

                            media_anotada = _aplicar_regresion_media(media_anotada_cruda, pj, 1.35, 5.0)
                            media_recibida = _aplicar_regresion_media(media_recibida_cruda, pj, 1.35, 5.0)

                        decimales = 3 if deporte_norm == "FUTBOL" else 2
                        filas_liga.append({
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
        except Exception:
            filas_liga = []

        df_liga_prev = (
            df_prev[df_prev["competicion"] == nombre_liga]
            if not df_prev.empty
            else pd.DataFrame(columns=COLUMNAS_MATRIZ)
        )
        n_prev = len(df_liga_prev)
        n_nueva = len(filas_liga)

        if n_nueva > 0 and (n_prev == 0 or n_nueva >= int(n_prev * UMBRAL_PARCIAL_ESPN)):
            filas_finales.extend(filas_liga)
        elif n_prev > 0:
            filas_conservadas = (
                df_liga_prev.reindex(columns=COLUMNAS_MATRIZ)
                .dropna(subset=list(COLUMNAS_MINIMAS_CONSERVACION))
                .to_dict(orient="records")
            )
            filas_finales.extend(filas_conservadas)
            ligas_conservadas.append(f"{nombre_liga} (nueva={n_nueva}, previa={n_prev})")

    if ligas_conservadas:
        print(f"[ingesta_deportiva] Ligas conservadas desde matriz previa: {', '.join(ligas_conservadas)}")

    df = pd.DataFrame(filas_finales, columns=COLUMNAS_MATRIZ) if filas_finales else pd.DataFrame(columns=COLUMNAS_MATRIZ)
    if not df.empty:
        tmp_path = ARCHIVO_MATRIZ.with_suffix(".csv.tmp")
        df.to_csv(tmp_path, sep=";", index=False, encoding="utf-8-sig")
        os.replace(tmp_path, ARCHIVO_MATRIZ)
    return df