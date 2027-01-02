import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import pandas as pd
import requests
import streamlit as st

ZONA_CO = timezone(timedelta(hours=-5))
RUTA_DATOS = Path(__file__).resolve().parent.parent / "datos"
RUTA_BITACORA_CSV = RUTA_DATOS / "bitacora.csv"
RUTA_TELEGRAM_ESTADO = RUTA_DATOS / "telegram_estado.json"

COLUMNAS_BITACORA_3P = [
    "Fecha",
    "Deporte",
    "Competicion",
    "Partido",
    "Mercado",
    "Cuota",
    "Prob_Modelo_%",
    "Prob_Push_%",
    "EV_%",
    "Stake_Unidades",
    "Decision_3P",
    "Resultado",
    "Notas",
]


def _cargar_env_local() -> None:
    """Carga variables exclusivamente desde .env en la raíz del proyecto."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=env_path, override=True)
    except ImportError:
        for linea in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            l = linea.strip()
            if not l or l.startswith("#") or "=" not in l:
                continue
            clave, valor = l.split("=", 1)
            clave = clave.strip()
            valor = valor.strip().strip('"').strip("'")
            if clave:
                os.environ[clave] = valor


_cargar_env_local()

from ingesta_deportiva import (
    LIGAS_SOPORTADAS,
    sincronizar_todas_las_ligas,
)
from nucleo_montecarlo import (
    cargar_matriz,
    ejecutar_simulacion_montecarlo,
    filtrar_3p_candidatos,
    filtrar_3p_top3,
    construir_fila_bitacora,
)
from evaluador_3p import (
    evaluar_paso3,
    formatear_notas_3p,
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


def _es_nba(competicion: str) -> bool:
    return "nba" in str(competicion or "").lower()


def _es_liga_3p_permitida(competicion: str) -> bool:
    c = unicodedata.normalize("NFKD", str(competicion or "").lower())
    c = "".join(ch for ch in c if not unicodedata.combining(ch)).strip()
    if "nba" in c:
        return True
    return any(
        k in c
        for k in (
            "futbol", "football", "soccer", "laliga", "la liga", "premier",
            "serie a", "bundesliga", "ligue 1", "champions", "betplay",
            "libertadores", "sudamericana", "europa league", "mundial", "world cup",
        )
    )


def _sanitizar_texto(texto: str) -> str:
    return re.sub(r"[*_`]", "", str(texto or "")).strip()


def _fmt_resultado(val) -> str:
    txt = str("" if val is None else val).strip()
    if not txt or txt.lower() in {"nan", "none", "null"}:
        return "PENDIENTE"
    return txt.upper()


def _es_fila_jugada(fila: dict) -> bool:
    dec = str(fila.get("Decision_3P", "")).strip().upper()
    stake = _a_float_seguro(fila.get("Stake_Unidades"), 0.0) or 0.0
    return dec not in {"A", "FALLBACK", "BLOQUEADO", ""} and stake > 0.0


def _llave_unica_bitacora(fila: dict) -> str:
    cuota_num = _a_float_seguro(fila.get("Cuota"), None)
    cuota_txt = f"{cuota_num:.2f}" if cuota_num is not None else str(fila.get("Cuota", "")).strip()
    fecha_raw = str(fila.get("Fecha", "")).strip()
    m_iso = re.match(r"^(\d{4}-\d{2}-\d{2})", fecha_raw)
    fecha_txt = m_iso.group(1) if m_iso else fecha_raw
    return (
        f"{fecha_txt}|"
        f"{str(fila.get('Competicion', '')).strip()}|"
        f"{str(fila.get('Partido', '')).strip()}|"
        f"{str(fila.get('Mercado', '')).strip()}|"
        f"{cuota_txt}"
    )


def _obtener_secreto(nombre: str) -> str:
    val = (os.getenv(nombre) or "").strip()
    if not val:
        try:
            val = str(st.secrets.get(nombre, "")).strip()
        except Exception:
            val = ""
    return val.strip('"').strip("'").strip()


# ==============================================================================
# PERSISTENCIA ATÓMICA DE ESTADO TELEGRAM (datos/telegram_estado.json)
# ==============================================================================
def _cargar_estado_telegram() -> tuple[dict, str | None]:
    """
    Lee datos/telegram_estado.json. Si está corrupto, crea respaldo .bak y devuelve aviso.
    Retorna: (estado_dict, aviso_error_o_None)
    """
    if not RUTA_TELEGRAM_ESTADO.exists():
        return {}, None
    try:
        data = json.loads(RUTA_TELEGRAM_ESTADO.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("El JSON raíz no es un objeto/diccionario.")
        return data, None
    except Exception as exc:
        ts = datetime.now(ZONA_CO).strftime("%Y%m%d_%H%M%S")
        ruta_bak = RUTA_TELEGRAM_ESTADO.with_name(f"{RUTA_TELEGRAM_ESTADO.name}.corrupt.{ts}.bak")
        try:
            RUTA_TELEGRAM_ESTADO.replace(ruta_bak)
            aviso = (
                f"El archivo `{RUTA_TELEGRAM_ESTADO.name}` estaba corrupto ({exc}). "
                f"Se respaldó en `{ruta_bak.name}`."
            )
        except Exception as exc_bak:
            aviso = (
                f"El archivo `{RUTA_TELEGRAM_ESTADO.name}` estaba corrupto ({exc}) "
                f"y no se pudo respaldar ({exc_bak})."
            )
        return {}, aviso


def _guardar_estado_telegram(estado: dict) -> tuple[bool, str]:
    """Escritura atómica mediante archivo temporal + os.replace()."""
    try:
        RUTA_TELEGRAM_ESTADO.parent.mkdir(parents=True, exist_ok=True)
        ruta_tmp = RUTA_TELEGRAM_ESTADO.with_suffix(".json.tmp")
        contenido = json.dumps(estado, ensure_ascii=False, indent=2)
        with open(ruta_tmp, "w", encoding="utf-8") as f_tmp:
            f_tmp.write(contenido)
            f_tmp.flush()
            os.fsync(f_tmp.fileno())
        os.replace(ruta_tmp, RUTA_TELEGRAM_ESTADO)
        return True, "OK"
    except Exception as exc:
        return False, str(exc)


def _registrar_estado_telegram(llave_pick: str, status: str, mensaje: str = "") -> tuple[bool, str]:
    estado, aviso_lectura = _cargar_estado_telegram()
    estado[llave_pick] = {
        "estado": status,  # "pendiente" | "enviado"
        "mensaje": mensaje,
        "fecha": datetime.now(ZONA_CO).strftime("%Y-%m-%d %H:%M:%S COT (UTC-5)"),
    }
    ok_save, msg_save = _guardar_estado_telegram(estado)
    if not ok_save:
        return False, f"Error guardando {RUTA_TELEGRAM_ESTADO.name}: {msg_save}"
    if aviso_lectura:
        return True, aviso_lectura
    return True, "OK"


def _enviar_alerta_telegram(mensaje: str) -> tuple[bool, str]:
    token = _obtener_secreto("TELEGRAM_BOT_TOKEN")
    chat_id = _obtener_secreto("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False, "Faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID en Secrets/.env"
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": mensaje},
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("ok"):
                return True, "Enviado a Telegram"
            return False, f"Telegram error: {data.get('description', 'sin detalle')}"
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def _guardar_fila_bitacora_csv(fila_bitacora: dict) -> tuple[bool, str, str, dict | None]:
    """
    Guarda en datos/bitacora.csv validando encabezados exactos.
    Retorna: (ok, estado, mensaje, fila_existente_o_None)
      estado: 'NUEVO' | 'ACTUALIZADO_DESDE_NO_JUGADO' | 'DUPLICADO_JUGADO' | 'ERROR'
    """
    llave_nueva = _llave_unica_bitacora(fila_bitacora)
    nueva_es_jugada = _es_fila_jugada(fila_bitacora)
    try:
        RUTA_BITACORA_CSV.parent.mkdir(parents=True, exist_ok=True)
        existe = RUTA_BITACORA_CSV.exists() and RUTA_BITACORA_CSV.stat().st_size > 0

        if existe:
            filas = []
            encontrado_idx = None
            with open(RUTA_BITACORA_CSV, "r", encoding="utf-8-sig", newline="") as f_read:
                reader = csv.DictReader(f_read)
                encabezados = list(reader.fieldnames or [])
                if encabezados != COLUMNAS_BITACORA_3P:
                    return (
                        False,
                        "ERROR",
                        f"Encabezados incompatibles en {RUTA_BITACORA_CSV.name}: {encabezados} != {COLUMNAS_BITACORA_3P}",
                        None,
                    )
                for i, row in enumerate(reader):
                    if _llave_unica_bitacora(row) == llave_nueva:
                        encontrado_idx = i
                    filas.append({col: row.get(col, "") for col in COLUMNAS_BITACORA_3P})

            if encontrado_idx is not None:
                existente = filas[encontrado_idx]
                existente_es_jugada = _es_fila_jugada(existente)
                if not existente_es_jugada and nueva_es_jugada:
                    filas[encontrado_idx] = {col: fila_bitacora.get(col, "") for col in COLUMNAS_BITACORA_3P}
                    with open(RUTA_BITACORA_CSV, "w", encoding="utf-8-sig", newline="") as f_write:
                        writer = csv.DictWriter(f_write, fieldnames=COLUMNAS_BITACORA_3P)
                        writer.writeheader()
                        writer.writerows(filas)
                    return (
                        True,
                        "ACTUALIZADO_DESDE_NO_JUGADO",
                        "Fila previa no jugada (A/FALLBACK/stake 0) actualizada al nuevo veredicto en datos/bitacora.csv",
                        None,
                    )
                if existente_es_jugada:
                    return (
                        True,
                        "DUPLICADO_JUGADO",
                        f"Pick ya registrado como JUGADO ({existente.get('Decision_3P')} / {existente.get('Stake_Unidades')} u). "
                        "No se pisa la fila ni se envía nueva alerta.",
                        existente,
                    )
                return True, "DUPLICADO_JUGADO", "Ya existe en datos/bitacora.csv (duplicado omitido)", existente

        fila_ordenada = {col: fila_bitacora.get(col, "") for col in COLUMNAS_BITACORA_3P}
        with open(RUTA_BITACORA_CSV, "a", encoding="utf-8-sig", newline="") as f_write:
            writer = csv.DictWriter(f_write, fieldnames=COLUMNAS_BITACORA_3P)
            if not existe:
                writer.writeheader()
            writer.writerow(fila_ordenada)

        return True, "NUEVO", f"Guardado en {RUTA_BITACORA_CSV.name}", None
    except Exception as exc:
        return False, "ERROR", str(exc), None


def _obtener_webhook_sheets() -> str:
    return "".join(_obtener_secreto("GOOGLE_SHEETS_WEBHOOK_URL").split())


def _obtener_token_sheets() -> str:
    return _obtener_secreto("GOOGLE_SHEETS_WEBHOOK_TOKEN")


def _leer_bitacora_google_sheets() -> tuple[pd.DataFrame | None, str]:
    webhook_url = _obtener_webhook_sheets()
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
        if not rows:
            return pd.DataFrame(), "Hoja completamente vacía (sin encabezados)."
        if len(rows) == 1:
            return pd.DataFrame(columns=rows[0]), "Hoja con encabezados pero sin registros aún."
        df_gs = pd.DataFrame(rows[1:], columns=rows[0])
        return df_gs, "OK"
    except Exception as exc:
        return None, str(exc)


def _post_apps_script(webhook_url: str, payload: dict) -> tuple[bool, dict, str]:
    token_sheets = _obtener_token_sheets()
    if not token_sheets:
        return False, {}, "Falta GOOGLE_SHEETS_WEBHOOK_TOKEN en Secrets/.env"
    payload_con_token = dict(payload)
    payload_con_token["token"] = token_sheets
    try:
        resp = requests.post(
            webhook_url,
            data=json.dumps(payload_con_token, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "text/plain;charset=utf-8"},
            allow_redirects=True,
            timeout=15,
        )
        if resp.status_code == 200:
            try:
                data_resp = resp.json()
                if data_resp.get("ok"):
                    return True, data_resp, "OK"
                return False, data_resp, f"Apps Script error: {data_resp.get('error', 'sin detalle')}"
            except Exception:
                return False, {}, "Respuesta no JSON desde Apps Script (HTTP 200)"
        return False, {}, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, {}, str(exc)


def _inicializar_y_verificar_encabezados_sheets(webhook_url: str) -> tuple[bool, str]:
    """Envía init_headers, vuelve a leer y verifica encabezados exactos."""
    ok_init, _, msg_init = _post_apps_script(webhook_url, {"init_headers": COLUMNAS_BITACORA_3P})
    if not ok_init:
        lista_hdr = ", ".join(COLUMNAS_BITACORA_3P)
        return (
            False,
            f"Hoja vacía y no se pudo ejecutar init_headers ({msg_init}). "
            f"Actualiza el Apps Script o pega manualmente en A1:M1: {lista_hdr}",
        )

    df_check, msg_check = _leer_bitacora_google_sheets()
    if df_check is None:
        return False, f"init_headers respondió OK pero falló la relectura de verificación ({msg_check})."
    encabezados_check = list(df_check.columns)
    if encabezados_check != COLUMNAS_BITACORA_3P:
        return (
            False,
            f"init_headers respondió OK pero los encabezados leídos no coinciden: "
            f"{encabezados_check} != {COLUMNAS_BITACORA_3P}",
        )
    return True, "Encabezados inicializados y verificados en Google Sheets"


def _sincronizar_fila_google_sheets(fila_bitacora: dict) -> tuple[bool, str]:
    webhook_url = _obtener_webhook_sheets()
    if not webhook_url:
        return False, "Falta GOOGLE_SHEETS_WEBHOOK_URL en Secrets/.env"

    df_remoto, msg_lectura = _leer_bitacora_google_sheets()
    if df_remoto is None:
        return False, f"No se pudo verificar encabezados en Sheets ({msg_lectura})"

    encabezados_remotos = list(df_remoto.columns)
    if len(encabezados_remotos) == 0:
        ok_init, msg_init = _inicializar_y_verificar_encabezados_sheets(webhook_url)
        if not ok_init:
            return False, msg_init
    elif encabezados_remotos != COLUMNAS_BITACORA_3P:
        return (
            False,
            f"Encabezados incompatibles en Google Sheets: {encabezados_remotos} != {COLUMNAS_BITACORA_3P}",
        )

    fila_gs = [fila_bitacora[col] for col in COLUMNAS_BITACORA_3P]
    ok_up, data_up, msg_up = _post_apps_script(webhook_url, {"upsert_fila": fila_gs})
    if not ok_up:
        return False, msg_up

    accion = data_up.get("accion", "ok")
    return True, f"Upsert Sheets OK ({accion})"


def _actualizar_resultado_csv(
    fecha: str, competicion: str, partido: str, mercado: str, cuota, decision_3p: str, resultado: str
) -> tuple[bool, str]:
    if not RUTA_BITACORA_CSV.exists():
        return False, "No existe datos/bitacora.csv"
    try:
        filas = []
        actualizado = False
        llave_obj = _llave_unica_bitacora({
            "Fecha": fecha,
            "Competicion": competicion,
            "Partido": partido,
            "Mercado": mercado,
            "Cuota": cuota,
            "Decision_3P": decision_3p,
        })
        with open(RUTA_BITACORA_CSV, "r", encoding="utf-8-sig", newline="") as f_read:
            reader = csv.DictReader(f_read)
            encabezados = list(reader.fieldnames or [])
            if encabezados != COLUMNAS_BITACORA_3P:
                return (
                    False,
                    f"Encabezados incompatibles en {RUTA_BITACORA_CSV.name}: {encabezados} != {COLUMNAS_BITACORA_3P}",
                )
            for row in reader:
                if _llave_unica_bitacora(row) == llave_obj:
                    row["Resultado"] = str(resultado).strip()
                    actualizado = True
                filas.append({col: row.get(col, "") for col in COLUMNAS_BITACORA_3P})
        if not actualizado:
            return False, "Fila no encontrada en datos/bitacora.csv"
        with open(RUTA_BITACORA_CSV, "w", encoding="utf-8-sig", newline="") as f_write:
            writer = csv.DictWriter(f_write, fieldnames=COLUMNAS_BITACORA_3P)
            writer.writeheader()
            writer.writerows(filas)
        return True, "Actualizado en datos/bitacora.csv"
    except Exception as exc:
        return False, str(exc)


def _actualizar_resultado_google_sheets(
    fecha: str, competicion: str, partido: str, mercado: str, cuota, decision_3p: str, resultado: str
) -> tuple[bool, str]:
    webhook_url = _obtener_webhook_sheets()
    if not webhook_url:
        return False, "Falta GOOGLE_SHEETS_WEBHOOK_URL"
    cuota_num = _a_float_seguro(cuota, None)
    payload = {
        "Fecha": str(fecha).strip(),
        "Competicion": str(competicion).strip(),
        "Partido": str(partido).strip(),
        "Mercado": str(mercado).strip(),
        "Cuota": round(cuota_num, 2) if cuota_num is not None else str(cuota).strip(),
        "Decision_3P": str(decision_3p).strip().upper(),
        "Resultado": str(resultado).strip(),
    }
    ok_post, data, msg = _post_apps_script(webhook_url, {"update_resultado": payload})
    if ok_post and int(data.get("actualizados", 0)) > 0:
        return True, "Actualizado en Google Sheets"
    return False, f"Fila no encontrada o Apps Script sin actualizar ({msg} / {data})"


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


st.set_page_config(page_title="AXIOM — Panel de Control", layout="wide")
st.title("AXIOM — Motor Cuantitativo & Compuerta A/B/C")

estado_tg_inicial, aviso_tg_inicial = _cargar_estado_telegram()
if aviso_tg_inicial:
    st.warning(aviso_tg_inicial)

with st.sidebar:
    st.header("Reglas Fijas (AXIOM)")
    st.markdown(
        "- **Deportes:** NBA y Fútbol\n"
        "- **Rango cuota:** `1.70` a `2.15`\n"
        "- **Valor esperado:** `EV+` (> 0%)\n"
        "- **Tope:** Top-3 por familia/lado en cascada (máx. 1 aprobado por partido)\n"
        "- **Stake:** Fijo en esta fase (`B: 1.0 u` / `C: 0.5 u` / `A: 0.0 u`)\n"
        "- **Compuerta:** Gate *fail-closed* + checklist binario (A/B/C o BLOQUEADO/FALLBACK)\n"
        "- **Registro:** `datos/bitacora.csv` + Google Sheets (upsert + Lock + token)\n"
        "- **Telegram:** Solo `A`, `B` o `C` de origen `JUEZ`, persistido atómicamente en `datos/telegram_estado.json`"
    )
    st.divider()
    st.header("Base de Datos ESPN")
    if st.button("Sincronizar Ligas (ESPN)", width="stretch"):
        with st.spinner("Descargando estadísticas oficiales..."):
            df_sync = sincronizar_todas_las_ligas()
            st.success(f"Sincronizados {len(df_sync)} equipos.")

try:
    df_matriz = cargar_matriz()
except FileNotFoundError:
    with st.spinner("Inicializando base de datos por primera vez..."):
        df_matriz = sincronizar_todas_las_ligas()

ligas_3p = [l for l in LIGAS_SOPORTADAS.keys() if _es_liga_3p_permitida(l)]
if not ligas_3p:
    st.error("No hay ligas de NBA o Fútbol configuradas en LIGAS_SOPORTADAS.")
    st.stop()

comp_sel = st.selectbox("Competición", ligas_3p)
df_comp = df_matriz[df_matriz["competicion"] == comp_sel]
equipos = sorted(df_comp["equipo"].unique().tolist())

c1, c2 = st.columns(2)
with c1:
    eq_loc = st.selectbox("Equipo Local", equipos, index=0)
with c2:
    eq_vis = st.selectbox("Equipo Visitante", equipos, index=min(1, len(equipos) - 1))

if "filtro_3p_map" not in st.session_state:
    st.session_state["filtro_3p_map"] = {}

fecha_partido_txt = st.date_input("Fecha del partido", value=datetime.now(ZONA_CO)).strftime("%Y-%m-%d")

# ==============================================================================
# PASO 1: MOTOR FRÍO (SOLO PROMEDIOS HISTÓRICOS + CUOTAS BETPLAY)
# ==============================================================================
st.divider()
st.subheader("1️⃣ Paso 1 — Motor Frío (Monte Carlo + Rango 1.70–2.15 + EV+ + Top-3 por Familia)")

texto_cuotas_pegadas = st.text_area(
    "Pega aquí las cuotas de BetPlay (una por línea: Mercado: Cuota, bloque copiado o JSON)",
    height=130,
    placeholder="Local (1): 2.10\nEmpate (X): 3.30\nVisita (2): 3.40\nOver 2.5 Goles: 1.85",
)
hash_cuotas = hashlib.sha256(texto_cuotas_pegadas.strip().encode("utf-8")).hexdigest()[:12]
clave_estado_p1 = f"{comp_sel}|{eq_loc}|{eq_vis}|{fecha_partido_txt}|{hash_cuotas}"

if "hora_captura_por_clave" not in st.session_state:
    st.session_state["hora_captura_por_clave"] = {}

if texto_cuotas_pegadas.strip() and clave_estado_p1 not in st.session_state["hora_captura_por_clave"]:
    st.session_state["hora_captura_por_clave"][clave_estado_p1] = datetime.now(ZONA_CO).strftime("%Y-%m-%d %H:%M COT (UTC-5)")

hora_captura_default = st.session_state["hora_captura_por_clave"].get(clave_estado_p1, "")
hora_captura_manual = st.text_input(
    "Hora de captura de cuota (se fija por partido y cuotas; corrígela si las tomaste antes):",
    value=hora_captura_default,
    key=f"hora_cap_{clave_estado_p1}",
)
if hora_captura_manual.strip():
    st.session_state["hora_captura_por_clave"][clave_estado_p1] = hora_captura_manual.strip()

cuotas_manuales = _parsear_cuotas_texto(texto_cuotas_pegadas)

if st.button("⚡ 1. Ejecutar Simulación 3P", type="primary", width="stretch"):
    if eq_loc == eq_vis:
        st.error("El equipo local y el visitante no pueden ser el mismo.")
        st.stop()
    if not cuotas_manuales:
        st.error("Primero pega al menos una cuota válida con decimales (ej. 1.85) en el cuadro de texto.")
        st.stop()

    cuotas_leidas = _normalizar_nombres_cuotas(
        dict(cuotas_manuales),
        eq_loc,
        eq_vis,
        es_nba=_es_nba(comp_sel),
    )
    row_loc = df_comp[df_comp["equipo"] == eq_loc].iloc[0].to_dict() if not df_comp[df_comp["equipo"] == eq_loc].empty else {}
    row_vis = df_comp[df_comp["equipo"] == eq_vis].iloc[0].to_dict() if not df_comp[df_comp["equipo"] == eq_vis].empty else {}
    row_loc["nombre"] = eq_loc
    row_vis["nombre"] = eq_vis

    try:
        tabla_completa, meta = ejecutar_simulacion_montecarlo(
            competicion=comp_sel,
            datos_local=row_loc,
            datos_visita=row_vis,
            cuotas_betplay=cuotas_leidas,
        )
        candidatos = filtrar_3p_candidatos(tabla_completa)
        candidatos_top3 = filtrar_3p_top3(tabla_completa, eq_loc, eq_vis, k=3)
        st.session_state["filtro_3p_map"][clave_estado_p1] = {
            "tabla_completa": tabla_completa,
            "candidatos": candidatos,
            "candidatos_top3": candidatos_top3,
            "meta": meta,
            "cuotas_leidas": cuotas_leidas,
            "hora_captura_cuota": hora_captura_manual.strip(),
        }
    except ValueError as err:
        st.error(f"Error de validación en Paso 1: {err}")
        st.stop()

res_p1 = st.session_state["filtro_3p_map"].get(clave_estado_p1)
pick_candidato = None
candidatos_top3 = []

if res_p1:
    tabla_completa = res_p1["tabla_completa"]
    candidatos = res_p1["candidatos"]
    candidatos_top3 = res_p1.get("candidatos_top3", [])
    meta = res_p1["meta"]

    st.success(
        f"Motor: `{meta.get('motor', 'N/D')}` | "
        f"Cuotas leídas: {len(res_p1['cuotas_leidas'])} | "
        f"Mercados en tabla: {len(tabla_completa)}"
    )
    st.dataframe(pd.DataFrame(tabla_completa), width="stretch", hide_index=True)

    if candidatos_top3:
        pick_candidato = candidatos_top3[0]
        st.markdown("#### 🎯 Top-3 Candidatos Diversificados (máx. 1 por familia/lado)")
        st.dataframe(
            pd.DataFrame([
                {
                    "Pos": i,
                    "Clave_Familia": c.get("clave_agrupacion_3p", ""),
                    "Mercado": c.get("Mercado", ""),
                    "Cuota": c.get("Cuota_BetPlay", ""),
                    "Prob_%": c.get("Prob_Modelo_%", ""),
                    "Push_%": c.get("Prob_Push_%", ""),
                    "EV_%": c.get("EV_%", ""),
                }
                for i, c in enumerate(candidatos_top3, start=1)
            ]),
            width="stretch",
            hide_index=True,
        )
    elif candidatos:
        pick_candidato = candidatos[0]
        candidatos_top3 = [pick_candidato]
        st.success(
            f"✅ **CANDIDATO 3P (1 pick por partido):** `{pick_candidato['Mercado']}` @ "
            f"**{pick_candidato['Cuota_BetPlay']}** | Prob: {pick_candidato['Prob_Modelo_%']}% | "
            f"Push: {pick_candidato['Prob_Push_%']}% | EV: +{pick_candidato['EV_%']}%"
        )
    else:
        st.error("⛔ **NO HAY CANDIDATO 3P.** Ningún mercado cumplió cuota `[1.70, 2.15]` con `EV+`.")
else:
    st.info("Ejecuta el **Paso 1** para los equipos, fecha y cuotas actuales.")

# ==============================================================================
# PASO 2 & PASO 3: CONTEXTO MANUAL + JUEZ 3P AUTOMÁTICO (A/B/C)
# ==============================================================================
st.divider()
st.subheader("2️⃣ Paso 2 (Contexto Manual) & 3️⃣ Paso 3 (Juez 3P Automático — Cascada Top-3)")

if not res_p1:
    st.info("Ejecuta primero el **Paso 1** para obtener el Top-3 cuantitativo.")
elif not pick_candidato:
    st.caption("Pasos 2 y 3 omitidos: sin candidato en rango `[1.70, 2.15]` con `EV+`.")
else:
    hora_captura_guardada_p1 = res_p1.get("hora_captura_cuota", "")
    hora_captura_vigente = hora_captura_manual.strip() or hora_captura_guardada_p1
    if hora_captura_vigente != hora_captura_guardada_p1:
        res_p1["hora_captura_cuota"] = hora_captura_vigente
        st.session_state["filtro_3p_map"][clave_estado_p1] = res_p1
        st.info(f"Hora de captura actualizada para Paso 3: `{hora_captura_vigente}`")

    st.caption(f"🕒 Hora de captura de cuota vigente: `{hora_captura_vigente or 'no registrada'}`")

    contexto_manual = st.text_area(
        "Contexto externo (bajas oficiales, rotación, Covers, fuente y hora del reporte):",
        height=130,
        key=f"ctx_manual_{clave_estado_p1}",
    )
    resultado_partido = st.text_input(
        "Resultado (opcional, dejar vacío si aún no se juega):",
        value="",
        key=f"res_partido_{clave_estado_p1}",
    )

    if st.button("⚖️ Evaluar con Juez 3P (Cascada Top-3) y Registrar en Bitácora", type="primary", width="stretch"):
        datos_paso1 = {
            "partido": f"{eq_loc} vs {eq_vis}",
            "competicion": comp_sel,
            "mercado": pick_candidato["Mercado"],
            "cuota": pick_candidato["Cuota_BetPlay"],
            "prob_modelo_pct": pick_candidato["Prob_Modelo_%"],
            "prob_push_pct": pick_candidato["Prob_Push_%"],
            "ev_pct": pick_candidato["EV_%"],
            "hora_captura_cuota": hora_captura_vigente,
        }

        with st.spinner("Evaluando riesgo con Juez 3P (cascada Top-3)..."):
            res_juez = evaluar_paso3(
                datos_paso1,
                contexto_manual,
                candidatos_top3=candidatos_top3,
            )

        st.json(res_juez)

        # Gate fail-closed: ni BLOQUEADO ni FALLBACK se registran en CSV ni en Sheets
        if not res_juez.get("registrar_bitacora", True):
            st.error(
                f"⛔ No se registró nada en bitácora ({res_juez['origen']}): "
                f"{res_juez['motivo']}"
            )
            st.stop()

        # Usar el candidato efectivamente seleccionado por la cascada (puede ser #1, #2 o #3).
        # Si los 3 fueron bloqueados, queda pick_candidato (#1) con Decision_3P = A y Stake = 0.0.
        pick_final = res_juez.get("candidato_seleccionado") or pick_candidato

        notas_3p = f"Captura: {hora_captura_vigente or 'N/D'} | {formatear_notas_3p(res_juez)}"
        deporte_txt = "NBA" if _es_nba(comp_sel) else "FUTBOL"

        try:
            fila_bit = construir_fila_bitacora(
                fecha=fecha_partido_txt,
                deporte=deporte_txt,
                competicion=comp_sel,
                partido=f"{eq_loc} vs {eq_vis}",
                mercado=pick_final["Mercado"],
                cuota=pick_final["Cuota_BetPlay"],
                prob_modelo_pct=pick_final["Prob_Modelo_%"],
                prob_push_pct=pick_final["Prob_Push_%"],
                ev_pct=pick_final["EV_%"],
                decision_3p=res_juez["decision"],
                resultado=resultado_partido,
                notas=notas_3p,
            )
            # El stake lo fija el código del Juez 3P (nunca el LLM ni el fijo antiguo)
            fila_bit["Stake_Unidades"] = res_juez["stake_unidades"]
        except ValueError as err:
            st.error(f"Error al construir fila de bitácora: {err}")
            st.stop()

        llave_pick = _llave_unica_bitacora(fila_bit)

        # 1) Guardado local en datos/bitacora.csv
        ok_csv, estado_csv, msg_csv, fila_existente = _guardar_fila_bitacora_csv(fila_bit)
        if not ok_csv:
            st.error(f"Error al guardar en datos/bitacora.csv: {msg_csv}. Flujo detenido (sin Sheets ni Telegram).")
            st.stop()

        if estado_csv == "DUPLICADO_JUGADO":
            st.warning(f"CSV local: {msg_csv}")
            # Bloqueo estricto: sincronizar únicamente la fila EXISTENTE guardada en CSV, nunca la reevaluada.
            if fila_existente is not None:
                ok_gs_dup, msg_gs_dup = _sincronizar_fila_google_sheets(fila_existente)
                if ok_gs_dup:
                    st.info(f"Google Sheets (respaldo con fila existente de CSV): {msg_gs_dup}")
                else:
                    st.warning(f"Google Sheets (respaldo con fila existente de CSV): {msg_gs_dup}")
            st.stop()

        st.success(f"CSV local: {msg_csv}")

        # 2) Upsert en Google Sheets (con LockService, token compartido e init_headers verificado)
        ok_gs, msg_gs = _sincronizar_fila_google_sheets(fila_bit)
        if ok_gs:
            st.success(f"Google Sheets: {msg_gs}")
        else:
            st.warning(f"Desincronización con Google Sheets ({msg_gs}). El pick SÍ quedó guardado en datos/bitacora.csv.")

        # 3) Telegram con escritura previa como PENDIENTE en datos/telegram_estado.json
        estado_tg, aviso_tg_r = _cargar_estado_telegram()
        if aviso_tg_r:
            st.warning(aviso_tg_r)
        reg_tg = estado_tg.get(llave_pick, {})
        ya_enviado_tg = reg_tg.get("estado") == "enviado"

        dec_juez = str(res_juez.get("decision", "")).upper()
        if dec_juez == "B":
            etiqueta_riesgo = "🟢 AXIOM | APROBADO — 1.0 u"
            icono_motivo = "📝"
            texto_pick = "Pick"
            texto_motivo = "Motivo"
        elif dec_juez == "C":
            etiqueta_riesgo = "🟡 AXIOM | APROBADO (Riesgo controlado) — 0.5 u"
            icono_motivo = "⚠️"
            texto_pick = "Pick"
            texto_motivo = "Motivo"
        else:
            etiqueta_riesgo = "🔴 AXIOM | BLOQUEADO — NO APOSTAR (0.0 u)"
            icono_motivo = "🛑"
            texto_pick = "Pick descartado"
            texto_motivo = "Motivo del bloqueo"

        if res_juez["enviar_telegram"] and not ya_enviado_tg:
            pos_txt = res_juez.get("candidato_posicion", 1)
            msg_tg = _sanitizar_texto(
                f"{etiqueta_riesgo}\n"
                f"🏟️ {eq_loc} vs {eq_vis} ({comp_sel})\n"
                f"🎯 {texto_pick} (#{pos_txt}): {fila_bit['Mercado']} @ {fila_bit['Cuota']}\n"
                f"📊 Prob: {fila_bit['Prob_Modelo_%']}% | Push: {fila_bit['Prob_Push_%']}% | EV: +{fila_bit['EV_%']}%\n"
                f"🧠 Juez: Confianza {res_juez['confianza']}\n"
                f"{icono_motivo} {texto_motivo}: {res_juez['motivo']}\n"
                f"⏰ Captura: {hora_captura_vigente or 'N/D'}"
            )
            st.code(msg_tg, language="text")

            # Registrar como PENDIENTE antes de intentar el envío
            ok_pend, msg_pend = _registrar_estado_telegram(llave_pick, "pendiente", msg_tg)
            if not ok_pend:
                st.error(f"No se pudo persistir estado pendiente de Telegram antes de enviar: {msg_pend}")

            ok_tg, resp_tg = _enviar_alerta_telegram(msg_tg)
            if ok_tg:
                ok_env, msg_env = _registrar_estado_telegram(llave_pick, "enviado", msg_tg)
                if ok_env:
                    st.caption(f"Telegram: {resp_tg}")
                else:
                    st.warning(f"Telegram se envió ({resp_tg}), pero falló marcar como enviado: {msg_env}")
            else:
                st.warning(
                    f"Telegram falló ({resp_tg}). Quedó guardado como PENDIENTE en `datos/telegram_estado.json`."
                )
        elif ya_enviado_tg:
            st.info(f"Telegram omitido: ya consta como enviado en `datos/telegram_estado.json` ({reg_tg.get('fecha', '')}).")
        else:
            st.info(
                f"Sin alerta de Telegram: decisión **{res_juez['decision']}** | "
                f"origen **{res_juez['origen']}** | stake **{res_juez['stake_unidades']} u**."
            )

# ==============================================================================
# PANEL DE REINTENTOS PERSISTENTES DE TELEGRAM
# ==============================================================================
estado_tg_global, aviso_tg_panel = _cargar_estado_telegram()
if aviso_tg_panel:
    st.warning(aviso_tg_panel)
pendientes_tg = {k: v for k, v in estado_tg_global.items() if isinstance(v, dict) and v.get("estado") == "pendiente"}
if pendientes_tg:
    st.divider()
    with st.expander(f"📨 Reintentos pendientes de Telegram ({len(pendientes_tg)})", expanded=True):
        st.warning(
            "⚠️ **Antes de reintentar:** revisa tu chat de Telegram para confirmar que la alerta anterior "
            "no haya llegado ya por un corte de red o pérdida de respuesta."
        )
        for llave_p, info_p in pendientes_tg.items():
            st.markdown(f"**Pick:** `{llave_p}` | **Registrado:** `{info_p.get('fecha', 'N/D')}`")
            msg_p = info_p.get("mensaje", "")
            st.code(msg_p, language="text")
            if st.button(
                f"📨 Reintentar solo Telegram — {llave_p}",
                key=f"btn_retry_tg_{hashlib.sha256(llave_p.encode('utf-8')).hexdigest()[:10]}",
            ):
                ok_r, resp_r = _enviar_alerta_telegram(msg_p)
                if ok_r:
                    ok_env_r, msg_env_r = _registrar_estado_telegram(llave_p, "enviado", msg_p)
                    if ok_env_r:
                        st.success(f"Telegram enviado y marcado como enviado en `datos/telegram_estado.json`: {resp_r}")
                        st.rerun()
                    else:
                        st.warning(f"Telegram se envió ({resp_r}), pero falló actualizar el archivo de estado: {msg_env_r}")
                else:
                    st.error(f"Telegram sigue fallando: {resp_r}")

# ==============================================================================
# VISOR Y LIQUIDACIÓN TÁCTIL (BITÁCORA 3P)
# ==============================================================================
st.divider()
with st.expander("📊 Ver Bitácora 3P (datos/bitacora.csv y Google Sheets)", expanded=False):
    aviso_liq = st.session_state.pop("aviso_liquidacion", None)
    if aviso_liq:
        tipo_av, texto_av = aviso_liq
        if tipo_av == "success":
            st.success(texto_av)
        elif tipo_av == "warning":
            st.warning(texto_av)
        else:
            st.error(texto_av)

    c_v1, c_v2 = st.columns([2, 1])
    with c_v1:
        if st.button("🔄 Cargar Bitácora 3P desde Google Sheets", width="stretch"):
            with st.spinner("Consultando Bitácora 3P en Google Sheets..."):
                df_gs, msg_gs = _leer_bitacora_google_sheets()
                if df_gs is not None and len(df_gs.columns) == 0:
                    st.warning(
                        f"{msg_gs} Encabezados requeridos en A1:M1: {', '.join(COLUMNAS_BITACORA_3P)}"
                    )
                elif df_gs is not None and list(df_gs.columns) != COLUMNAS_BITACORA_3P:
                    st.error(
                        f"Encabezados incompatibles en Google Sheets: {list(df_gs.columns)} != {COLUMNAS_BITACORA_3P}"
                    )
                elif df_gs is not None and not df_gs.empty:
                    st.session_state["df_bitacora_gs"] = df_gs.fillna("")
                    st.session_state["preferir_sheets_visor"] = True
                elif df_gs is not None:
                    st.info(msg_gs)
                else:
                    st.error(f"No se pudo leer Bitácora 3P en Google Sheets: {msg_gs}")
    with c_v2:
        if st.session_state.get("preferir_sheets_visor"):
            if st.button("↩️ Volver a CSV local", width="stretch"):
                st.session_state["preferir_sheets_visor"] = False
                st.rerun()

    df_local = None
    if RUTA_BITACORA_CSV.exists() and RUTA_BITACORA_CSV.stat().st_size > 0:
        try:
            df_local_raw = pd.read_csv(
                RUTA_BITACORA_CSV,
                encoding="utf-8-sig",
                keep_default_na=False,
            )
            encabezados_local = list(df_local_raw.columns)
            if encabezados_local != COLUMNAS_BITACORA_3P:
                st.error(
                    f"Encabezados incompatibles en {RUTA_BITACORA_CSV.name}: "
                    f"{encabezados_local} != {COLUMNAS_BITACORA_3P}"
                )
            else:
                df_local = df_local_raw
        except Exception as exc:
            st.error(f"No se pudo leer {RUTA_BITACORA_CSV.name}: {exc}")

    df_gs_cache = st.session_state.get("df_bitacora_gs")
    preferir_sheets = bool(st.session_state.get("preferir_sheets_visor"))

    df_vista_src = None
    fuente_vista = ""
    if preferir_sheets and df_gs_cache is not None and not df_gs_cache.empty:
        df_vista_src = df_gs_cache.fillna("")
        fuente_vista = "Google Sheets (selección manual)"
    elif df_local is not None and not df_local.empty:
        df_vista_src = df_local
        fuente_vista = "datos/bitacora.csv (local)"
    elif df_gs_cache is not None and not df_gs_cache.empty:
        df_vista_src = df_gs_cache.fillna("")
        fuente_vista = "Google Sheets (respaldo: CSV sin registros)"

    if df_vista_src is not None and not df_vista_src.empty:
        if list(df_vista_src.columns) != COLUMNAS_BITACORA_3P:
            st.error(
                f"Encabezados incompatibles en {fuente_vista}: "
                f"{list(df_vista_src.columns)} != {COLUMNAS_BITACORA_3P}"
            )
        else:
            st.success(f"Fuente: **{fuente_vista}** | Total registros: {len(df_vista_src)} (mostrando los 25 más recientes arriba)")
            df_vista = df_vista_src.iloc[::-1].head(25).copy().reset_index(drop=True)

            st.markdown("#### 📱 Actualizar Resultado (Táctil Móvil / PC)")
            incluir_liquidados = st.checkbox(
                "Incluir picks ya liquidados (GANADO / PERDIDO / NULO)",
                value=False,
                key="chk_incluir_liquidados",
            )

            mascara_jugables = df_vista.apply(lambda r: _es_fila_jugada(r.to_dict()), axis=1)

            if incluir_liquidados:
                df_liquidable = df_vista[mascara_jugables].reset_index(drop=True)
            else:
                mascara_pendientes = ~df_vista["Resultado"].apply(_fmt_resultado).isin({"GANADO", "PERDIDO", "NULO"})
                df_liquidable = df_vista[mascara_jugables & mascara_pendientes].reset_index(drop=True)

            omitidas_no_jugadas = int((~mascara_jugables).sum())
            if omitidas_no_jugadas > 0:
                st.caption(
                    f"Se omitieron {omitidas_no_jugadas} filas no jugadas (A / FALLBACK / BLOQUEADO / vacía / stake 0.0) del selector de liquidación."
                )

            if df_liquidable.empty:
                st.info("No hay picks pendientes de liquidar con los filtros actuales.")
            else:
                idx_sel = st.selectbox(
                    "1️⃣ Selecciona el partido / mercado a liquidar:",
                    options=list(range(len(df_liquidable))),
                    format_func=lambda i: (
                        f"{i + 1}. [{df_liquidable.loc[i, 'Fecha']}] ({df_liquidable.loc[i, 'Decision_3P']}) "
                        f"{df_liquidable.loc[i, 'Competicion']} | {df_liquidable.loc[i, 'Partido']} — "
                        f"{df_liquidable.loc[i, 'Mercado']} @ {df_liquidable.loc[i, 'Cuota']} "
                        f"(Actual: {_fmt_resultado(df_liquidable.loc[i, 'Resultado'])})"
                    ),
                    key="sel_pick_liquidar_movil",
                )
                fila_sel = df_liquidable.loc[idx_sel]

                res_actual = _fmt_resultado(fila_sel.get("Resultado", ""))
                opciones_estado = ["GANADO", "PERDIDO", "NULO"]
                idx_radio = opciones_estado.index(res_actual) if res_actual in opciones_estado else 0

                llave_radio_hash = hashlib.sha256(
                    _llave_unica_bitacora(fila_sel.to_dict()).encode("utf-8")
                ).hexdigest()[:10]

                nuevo_estado = st.radio(
                    "2️⃣ Elige cómo cerró el pick:",
                    opciones_estado,
                    index=idx_radio,
                    horizontal=True,
                    key=f"radio_res_{idx_sel}_{llave_radio_hash}",
                )

                if st.button("💾 Guardar Resultado (CSV + Google Sheets)", type="primary", width="stretch"):
                    ok_c, msg_c = _actualizar_resultado_csv(
                        fecha=fila_sel.get("Fecha", ""),
                        competicion=fila_sel.get("Competicion", ""),
                        partido=fila_sel.get("Partido", ""),
                        mercado=fila_sel.get("Mercado", ""),
                        cuota=fila_sel.get("Cuota", ""),
                        decision_3p=fila_sel.get("Decision_3P", ""),
                        resultado=nuevo_estado,
                    )
                    ok_s, msg_s = _actualizar_resultado_google_sheets(
                        fecha=fila_sel.get("Fecha", ""),
                        competicion=fila_sel.get("Competicion", ""),
                        partido=fila_sel.get("Partido", ""),
                        mercado=fila_sel.get("Mercado", ""),
                        cuota=fila_sel.get("Cuota", ""),
                        decision_3p=fila_sel.get("Decision_3P", ""),
                        resultado=nuevo_estado,
                    )
                    if ok_s:
                        df_recarga, _ = _leer_bitacora_google_sheets()
                        if df_recarga is not None and not df_recarga.empty:
                            st.session_state["df_bitacora_gs"] = df_recarga.fillna("")

                    if ok_c and ok_s:
                        st.session_state["aviso_liquidacion"] = ("success", f"CSV: {msg_c} | Sheets: {msg_s}")
                        st.rerun()
                    elif ok_c and not ok_s:
                        st.session_state["aviso_liquidacion"] = (
                            "warning",
                            f"CSV: {msg_c} | Desincronización Sheets: {msg_s}",
                        )
                        st.rerun()
                    else:
                        st.error(f"CSV: {msg_c}")
                        if ok_s:
                            st.success(f"Sheets: {msg_s}")
                        else:
                            st.warning(f"Sheets: {msg_s}")

            st.divider()
            st.dataframe(df_vista, width="stretch", hide_index=True)
    else:
        st.info("Aún no hay registros en `datos/bitacora.csv` ni en Google Sheets.")