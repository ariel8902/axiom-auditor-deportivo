import asyncio
from datetime import datetime, timedelta, timezone
import html as html_lib
import io
import json
import os
import re
import time

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

from dotenv import load_dotenv
import edge_tts
from google import genai
from google.genai import types
from groq import Groq
from PIL import Image
import requests

from herramientas import (
    consultar_articulos_ley_local,
    normalizar_consulta_juridica,
)

try:
    from memoria_drive import (
        buscar_en_memoria_drive,
        guardar_acta_en_drive,
    )
except ImportError:
    def buscar_en_memoria_drive(consulta: str) -> str:
        return ""

    def guardar_acta_en_drive(*args, **kwargs):
        return None


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

cliente_gemini = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=25000),  # 25 s máx. por llamada
    )
    if GEMINI_API_KEY
    else None
)
cliente_groq = (
    Groq(
        api_key=GROQ_API_KEY,
        timeout=18.0,  # 18 s máx. por llamada
    )
    if GROQ_API_KEY
    else None
)

MODELOS_GEMINI_CANDIDATOS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
]

MODELOS_GROQ_CANDIDATOS = [
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]

_CACHE_MODELO_GEMINI: str | None = None
_CACHE_MODELO_GROQ: str | None = None

ZONA_HORARIA_COLOMBIA = timezone(timedelta(hours=-5))

DOMINIOS_JURIDICOS_OFICIALES = [
    "suin-juriscol.gov.co",
    "secretariasenado.gov.co",
    "corteconstitucional.gov.co",
    "consejodeestado.gov.co",
    "funcionpublica.gov.co",
    "procuraduria.gov.co",
    "mindefensa.gov.co",
    "ejercito.mil.co",
]

EQUIPOS_NBA_KEYWORDS = [
    "heat", "wizards", "cavaliers", "cavs", "bulls", "jazz", "blazers",
    "trail blazers", "lakers", "celtics", "warriors", "nuggets", "bucks",
    "knicks", "nets", "suns", "mavs", "mavericks", "clippers", "thunder",
    "rockets", "spurs", "pacers", "magic", "hawks", "hornets", "pistons",
    "raptors", "sixers", "76ers", "grizzlies", "pelicans", "kings",
    "timberwolves", "wolves", "atlanta", "boston", "brooklyn", "charlotte",
    "chicago", "cleveland", "dallas", "denver", "detroit", "golden state",
    "houston", "indiana", "los angeles", "memphis", "miami", "milwaukee",
    "minnesota", "new orleans", "new york", "oklahoma", "orlando",
    "philadelphia", "phoenix", "portland", "sacramento", "san antonio",
    "toronto", "utah", "washington",
]

EQUIPOS_FPC_KEYWORDS = [
    "betplay", "dimayor", "santa fe", "bucaramanga", "millonarios",
    "nacional", "atletico nacional", "atlético nacional", "america de cali",
    "américa de cali", "junior", "medellin", "medellín", "tolima",
    "once caldas", "deportivo cali", "pereira", "aguilas doradas",
    "águilas doradas", "pasto", "fortaleza", "alianza", "boyaca chico",
    "boyacá chicó", "patriotas", "envigado", "jaguares", "equidad",
    "llaneros", "union magdalena", "unión magdalena", "cucuta", "cúcuta",
]

EQUIPOS_FUTBOL_INT_KEYWORDS = [
    "futbol", "fútbol", "champions", "premier", "laliga", "la liga",
    "serie a", "bundesliga", "ligue 1", "libertadores", "sudamericana",
    "real madrid", "barcelona", "atletico", "atlético", "sevilla", "betis",
    "manchester", "liverpool", "arsenal", "chelsea", "tottenham", "aston villa",
    "coventry", "juventus", "inter", "internazionale", "torino", "milan",
    "napoli", "roma", "lazio", "bayern", "dortmund", "psg", "lille", "lorient",
    "nice", "lens", "river", "boca", "rosario", "racing", "independiente",
    "san lorenzo",
]


def _ahora_colombia() -> datetime:
    return datetime.now(ZONA_HORARIA_COLOMBIA)


def _clasificar_intencion_dinamica(
    consulta: str,
    contexto_visual: str = "",
    contexto_doc_usuario: str = "",
    forzar_web: bool = False,
    forzar_modo: str | None = None,
) -> dict:
    """
    Enrutador semántico 100 % dinámico y único punto de decisión de ALEIA.
    Decide por razonamiento contextual (sin listas estáticas de temas):
    - ruta: WEB_PURA | DRIVE_PURA | HIBRIDA | CONVERSACIONAL
    - es_codigo: bool (desarrollo/arquitectura de software)
    - solo_oficial_juridico: bool (normatividad/jurisprudencia oficial de Colombia)
    - query_web: consulta limpia optimizada para búsqueda en tiempo real
    """
    q_limpia = re.sub(r"[¿?¡!.,;:]", "", consulta.lower()).strip()

    saludos_puros = {
        "hola", "hola aleia", "buenos dias", "buenos días", "buenas tardes",
        "buenas noches", "como estas", "cómo estás", "que tal", "qué tal",
        "gracias", "muchas gracias", "ok", "listo", "perfecto", "entendido",
    }
    if not forzar_web and not contexto_visual and not contexto_doc_usuario and q_limpia in saludos_puros:
        return {
            "ruta": "CONVERSACIONAL",
            "usar_web": False,
            "usar_drive": False,
            "es_codigo": forzar_modo == "codigo",
            "solo_oficial_juridico": forzar_modo == "juridico",
            "query_web": "",
        }

    fecha_actual = _ahora_colombia().strftime("%Y-%m-%d")
    bloque_entrada = f"ORDEN DEL USUARIO: {consulta}"
    if contexto_visual:
        bloque_entrada += f"\nTEXTO/ENTIDADES EXTRAÍDAS DE IMAGEN ADJUNTA:\n{contexto_visual}"
    if contexto_doc_usuario:
        bloque_entrada += f"\nFRAGMENTO DE ARCHIVO/VIDEO ADJUNTO POR EL USUARIO:\n{contexto_doc_usuario[:1200]}"

    prompt_router = f"""Eres el Enrutador Cognitivo Único de ALEIA (Fecha actual: {fecha_actual}).
Analiza por contexto semántico la orden del usuario y cualquier adjunto (imagen/documento/video) para decidir cómo procesarla, SIN depender de palabras sueltas fuera de contexto.

Responde ÚNICAMENTE con un objeto JSON válido con estas 5 claves exactas:
1. "ruta": elige UNA de estas 4 opciones:
  - "WEB_PURA": El usuario pide buscar/verificar en internet/web, o pregunta por información externa, actual, en tiempo real, eventos, noticias, deportes, lesiones, precios, clima, horarios o hechos del mundo exterior (incluso si adjuntó una captura de pantalla para dar contexto). NO consulta archivos personales de Google Drive.
  - "DRIVE_PURA": El usuario pide consultar sus archivos internos, expedientes, carpetas locales, plantillas, radicados, PQRSD, investigaciones o documentos propios almacenados en Google Drive/local, sin requerir búsqueda abierta en internet.
  - "HIBRIDA": El usuario pide explícitamente cruzar o validar un documento/norma de su repositorio interno/Drive contra información actualizada en internet (o viceversa).
  - "CONVERSACIONAL": Solo charla casual, programación pura sin búsqueda externa, redacción creativa o análisis exclusivo de un archivo adjunto que no requiere consultar Drive ni buscar nada en internet.
2. "es_codigo": true ÚNICAMENTE si el usuario pide escribir, depurar, refactorizar o explicar código fuente de programación/software (Python, Streamlit, SQL, JS, etc.); false en cualquier otro caso (por ejemplo, "código disciplinario" o "código penal" es false).
3. "solo_oficial_juridico": true ÚNICAMENTE si la consulta requiere verificar leyes, decretos, sentencias o normatividad jurídica oficial de Colombia; false en cualquier otro tema.
4. "query_web": Si la ruta es WEB_PURA o HIBRIDA, redacta una consulta de búsqueda web precisa, limpia y directa (incluyendo entidades exactas extraídas de la imagen/texto y la fecha {fecha_actual} si aplica). Si no requiere web, deja "".
5. "motivo": explicación breve de 1 línea del porqué de la decisión."""

    decision = None

    if cliente_groq is not None:
        for modelo in MODELOS_GROQ_CANDIDATOS:
            try:
                comp = cliente_groq.chat.completions.create(
                    model=modelo,
                    messages=[
                        {"role": "system", "content": prompt_router},
                        {"role": "user", "content": bloque_entrada[:3500]},
                    ],
                    temperature=0.0,
                    max_tokens=320,
                    response_format={"type": "json_object"},
                )
                raw_json = (comp.choices[0].message.content or "").strip()
                if raw_json:
                    decision = json.loads(raw_json)
                    break
            except Exception:
                continue

    if decision is None and cliente_gemini is not None:
        for modelo in MODELOS_GEMINI_CANDIDATOS:
            try:
                resp = cliente_gemini.models.generate_content(
                    model=modelo,
                    contents=f"{prompt_router}\n\n{bloque_entrada[:3500]}",
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                raw_json = (resp.text or "").strip()
                if raw_json:
                    decision = json.loads(raw_json)
                    break
            except Exception:
                continue

    if not isinstance(decision, dict):
        pide_drive_explicito = bool(re.search(r"\b(google\s+drive|drive|sidae|pqrsd)\b", q_limpia))
        ruta_fb = "DRIVE_PURA" if pide_drive_explicito else ("CONVERSACIONAL" if (contexto_visual or contexto_doc_usuario) and not forzar_web else "WEB_PURA")
        decision = {
            "ruta": ruta_fb,
            "es_codigo": forzar_modo == "codigo",
            "solo_oficial_juridico": forzar_modo == "juridico",
            "query_web": f"{consulta} {contexto_visual}".strip(),
        }

    ruta = str(decision.get("ruta", "WEB_PURA")).upper().strip()
    if ruta not in {"WEB_PURA", "DRIVE_PURA", "HIBRIDA", "CONVERSACIONAL"}:
        ruta = "WEB_PURA"

    es_codigo = True if forzar_modo == "codigo" else (False if forzar_modo == "juridico" else bool(decision.get("es_codigo", False)))
    solo_juridico = True if forzar_modo == "juridico" else (False if forzar_modo == "codigo" else bool(decision.get("solo_oficial_juridico", False)))

    if forzar_web:
        ruta = "HIBRIDA" if ruta == "DRIVE_PURA" else "WEB_PURA"
        es_codigo = False

    usar_web = ruta in {"WEB_PURA", "HIBRIDA"}
    usar_drive = ruta in {"DRIVE_PURA", "HIBRIDA"}
    query_web = str(decision.get("query_web", "")).strip() or f"{consulta} {contexto_visual}".strip()

    return {
        "ruta": ruta,
        "usar_web": usar_web,
        "usar_drive": usar_drive,
        "es_codigo": es_codigo,
        "solo_oficial_juridico": solo_juridico,
        "query_web": query_web,
    }


def _preparar_contenido_gemini(prompt_texto: str, imagen: Image.Image | None = None) -> list:
    partes = [prompt_texto]
    if imagen is not None:
        buf = io.BytesIO()
        imagen_rgb = imagen.convert("RGB")
        imagen_rgb.save(buf, format="JPEG", quality=85)
        partes.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
    return partes


def _extraer_contexto_visual_para_busqueda(consulta: str, imagen: Image.Image | None) -> str:
    """Lee primero la imagen adjunta para extraer entidades, texto, fechas o temas clave antes de enrutar."""
    global _CACHE_MODELO_GEMINI
    if imagen is None or cliente_gemini is None:
        return ""

    prompt_vision_rapida = (
        "Extrae únicamente en máximo 5 líneas planas los datos literales visibles en esta imagen "
        "(sin importar si es deportiva, jurídica, financiera, técnica o informativa): "
        "1) Tema, categoría o competencia visible. "
        "2) Nombres propios, equipos, entidades, radicados o títulos exactos visibles. "
        "3) Fechas, horas o cifras relevantes visibles en la imagen. "
        "No des opiniones ni explicaciones.\n"
        f"Intención del usuario: {consulta}"
    )
    contenido = _preparar_contenido_gemini(prompt_vision_rapida, imagen)
    candidatos = ([_CACHE_MODELO_GEMINI] if _CACHE_MODELO_GEMINI else []) + [
        m for m in MODELOS_GEMINI_CANDIDATOS if m != _CACHE_MODELO_GEMINI
    ]
    for modelo in candidatos:
        try:
            resp = cliente_gemini.models.generate_content(
                model=modelo,
                contents=contenido,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=1024),
            )
            txt = (resp.text or "").strip()
            if txt:
                _CACHE_MODELO_GEMINI = modelo
                return txt
        except Exception:
            continue
    return ""


def _extraer_contexto_video_gemini(consulta: str, ruta_video: str | None) -> str:
    """Sube el video temporal a Gemini Files API, espera procesamiento y extrae audio + eventos visuales."""
    global _CACHE_MODELO_GEMINI
    if not ruta_video or not os.path.exists(ruta_video) or cliente_gemini is None:
        return ""

    archivo_remoto = None
    try:
        archivo_remoto = cliente_gemini.files.upload(file=ruta_video)
        espera_seg = 0
        while getattr(archivo_remoto.state, "name", "") == "PROCESSING" and espera_seg < 45:
            time.sleep(2)
            espera_seg += 2
            archivo_remoto = cliente_gemini.files.get(name=archivo_remoto.name)

        if getattr(archivo_remoto.state, "name", "") != "ACTIVE":
            return f"[Aviso: El video no pudo procesarse a tiempo en Gemini (estado: {archivo_remoto.state}).]"

        prompt_video = (
            "Analiza detalladamente este video (tanto el audio hablado como lo que ocurre en pantalla/texto visible). "
            "Extrae de forma literal y cronológica: "
            "1) Transcripción o resumen fiel de lo que se dice en el audio. "
            "2) Todo texto, cifras, pantallas, nombres, fechas o acciones relevantes visibles en el video. "
            "No inventes datos que no aparezcan en el archivo.\n"
            f"Orden del usuario: {consulta}"
        )

        candidatos = ([_CACHE_MODELO_GEMINI] if _CACHE_MODELO_GEMINI else []) + [
            m for m in MODELOS_GEMINI_CANDIDATOS if m != _CACHE_MODELO_GEMINI
        ]
        for modelo in candidatos:
            try:
                resp = cliente_gemini.models.generate_content(
                    model=modelo,
                    contents=[archivo_remoto, prompt_video],
                    config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=2048),
                )
                txt = (resp.text or "").strip()
                if txt:
                    _CACHE_MODELO_GEMINI = modelo
                    return txt
            except Exception:
                continue
        return "[Aviso: Ningún modelo Gemini pudo analizar el video en este momento.]"
    except Exception as e:
        return f"[Error procesando video: {e}]"
    finally:
        if archivo_remoto is not None:
            try:
                cliente_gemini.files.delete(name=archivo_remoto.name)
            except Exception:
                pass


def _extraer_fechas_en_texto(texto: str) -> list[datetime]:
    """Detecta fechas explícitas YYYY-MM-DD, DD/MM/YYYY o '12 de diciembre de 2026' en consulta o imagen."""
    fechas = []
    for m in re.finditer(r"\b(202\d)-(\d{1,2})-(\d{1,2})\b", texto):
        try:
            fechas.append(datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=ZONA_HORARIA_COLOMBIA))
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](202\d)\b", texto):
        try:
            fechas.append(datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)), tzinfo=ZONA_HORARIA_COLOMBIA))
        except ValueError:
            pass

    meses_es = {
        "enero": 1, "ene": 1, "febrero": 2, "feb": 2, "marzo": 3, "mar": 3,
        "abril": 4, "abr": 4, "mayo": 5, "may": 5, "junio": 6, "jun": 6,
        "julio": 7, "jul": 7, "agosto": 8, "ago": 8, "septiembre": 9, "sep": 9,
        "octubre": 10, "oct": 10, "noviembre": 11, "nov": 11, "diciembre": 12, "dic": 12,
    }
    for m in re.finditer(r"\b(\d{1,2})\s+(?:de\s+)?([a-záéíóú]+)\s+(?:de\s+|del\s+)?(202\d)\b", texto.lower()):
        mes_num = meses_es.get(m.group(2))
        if mes_num:
            try:
                fechas.append(datetime(int(m.group(3)), mes_num, int(m.group(1)), tzinfo=ZONA_HORARIA_COLOMBIA))
            except ValueError:
                pass
    return fechas


def _extraer_lesiones_oficiales_espn_summary(url_base: str, event_id: str, nombre_partido: str) -> str:
    """
    Consulta el endpoint JSON oficial /summary?event={event_id} de ESPN (NBA y Fútbol).
    Cada jugador lesionado viene estrictamente amarrado al equipo oficial del partido,
    eliminando por completo cualquier cruce de plantillas entre equipos.
    """
    if not event_id:
        return ""
    try:
        resp = requests.get(f"{url_base}/summary?event={event_id}", timeout=6)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        lineas = [f"=== REPORTE OFICIAL DE LESIONES POR PARTIDO (ESPN API — {nombre_partido} | ID {event_id}) ==="]

        # Sede oficial
        venue = data.get("gameInfo", {}).get("venue", {})
        venue_name = venue.get("fullName", "")
        venue_city = venue.get("address", {}).get("city", "")
        if venue_name:
            lineas.append(f"Sede oficial: {venue_name}{f' ({venue_city})' if venue_city else ''}")

        bloques_lesiones = data.get("injuries", [])
        hay_lesiones = False
        for grupo_equipo in bloques_lesiones:
            equipo_nombre = grupo_equipo.get("team", {}).get("displayName", "Equipo")
            lista_jugadores = grupo_equipo.get("injuries", [])
            lineas.append(f"* {equipo_nombre}:")
            if not lista_jugadores:
                lineas.append("  - Sin jugadores reportados en el parte oficial.")
                continue
            for inj in lista_jugadores:
                hay_lesiones = True
                atleta = inj.get("athlete", {})
                nombre_jug = atleta.get("displayName") or atleta.get("fullName") or ""
                pos = atleta.get("position", {}).get("abbreviation", "")
                estado = inj.get("status", "")
                detalles = inj.get("details", {})
                tipo_lesion = detalles.get("type", "")
                detalle_txt = detalles.get("detail", "")
                retorno = detalles.get("returnDate", "")
                comentario = inj.get("shortComment") or inj.get("longComment") or ""

                info_diag = " - ".join(x for x in [tipo_lesion, detalle_txt] if x)
                extras = []
                if pos:
                    extras.append(f"Pos: {pos}")
                if info_diag:
                    extras.append(f"Motivo: {info_diag}")
                if retorno:
                    extras.append(f"Retorno est.: {retorno}")
                if comentario and not info_diag:
                    extras.append(comentario[:140])

                if nombre_jug:
                    lineas.append(f"  - {nombre_jug} | Estado: {estado} | {' | '.join(extras)}")

        if not hay_lesiones and not bloques_lesiones:
            lineas.append("  - El endpoint oficial del partido aún no publica lista nominal de lesionados para este encuentro.")

        return "\n".join(lineas)
    except Exception:
        return ""


def _obtener_marcadores_deportivos_en_vivo(consulta: str) -> str:
    """Complemento directo a las APIs públicas de ESPN (calendario/marcadores + summary oficial + noticias)."""
    q = consulta.lower()
    ligas = []

    palabras_nba = ["nba", "baloncesto", "basket"] + EQUIPOS_NBA_KEYWORDS
    if any(k in q for k in palabras_nba):
        ligas.append(("NBA", "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"))

    if "wnba" in q:
        ligas.append(("WNBA", "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba"))

    palabras_futbol = EQUIPOS_FPC_KEYWORDS + EQUIPOS_FUTBOL_INT_KEYWORDS
    if any(k in q for k in palabras_futbol):
        ligas.extend(
            [
                ("Liga BetPlay Colombia", "https://site.api.espn.com/apis/site/v2/sports/soccer/col.1"),
                ("Liga Profesional Argentina", "https://site.api.espn.com/apis/site/v2/sports/soccer/arg.1"),
                ("UEFA Champions League", "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions"),
                ("Premier League", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1"),
                ("LaLiga España", "https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1"),
                ("Serie A Italia", "https://site.api.espn.com/apis/site/v2/sports/soccer/ita.1"),
                ("Bundesliga Alemania", "https://site.api.espn.com/apis/site/v2/sports/soccer/ger.1"),
                ("Ligue 1 Francia", "https://site.api.espn.com/apis/site/v2/sports/soccer/fra.1"),
            ]
        )

    if not ligas:
        return ""

    ahora_col = _ahora_colombia()
    fechas_map: dict[str, tuple[str, datetime]] = {}

    for dt_ext in _extraer_fechas_en_texto(consulta):
        clave = dt_ext.strftime("%Y%m%d")
        fechas_map[clave] = ("FECHA DETECTADA", dt_ext)

    if any(w in q for w in ["ayer", "anoche", "histórico", "historico", "pronostico", "pronóstico", "cumplieron", "resultado"]):
        dt_ayer = ahora_col - timedelta(days=1)
        fechas_map[dt_ayer.strftime("%Y%m%d")] = ("AYER", dt_ayer)

    if not fechas_map or "hoy" in q:
        fechas_map[ahora_col.strftime("%Y%m%d")] = ("HOY", ahora_col)

    equipos_mencionados = [
        kw for kw in (EQUIPOS_NBA_KEYWORDS + EQUIPOS_FPC_KEYWORDS + EQUIPOS_FUTBOL_INT_KEYWORDS)
        if kw in q and kw not in {"futbol", "fútbol", "nba", "betplay", "dimayor", "premier", "laliga", "serie a", "bundesliga", "ligue 1", "champions"}
    ]
    reporte = []
    eventos_para_summary: list[tuple[str, str, str]] = []

    for _, (etiqueta_fecha, dt_ref) in fechas_map.items():
        fecha_param = dt_ref.strftime("%Y%m%d")
        fecha_legible = dt_ref.strftime("%Y-%m-%d")
        for nombre_liga, url_base in ligas:
            try:
                url = f"{url_base}/scoreboard?dates={fecha_param}"
                resp = requests.get(url, timeout=6)
                if resp.status_code == 200:
                    data = resp.json()
                    eventos = data.get("events", [])
                    if eventos:
                        reporte.append(
                            f"=== ESPN CALENDARIO / MARCADORES ({nombre_liga} — {etiqueta_fecha} {fecha_legible}) ==="
                        )
                        for ev in eventos:
                            ev_id = str(ev.get("id", ""))
                            nombre = ev.get("name", "")
                            fecha_ev = ev.get("date", "")
                            estado = ev.get("status", {}).get("type", {}).get("detail", "")
                            comp = ev.get("competitions", [{}])[0]
                            venue_ev = comp.get("venue", {}).get("fullName", "")
                            notas = [n.get("headline", "") for n in comp.get("notes", []) if n.get("headline")]
                            nota_txt = f" | Nota oficial: {'; '.join(notas)}" if notas else ""
                            sede_txt = f" | Sede: {venue_ev}" if venue_ev else ""
                            competidores = comp.get("competitors", [])
                            marcador_txt = " vs ".join(
                                f"{c.get('team', {}).get('displayName', '')} ({c.get('homeAway', '')}): {c.get('score', '0')}"
                                for c in competidores
                            )
                            reporte.append(f"- {nombre} ({fecha_ev}) | {marcador_txt} | Estado: {estado}{sede_txt}{nota_txt}")

                            if ev_id:
                                nombre_low = nombre.lower()
                                if equipos_mencionados and any(eq in nombre_low for eq in equipos_mencionados):
                                    eventos_para_summary.append((url_base, ev_id, nombre))
                                elif not equipos_mencionados and nombre_liga == "NBA":
                                    eventos_para_summary.append((url_base, ev_id, nombre))
            except Exception:
                continue

    # Consulta directa al endpoint oficial /summary?event={id} para NBA y Fútbol detectado
    limite_summary = 3 if equipos_mencionados else 5
    for url_base, ev_id, nombre_ev in eventos_para_summary[:limite_summary]:
        bloque_lesiones_oficial = _extraer_lesiones_oficiales_espn_summary(url_base, ev_id, nombre_ev)
        if bloque_lesiones_oficial:
            reporte.append(bloque_lesiones_oficial)

    for nombre_liga, url_base in ligas[:2]:
        try:
            resp_news = requests.get(f"{url_base}/news?limit=8", timeout=5)
            if resp_news.status_code == 200:
                articulos = resp_news.json().get("articles", [])
                if articulos:
                    reporte.append(f"=== ESPN NOTICIAS OFICIALES RECIENTES ({nombre_liga}) ===")
                    for art in articulos:
                        tit = art.get("headline", "")
                        desc = art.get("description", "")
                        if tit:
                            reporte.append(f"- {tit}: {desc}")
        except Exception:
            continue

    return "\n".join(reporte)


def _limpiar_raw_content_web(raw_txt: str, max_chars: int = 2600) -> str:
    """
    Convierte Markdown/HTML crudo de Tavily (include_raw_content=True) en líneas legibles
    conservando intactas las columnas de nombres propios en tablas deportivas.
    """
    if not raw_txt:
        return ""
    txt = html_lib.unescape(raw_txt)
    if "<tr" in txt.lower():
        filas = re.findall(r"<tr[^>]*>(.*?)</tr>", txt, flags=re.IGNORECASE | re.DOTALL)
        lineas_tabla = []
        for fila in filas:
            celdas = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", fila, flags=re.IGNORECASE | re.DOTALL)
            celdas_limpias = [
                re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip()
                for c in celdas
            ]
            celdas_limpias = [c for c in celdas_limpias if c]
            if celdas_limpias:
                lineas_tabla.append(" | ".join(celdas_limpias))
        if lineas_tabla:
            return "\n".join(lineas_tabla)[:max_chars]

    txt = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", txt)
    txt = re.sub(r"<[^>]+>", " ", txt)
    lineas = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines()]
    lineas = [ln for ln in lineas if ln and len(ln) > 2]
    return "\n".join(lineas)[:max_chars]


def _buscar_google_grounding_respaldo(consulta: str, solo_oficial_juridico: bool = False) -> str:
    """Búsqueda directa con Google Search Grounding nativo de Gemini para hechos en tiempo real."""
    if cliente_gemini is None:
        return ""

    fecha_actual = _ahora_colombia().strftime("%Y-%m-%d %H:%M COT")
    foco_juridico = (
        "Prioriza fuentes oficiales de Colombia (suin-juriscol.gov.co, secretariasenado.gov.co, "
        "corteconstitucional.gov.co, consejodeestado.gov.co, funcionpublica.gov.co, ejercito.mil.co). "
        if solo_oficial_juridico
        else ""
    )
    prompt_busqueda = (
        f"Fecha y hora actual: {fecha_actual} (Colombia). {foco_juridico}"
        "Busca en Google en tiempo real información verificable y actual sobre la siguiente consulta. "
        "Entrega únicamente hechos objetivos, cifras, nombres propios, reportes oficiales, fechas y detalles verificados encontrados en la web, sin especular ni mezclar plantillas de otros equipos:\n\n"
        f"{consulta}"
    )

    for modelo in MODELOS_GEMINI_CANDIDATOS:
        try:
            resp = cliente_gemini.models.generate_content(
                model=modelo,
                contents=prompt_busqueda,
                config=types.GenerateContentConfig(
                    temperature=0.05,
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                ),
            )
            texto = (resp.text or "").strip()
            if not texto:
                continue

            fuentes_urls = []
            try:
                cand = resp.candidates[0] if resp.candidates else None
                gm = getattr(cand, "grounding_metadata", None)
                chunks = getattr(gm, "grounding_chunks", None) or []
                for ch in chunks[:6]:
                    web_info = getattr(ch, "web", None)
                    uri = getattr(web_info, "uri", "")
                    titulo = getattr(web_info, "title", "")
                    if uri:
                        fuentes_urls.append(f"- {titulo or 'Fuente Google'}: {uri}")
            except Exception:
                pass

            bloque_fuentes = "\n".join(fuentes_urls) if fuentes_urls else "- Verificado mediante Google Search Grounding"
            return (
                f"🌐 **Evidencia Web en Tiempo Real (Google Search Grounding):**\n{texto}\n\n"
                f"**Fuentes citadas:**\n{bloque_fuentes}"
            )
        except Exception:
            continue

    return ""


def _construir_query_web_limpia(consulta: str, fecha_actual: str, solo_oficial_juridico: bool) -> str:
    if solo_oficial_juridico:
        filtro_sitios = " OR ".join(f"site:{d}" for d in DOMINIOS_JURIDICOS_OFICIALES[:4])
        return f"{consulta} ({filtro_sitios}) Colombia"

    q_low = consulta.lower()

    # 1. Especializado NBA
    es_injury_nba = (
        any(k in q_low for k in ["nba"] + EQUIPOS_NBA_KEYWORDS)
        and any(w in q_low for w in ["injury", "lesion", "lesión", "bajas", "out", "questionable", "reporte"])
    )
    if es_injury_nba:
        base = consulta if fecha_actual in consulta else f"{consulta} {fecha_actual}"
        return (
            f"{base} (site:cbssports.com/nba/injuries OR site:rotowire.com OR site:nba.com) "
            "-site:statz.ai -site:espn.com/nba/game"
        )

    # 2. Especializado Fútbol Colombiano (Liga BetPlay / Dimayor)
    es_futbol_col = any(k in q_low for k in EQUIPOS_FPC_KEYWORDS)
    if es_futbol_col:
        base = consulta if fecha_actual in consulta else f"{consulta} {fecha_actual}"
        return (
            f"{base} (convocados OR bajas OR lesionados OR sancionados OR Dimayor OR final) "
            "(site:winsports.co OR site:futbolred.com OR site:antena2.com OR site:dimayor.com.co OR site:as.com/colombia)"
        )

    # 3. Especializado Fútbol Internacional (Premier, LaLiga, Serie A, Champions, etc.)
    es_futbol_int = any(k in q_low for k in EQUIPOS_FUTBOL_INT_KEYWORDS)
    if es_futbol_int:
        base = consulta if fecha_actual in consulta else f"{consulta} {fecha_actual}"
        return (
            f"{base} (injuries OR team news OR lineup OR bajas OR lesionados OR convocados) "
            "(site:sportsgambler.com OR site:premierleague.com OR site:besoccer.com OR site:marca.com OR site:as.com)"
        )

    return f"{consulta} ({fecha_actual})" if fecha_actual not in consulta else consulta



DOMINIOS_DEPORTIVOS_OFICIALES = [
 "nba.com","espn.com","espn.com.co","cbssports.com","rotowire.com",
 "premierleague.com","laliga.com","uefa.com","legaseriea.it","bundesliga.com","ligue1.com",
 "fifa.com","conmebol.com","dimayor.com.co","winsports.co","futbolred.com","antena2.com",
 "bbc.com","bbc.co.uk","skysports.com","theathletic.com","reuters.com","apnews.com",
 "theguardian.com","marca.com","as.com","gazzetta.it","lequipe.fr","kicker.de",
 "euroleaguebasketball.net","fiba.basketball","acb.com",
]
def _dominio_deportivo_ok(url):
    u=(url or "").lower()
    return any(d in u for d in DOMINIOS_DEPORTIVOS_OFICIALES)

def _buscar_web_tiempo_real(consulta: str, solo_oficial_juridico: bool = False, max_resultados: int = 6) -> str:
    """Motor web combinado: ESPN API + Summary Oficial + Tavily + DuckDuckGo + Google Search Grounding."""
    bloques = []
    fecha_actual = _ahora_colombia().strftime("%Y-%m-%d")

    if not solo_oficial_juridico:
        marcadores_vivos = _obtener_marcadores_deportivos_en_vivo(consulta)
        if marcadores_vivos:
            bloques.append(marcadores_vivos)

    query_busqueda = _construir_query_web_limpia(consulta, fecha_actual, solo_oficial_juridico)
    web_obtenida = False

    # 1. Primario: Tavily API con extracción completa de tablas (include_raw_content=True)
    if TAVILY_API_KEY:
        try:
            payload = {
                "api_key": TAVILY_API_KEY,
                "query": query_busqueda[:380],
                "search_depth": "advanced",
                "include_raw_content": True,
                "max_results": max_resultados,
            }
            if solo_oficial_juridico:
                payload["include_domains"] = DOMINIOS_JURIDICOS_OFICIALES
            else:
                payload["include_domains"] = DOMINIOS_DEPORTIVOS_OFICIALES
                payload["exclude_domains"] = ["statz.ai","x.com","twitter.com","tiktok.com","instagram.com","facebook.com","reddit.com"]
            r = requests.post("https://api.tavily.com/search", json=payload, timeout=12)
            if r.status_code == 200:
                resultados_tavily = r.json().get("results", [])
                resultados_tavily=[r for r in resultados_tavily if _dominio_deportivo_ok(r.get("url",""))]
                if resultados_tavily:
                    web_obtenida = True
                    for idx, item in enumerate(resultados_tavily):
                        url_item = item.get("url", "")
                        titulo_item = item.get("title", "")
                        cuerpo = item.get("content", "")
                        raw_item = item.get("raw_content", "") if idx < 3 else ""
                        detalle_tabla = _limpiar_raw_content_web(raw_item, max_chars=2400) if raw_item else ""
                        bloque_item = f"🌐 **Fuente Web Tavily ({url_item}):** {titulo_item}\n{cuerpo}"
                        if detalle_tabla:
                            bloque_item += f"\n--- TABLA / TEXTO COMPLETO DE LA FUENTE ---\n{detalle_tabla}"
                        bloques.append(bloque_item)
        except Exception:
            pass

    # 2. Secundario: DuckDuckGo Search
    if not web_obtenida:
        try:
            with DDGS() as ddgs:
                resultados_ddgs = list(ddgs.text(query_busqueda[:280], region="co-es", max_results=max_resultados))
                resultados_ddgs=[r for r in resultados_ddgs if _dominio_deportivo_ok(r.get("href",""))]
                if resultados_ddgs:
                    web_obtenida = True
                    for res in resultados_ddgs:
                        bloques.append(
                            f"🌐 **Fuente Web ({res.get('href', '')}):** {res.get('title', '')}\n{res.get('body', '')}"
                        )
        except Exception:
            pass

    # 3. Respaldo Garantizado: Google Search Grounding nativo de Gemini
    if not web_obtenida and solo_oficial_juridico:
        respaldo_google = _buscar_google_grounding_respaldo(query_busqueda, solo_oficial_juridico=solo_oficial_juridico)
        if respaldo_google:
            web_obtenida = True
            bloques.append(respaldo_google)

    if not bloques:
        return "[Aviso técnico: No se obtuvieron resultados externos en tiempo real para esta consulta.]"

    return "\n\n".join(bloques)


def _obtener_candidatos_groq_dinamicos() -> list[str]:
    candidatos = ([_CACHE_MODELO_GROQ] if _CACHE_MODELO_GROQ else []) + [
        m for m in MODELOS_GROQ_CANDIDATOS if m != _CACHE_MODELO_GROQ
    ]
    if cliente_groq is not None:
        try:
            modelos_api = [
                m.id
                for m in cliente_groq.models.list().data
                if "whisper" not in m.id.lower() and "guard" not in m.id.lower() and "tts" not in m.id.lower()
            ]
            for mid in modelos_api:
                if mid not in candidatos:
                    candidatos.append(mid)
        except Exception:
            pass
    return candidatos


def _llamar_groq(prompt_sistema: str, prompt_usuario: str, temperatura: float = 0.1) -> str:
    global _CACHE_MODELO_GROQ
    if cliente_groq is None:
        return "[Error: GROQ_API_KEY no configurada en .env]"

    candidatos = _obtener_candidatos_groq_dinamicos()
    ultimo_error = ""
    for modelo in candidatos:
        try:
            comp = cliente_groq.chat.completions.create(
                model=modelo,
                messages=[
                    {"role": "system", "content": prompt_sistema},
                    {"role": "user", "content": prompt_usuario[:13500]},
                ],
                temperature=temperatura,
                max_tokens=2048,
            )
            texto = (comp.choices[0].message.content or "").strip()
            if texto:
                _CACHE_MODELO_GROQ = modelo
                return texto
        except Exception as e:
            ultimo_error = f"{modelo}: {e}"
            continue

    return f"[Error en Groq (ningún modelo respondió): {ultimo_error}]"


def _llamar_gemini(prompt_texto: str, imagen: Image.Image | None = None, temperatura: float = 0.15) -> str:
    """Usa modelos vigentes de Gemini y conmuta rápido a Groq si alguno falla."""
    global _CACHE_MODELO_GEMINI
    errores_gemini = []

    if cliente_gemini is not None:
        contenido = _preparar_contenido_gemini(prompt_texto, imagen)
        candidatos = ([_CACHE_MODELO_GEMINI] if _CACHE_MODELO_GEMINI else []) + [
            m for m in MODELOS_GEMINI_CANDIDATOS if m != _CACHE_MODELO_GEMINI
        ]
        for modelo in candidatos:
            try:
                resp = cliente_gemini.models.generate_content(
                    model=modelo,
                    contents=contenido,
                    config=types.GenerateContentConfig(temperature=temperatura),
                )
                texto = (resp.text or "").strip()
                if texto:
                    _CACHE_MODELO_GEMINI = modelo
                    return texto
            except Exception as e:
                errores_gemini.append(f"{modelo}: {e}")
                continue
    else:
        errores_gemini.append("GEMINI_API_KEY no configurada")

    if cliente_groq is not None:
        aviso_imagen = (
            "\n[Nota técnica: El motor primario de visión/texto tuvo indisponibilidad temporal; "
            "responde estrictamente con el texto y evidencia provistos sin inventar contenido visual.]"
            if imagen is not None
            else ""
        )
        respuesta_respaldo = _llamar_groq(
            prompt_sistema=(
                "Actúas como motor de contingencia de ALEIA ante indisponibilidad temporal del motor primario. "
                "Cumple estrictamente todas las reglas del prompt del usuario sin alucinar ningún dato."
            ),
            prompt_usuario=prompt_texto[:12000] + aviso_imagen,
            temperatura=temperatura,
        )
        if not respuesta_respaldo.startswith("[Error"):
            return respuesta_respaldo

    resumen_err = " | ".join(errores_gemini[:2])
    return f"[Error en Gemini ({resumen_err}) y sin respaldo disponible]"


def transcribir_audio_groq(audio_bytes: bytes, nombre_archivo: str = "comando.wav") -> str:
    if cliente_groq is None:
        return "[Error: GROQ_API_KEY no configurada en .env]"
    try:
        archivo_mem = io.BytesIO(audio_bytes)
        archivo_mem.name = nombre_archivo
        transcripcion = cliente_groq.audio.transcriptions.create(
            file=archivo_mem,
            model="whisper-large-v3-turbo",
            language="es",
            response_format="text",
        )
        return str(transcripcion).strip()
    except Exception as e:
        return f"[Error transcribiendo audio: {e}]"


def _limpiar_texto_para_voz(texto: str) -> str:
    limpio = re.sub(r"```[\s\S]*?```", " Se adjunta bloque de código completo en pantalla. ", texto)
    limpio = re.sub(r"`([^`]+)`", r"\1", limpio)
    limpio = re.sub(r"https?://\S+", " enlace en pantalla ", limpio)
    limpio = re.sub(r"[#*_~>|]", " ", limpio)
    limpio = re.sub(r"\s+", " ", limpio).strip()
    if len(limpio) > 1600:
        limpio = limpio[:1600] + ". Revisa el resto del dictamen completo en pantalla."
    return limpio


async def _generar_audio_edge_async(texto: str, voz: str = "es-CO-SalomeNeural") -> bytes:
    comunicador = edge_tts.Communicate(texto, voz)
    audio_data = bytearray()
    async for chunk in comunicador.stream():
        if chunk["type"] == "audio":
            audio_data.extend(chunk["data"])
    return bytes(audio_data)


def sintetizar_voz_aleia(texto: str) -> bytes | None:
    texto_hablado = _limpiar_texto_para_voz(texto)
    if not texto_hablado:
        return None

    voces = ["es-CO-SalomeNeural", "es-MX-DaliaNeural"]
    for voz in voces:
        try:
            loop = asyncio.new_event_loop()
            try:
                audio_bytes = loop.run_until_complete(
                    asyncio.wait_for(_generar_audio_edge_async(texto_hablado, voz=voz), timeout=8.0)
                )
            finally:
                loop.close()
            if audio_bytes and len(audio_bytes) > 500:
                return audio_bytes
        except Exception:
            continue
    return None


def ejecutar_consejo_aleia(
    consulta: str,
    contexto_documento: str = "",
    imagen: Image.Image | None = None,
    historial: list[dict] | None = None,
    forzar_modo: str | None = None,
    forzar_web: bool = False,
    ruta_video: str | None = None,
    modo_rapido_axiom: bool = False,
) -> dict:
    fecha_hoy = _ahora_colombia().strftime("%Y-%m-%d %H:%M COT")
    historial = historial or []

    # ==========================================================================
    # 1. EXTRACCIÓN MULTIMODAL PREVIA (VIDEO / IMAGEN ADJUNTA)
    # ==========================================================================
    contexto_video_extraido = ""
    if ruta_video:
        contexto_video_extraido = _extraer_contexto_video_gemini(consulta, ruta_video)
        if contexto_video_extraido:
            contexto_documento = (
                f"{contexto_documento}\n\n"
                f"=== ANÁLISIS AUDIOVISUAL DEL VIDEO ADJUNTO ===\n"
                f"{contexto_video_extraido}"
            ).strip()

    contexto_visual_extraido = ""
    if imagen is not None:
        contexto_visual_extraido = _extraer_contexto_visual_para_busqueda(consulta, imagen)

    tiene_adjunto_usuario = bool(contexto_documento.strip()) or (imagen is not None) or bool(ruta_video)

    resumen_historial = ""
    if historial:
        ultimos = historial[-6:]
        lineas_hist = []
        for m in ultimos:
            rol = "USUARIO" if m.get("role") == "user" else "ALEIA"
            contenido_corto = (m.get("content") or "")[:800]
            lineas_hist.append(f"[{rol}]: {contenido_corto}")
        resumen_historial = "\n".join(lineas_hist)

    # ==========================================================================
    # 2. ENRUTAMIENTO COGNITIVO ÚNICO (VÍA DIRECTA SI VIENE DESDE AXIOM)
    # ==========================================================================
    if modo_rapido_axiom:
        decision_ruta = {
            "ruta": "WEB_PURA",
            "usar_web": True,
            "usar_drive": False,
            "es_codigo": False,
            "solo_oficial_juridico": False,
            "query_web": consulta.strip(),
        }
    else:
        decision_ruta = _clasificar_intencion_dinamica(
            consulta=consulta,
            contexto_visual=contexto_visual_extraido,
            contexto_doc_usuario=contexto_documento,
            forzar_web=forzar_web,
            forzar_modo=forzar_modo,
        )

    ruta_tipo = decision_ruta["ruta"]
    usar_web = decision_ruta["usar_web"]
    usar_drive = decision_ruta["usar_drive"]
    es_codigo = decision_ruta["es_codigo"]
    solo_oficial_juridico = decision_ruta["solo_oficial_juridico"]
    query_web_optima = decision_ruta["query_web"]

    # ==========================================================================
    # 3. EJECUCIÓN SELECTIVA DE FUENTES (SIN CONTAMINAR WEB CON DRIVE NI VICEVERSA)
    # ==========================================================================
    contexto_drive = ""
    if usar_drive and not es_codigo:
        consulta_drive = f"{consulta} {contexto_visual_extraido}".strip()
        try:
            contexto_drive = buscar_en_memoria_drive(consulta_drive)
        except Exception:
            contexto_drive = ""

        if contexto_drive:
            contexto_documento = (
                f"{contexto_documento}\n\n"
                f"=== MEMORIA INSTITUCIONAL GOOGLE DRIVE (ALEIA_Cerebro_Drive) ===\n"
                f"{contexto_drive}"
            ).strip()

    datos_vivos = ""
    ruta_usada = ""

    if es_codigo and not forzar_web:
        ruta_usada = "💻 Modo Código (Arquitectura y Desarrollo Completo)"
        datos_vivos = "Modo Código activado: se exige entrega de archivos completos de principio a fin sin fragmentos."
    elif ruta_tipo == "CONVERSACIONAL" and not usar_web and not usar_drive:
        ruta_usada = (
            "🎬 Ruta Multimodal Local (Análisis directo de archivo/imagen/video adjunto)"
            if tiene_adjunto_usuario
            else "💬 Conversación General (Sin búsqueda externa innecesaria)"
        )
        datos_vivos = ""
    else:
        bloques_evidencia = []

        if usar_drive:
            local_hits = consultar_articulos_ley_local(f"{consulta} {contexto_visual_extraido}".strip())
            if contexto_drive:
                bloques_evidencia.append("=== HALLAZGOS EN GOOGLE DRIVE ===\n" + contexto_drive)
            if local_hits:
                bloques_evidencia.append("=== NORMATIVIDAD LOCAL (normatividad/) ===\n" + local_hits)

        if usar_web:
            evidencia_web = _buscar_web_tiempo_real(
                query_web_optima,
                solo_oficial_juridico=solo_oficial_juridico,
                max_resultados=6,
            )
            if evidencia_web:
                bloques_evidencia.append(evidencia_web)

        if ruta_tipo == "DRIVE_PURA" and not bloques_evidencia:
            evidencia_web_fallback = _buscar_web_tiempo_real(
                query_web_optima,
                solo_oficial_juridico=solo_oficial_juridico,
                max_resultados=5,
            )
            if evidencia_web_fallback:
                bloques_evidencia.append(evidencia_web_fallback)
                ruta_usada = "🔄 Escalado Automático: Sin hallazgos en Drive -> Búsqueda Web en Tiempo Real"

        if not ruta_usada:
            if ruta_tipo == "HIBRIDA":
                ruta_usada = "☁️+🌐 Ruta Híbrida: Memoria Google Drive + Web en Tiempo Real"
            elif ruta_tipo == "DRIVE_PURA":
                ruta_usada = "☁️ Ruta Documental: Memoria Google Drive / Normatividad Local"
            else:
                prefijo_visual = "👁️+🌐 " if contexto_visual_extraido else ("🎬+🌐 " if ruta_video else "🌐 ")
                ruta_usada = f"{prefijo_visual}Ruta Web Dinámica en Tiempo Real (Cero contaminación local)"

        datos_vivos = "\n\n".join(bloques_evidencia)

    if ruta_usada.startswith("💬 Conversación General") and not tiene_adjunto_usuario:
        prompt_charla = (
            f"Fecha y hora actual: {fecha_hoy}.\n"
            "Eres ALEIA, un asistente personal y profesional directo, inteligente y cercano. "
            "Responde al grano en español natural desde la primera palabra, sin encabezados protocolarios.\n\n"
            f"HISTORIAL RECIENTE:\n{resumen_historial if resumen_historial else 'Sin historial previo.'}\n\n"
            f"MENSAJE DEL USUARIO:\n{consulta}"
        )
        respuesta_directa = _llamar_gemini(prompt_charla, imagen=None, temperatura=0.25)
        return {
            "veredicto": respuesta_directa,
            "analista": "Modo conversación directa (sin invocación de auditoría web/normativa).",
            "fiscal": "No requerido para conversación general.",
            "datos_vivos": "",
            "ruta_usada": ruta_usada,
        }

    regla_cero_alucinacion = (
        f"FECHA Y HORA ACTUAL DEL SISTEMA: {fecha_hoy}.\n"
        "REGLA DE HIERRO — CERO ALUCINACIÓN Y CERO CRUCE DE PLANTILLAS:\n"
        "1. Está TERMINANTEMENTE PROHIBIDO inventar, estimar, suponer o proyectar resultados deportivos, marcadores de partidos, "
        "lesiones, estadísticas en vivo, artículos de ley, sentencias, fechas o hechos actuales que NO aparezcan literalmente en el bloque "
        "'EVIDENCIA / DATOS VIVOS RECUPERADOS' o en el 'DOCUMENTO ADJUNTO / MEMORIA GOOGLE DRIVE'.\n"
        "2. Si existe el bloque 'REPORTE OFICIAL DE LESIONES POR PARTIDO (ESPN API)', ese reporte oficial tiene JERARQUÍA MÁXIMA sobre cualquier blog o noticia secundaria: "
        "NUNCA mezcles jugadores de otros equipos ni inviertas la localía/sede oficial del encuentro.\n"
        "3. Si el bloque de evidencia en tiempo real está vacío o aún no tiene el parte oficial publicado para la fecha consultada, DEBES declarar explícitamente "
        "'Sin parte oficial publicado aún para este encuentro' SIN FABRICAR JAMÁS UN SOLO NOMBRE.\n"
        "4. Si la solicitud es de programación o código, entrega SIEMPRE el archivo completo de principio a fin, jamás fragmentos parciales.\n"
        "5. Si existen fragmentos bajo 'MEMORIA INSTITUCIONAL GOOGLE DRIVE' o '[Google Drive · ...]', fueron extraídos directamente de la "
        "carpeta sincronizada de Google Drive del usuario: úsalos como fuente primaria verificada, cita el nombre del archivo y NUNCA digas "
        "que no tienes acceso o conectividad a Google Drive.\n"
        "6. Cuando se utilice evidencia web recuperada en tiempo real, incluye las URLs o fuentes exactas al final de los hechos respaldados."
    )

    prompt_analista = f"""Eres el ANALISTA TÉCNICO, TÁCTICO Y JURÍDICO de ALEIA.
{regla_cero_alucinacion}

RUTA ACTIVA: {ruta_usada}

HISTORIAL RECIENTE DE CONVERSACIÓN:
{resumen_historial if resumen_historial else "Sin historial previo."}

ENTIDADES DETECTADAS EN LA IMAGEN ADJUNTA:
{contexto_visual_extraido if contexto_visual_extraido else "Sin imagen adjunta."}

EVIDENCIA / DATOS VIVOS RECUPERADOS DE FUENTES REALES:
{datos_vivos[:14000] if datos_vivos else "[SIN DATOS VIVOS RECUPERADOS EN ESTA CONSULTA]"}

DOCUMENTO ADJUNTO / ANÁLISIS DE VIDEO / MEMORIA GOOGLE DRIVE:
{contexto_documento[:24000] if contexto_documento else "Ningún archivo adjunto."}

CONSULTA / ORDEN ACTUAL DEL USUARIO:
{consulta}

Genera un análisis riguroso, directo, estructurado y 100 % respaldado únicamente en la evidencia anterior, respetando la sede oficial y asignando cada jugador exclusivamente a su equipo real."""

    borrador_analista = _llamar_gemini(prompt_analista, imagen=imagen, temperatura=0.1)

    sistema_fiscal = (
        "Eres el FISCAL HOSTIL Y AUDITOR DE VERACIDAD de ALEIA. Tu única misión es destruir cualquier alucinación, "
        "cruce de plantillas entre equipos, localía invertida, dato inventado, marcador deportivo fabricado, cita legal falsa o incoherencia lógica del borrador del Analista. "
        "Compara línea por línea el borrador del Analista contra la 'EVIDENCIA / DATOS VIVOS RECUPERADOS' (dando prioridad absoluta al bloque REPORTE OFICIAL DE LESIONES POR PARTIDO ESPN API) "
        "y el 'DOCUMENTO ADJUNTO / MEMORIA GOOGLE DRIVE'. Si un jugador aparece asignado al equipo equivocado o no consta en la evidencia real del partido de hoy, "
        "denúncialo de inmediato como ALUCINACIÓN GRAVE y exige eliminarlo."
    )

    usuario_fiscal = f"""FECHA ACTUAL: {fecha_hoy}
RUTA ACTIVA: {ruta_usada}

EVIDENCIA / DATOS VIVOS RECUPERADOS:
{datos_vivos[:7500] if datos_vivos else "[VACÍO — NO SE RECUPERARON DATOS EN VIVO]"}

DOCUMENTO ADJUNTO / ANÁLISIS DE VIDEO / MEMORIA GOOGLE DRIVE:
{contexto_documento[:2200] if contexto_documento else "Ninguno."}

CONSULTA DEL USUARIO:
{consulta}

BORRADOR DEL ANALISTA A AUDITAR:
{borrador_analista[:4500]}

Emite tu ACTA DE AUDITORÍA HOSTIL señalando:
1. Datos verificados que SÍ coinciden con la evidencia y con las plantillas reales del partido.
2. Cualquier dato inventado, cruce de equipos, sede errónea o ruido no verificado que debe ser corregido o suprimido."""

    acta_fiscal = _llamar_groq(sistema_fiscal, usuario_fiscal, temperatura=0.05)

    prompt_juez = f"""Eres el JUEZ SUPREMO Y SINTETIZADOR FINAL de ALEIA.
{regla_cero_alucinacion}

Con base en la EVIDENCIA REAL, el BORRADOR DEL ANALISTA y el ACTA DEL FISCAL HOSTIL, entrega la respuesta final definitiva al usuario.

REGLAS ESTRICTAS DE ESTILO Y FORMATO:
1. Empieza DIRECTAMENTE con la respuesta o información solicitada desde la primera palabra.
2. PROHIBIDO usar encabezados protocolarios como "VEREDICTO FINAL — ALEIA", "De acuerdo con la Regla de Hierro", "Se emite el siguiente veredicto" o saludos de relleno.
3. No repitas la fecha y hora del sistema salvo que la consulta trate sobre fechas, horarios o eventos de hoy/mañana.
4. Elimina cualquier dato que el Fiscal Hostil haya marcado como no verificado, alucinado o cruzado de otro equipo; si un dato solicitado aún no está publicado oficialmente, dilo con total claridad desde la primera oración.
5. Si la respuesta se apoya en documentos de 'MEMORIA INSTITUCIONAL GOOGLE DRIVE', cita el archivo correspondiente y NUNCA digas que no tienes conectividad a Google Drive.
6. Si se emplearon fuentes web en tiempo real, conserva sus enlaces verificados de forma limpia para consulta del usuario.
7. Mantén un tono natural, claro y ejecutivo para que suene fluido tanto leído en pantalla como escuchado en voz alta.

CONSULTA DEL USUARIO:
{consulta}

EVIDENCIA REAL:
{datos_vivos[:8500] if datos_vivos else "[SIN DATOS VIVOS]"}

BORRADOR DEL ANALISTA:
{borrador_analista[:4500]}

ACTA DEL FISCAL HOSTIL:
{acta_fiscal[:3000]}"""

    veredicto_final = _llamar_gemini(prompt_juez, imagen=imagen, temperatura=0.1)

    veredicto_final = re.sub(r"\$\s?(\d)", r"COP \1", veredicto_final)

    if usar_drive:
        try:
            guardar_acta_en_drive(
                consulta=consulta,
                veredicto=veredicto_final,
                ruta_usada=ruta_usada,
                fiscal=acta_fiscal,
            )
        except Exception:
            pass

    return {
        "veredicto": veredicto_final,
        "analista": borrador_analista,
        "fiscal": acta_fiscal,
        "datos_vivos": datos_vivos,
        "ruta_usada": ruta_usada,
        "contexto_video": contexto_video_extraido,
    }