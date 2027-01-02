"""
Módulo puro: Evaluador automático del Paso 3 (Juez 3P) para El Filtro 3P (AXIOM).
- Arquitectura cerrada:
  - 1 sola llamada al Juez por partido (evaluar_contexto_juez) con JSON estructurado.
  - Validación fail-closed estricta (_validar_json_contexto) sin 'continue'.
  - Mapa de contaminación determinístico en Python (_contaminacion).
  - Cascada Top-3 pura en Python (cascada_top3) usando clave_agrupacion_3p.
- Sin scraping, sin Tavily, sin Aleia, sin consejo_ia.py.
- Llamada directa a Gemini o Groq según llave activa en .env.
- Temperatura 0, timeout corto, JSON estricto, un solo intento.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from dotenv import load_dotenv

    ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=ENV_PATH)
except ImportError:
    pass

TIMEOUT_SEGUNDOS = 15
GEMINI_MODEL_DEFAULT = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
GROQ_MODEL_DEFAULT = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

FAMILIAS_3P = (
    "HANDICAP",
    "MONEYLINE",
    "TOTAL_EQUIPO_LOCAL",
    "TOTAL_EQUIPO_VISITA",
    "TOTAL_PARTIDO",
)

_ESTADOS_VALIDOS = {"OUT_CONFIRMADO", "DUDA", "DESCANSO", "SIN_NOVEDAD"}
_TIPOS_IMPACTO_VALIDOS = {"ATAQUE", "DEFENSA", "RITMO", "ROTACION", "PORTERIA", "MIXTO"}
_NIVELES_RIESGO_VALIDOS = {"BAJO", "MEDIO", "ALTO"}
_LADOS_VALIDOS = {"LOCAL", "VISITA"}

_ALIAS_NBA_CLASIFICADOR = {
    "la lakers": "los angeles lakers",
    "la clippers": "los angeles clippers",
    "ny knicks": "new york knicks",
    "no pelicans": "new orleans pelicans",
    "sa spurs": "san antonio spurs",
    "gs warriors": "golden state warriors",
    "okc thunder": "oklahoma city thunder",
    "phi 76ers": "philadelphia 76ers",
    "phila 76ers": "philadelphia 76ers",
}

_STOPWORDS_EQUIPOS = {
    "los", "las", "the", "new", "san", "club", "real", "city",
    "united", "estado", "de", "fc", "cf", "ac", "sc", "cd",
}

PALABRAS_CLAVE_CONTEXTO = (
    "out",
    "available",
    "questionable",
    "doubtful",
    "gtd",
    "baja",
    "bajas",
    "lesion",
    "lesión",
    "lesiones",
    "injury",
    "illness",
    "tramite",
    "trámite",
    "descanso",
    "rest",
    "suplente",
    "suplentes",
    "back-to-back",
    "b2b",
    "titular",
    "titulares",
    "alineacion",
    "alineación",
    "rotacion",
    "rotación",
)

_REGEX_KW_CONTEXTO = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in PALABRAS_CLAVE_CONTEXTO) + r")\b",
    re.IGNORECASE,
)
_REGEX_HANDICAP_SIGNO = re.compile(r"(?<!\d)[+-]\d+(?:[.,]\d+)?\b")


def _norm_texto_3p(texto: str) -> str:
    s = unicodedata.normalize("NFKD", str(texto or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9.,+\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokens_distintivos_par(local: str, visita: str) -> Tuple[List[str], List[str]]:
    """
    Calcula tokens exclusivos de cada equipo, excluyendo los compartidos
    (p. ej. 'los' y 'angeles' en 'LA Lakers vs LA Clippers') y stopwords.
    """
    loc_norm = _norm_texto_3p(local)
    vis_norm = _norm_texto_3p(visita)
    loc_norm = _ALIAS_NBA_CLASIFICADOR.get(loc_norm, loc_norm)
    vis_norm = _ALIAS_NBA_CLASIFICADOR.get(vis_norm, vis_norm)

    loc_raw = {t for t in re.split(r"\W+", loc_norm) if len(t) >= 3}
    vis_raw = {t for t in re.split(r"\W+", vis_norm) if len(t) >= 3}
    compartidos = (loc_raw & vis_raw) | _STOPWORDS_EQUIPOS
    return sorted(loc_raw - compartidos), sorted(vis_raw - compartidos)


def _contiene_algun_token(texto_norm: str, tokens: List[str]) -> bool:
    return any(re.search(rf"\b{re.escape(t)}\b", texto_norm) for t in tokens)


def _lado_segun_nombre(equipo: str, local: str, visita: str) -> str:
    nombre = _norm_texto_3p(equipo)
    nombre = _ALIAS_NBA_CLASIFICADOR.get(nombre, nombre)
    loc_tokens, vis_tokens = _tokens_distintivos_par(local, visita)
    es_local = _contiene_algun_token(nombre, loc_tokens)
    es_visita = _contiene_algun_token(nombre, vis_tokens)
    if es_local and not es_visita:
        return "LOCAL"
    if es_visita and not es_local:
        return "VISITA"
    raise ValueError(f"No se pudo ubicar el equipo afectado: {equipo!r}")


def clasificar_candidato(mercado: str, local: str, visita: str) -> Dict[str, str]:
    """
    Clasifica un mercado para Top-3 diversificado y mapa de contaminación:
- familia: HANDICAP | MONEYLINE | TOTAL_EQUIPO_LOCAL | TOTAL_EQUIPO_VISITA | TOTAL_PARTIDO
- equipo_ref: LOCAL | VISITA | PARTIDO | AMBIGUO
- direccion: OVER | UNDER | FAVOR | CONTRA | NEUTRO
    """
    m_raw = str(mercado or "").lower().strip()
    m = _norm_texto_3p(mercado)
    loc_tokens, vis_tokens = _tokens_distintivos_par(local, visita)

    menciona_local = bool(re.search(r"\blocal\b", m)) or _contiene_algun_token(m, loc_tokens)
    menciona_visita = bool(re.search(r"\bvisita(?:nte)?\b", m)) or _contiene_algun_token(m, vis_tokens)

    if menciona_local and menciona_visita:
        equipo_ref = "AMBIGUO"
    elif menciona_local:
        equipo_ref = "LOCAL"
    elif menciona_visita:
        equipo_ref = "VISITA"
    else:
        equipo_ref = "PARTIDO"

    # 1) Primero descartar TOTALES (over/under / más de / menos de)
    es_over = any(k in m for k in ("over", "mas de", "más de"))
    es_under = any(k in m for k in ("under", "menos de"))
    if es_over or es_under:
        direccion = "OVER" if es_over else "UNDER"
        if equipo_ref == "LOCAL":
            familia = "TOTAL_EQUIPO_LOCAL"
        elif equipo_ref == "VISITA":
            familia = "TOTAL_EQUIPO_VISITA"
        else:
            familia = "TOTAL_PARTIDO"
        return {
            "familia": familia,
            "equipo_ref": equipo_ref,
            "direccion": direccion,
        }

    # 2) Ambos marcan / BTTS
    if "ambos marcan" in m or "btts" in m:
        return {
            "familia": "TOTAL_PARTIDO",
            "equipo_ref": "PARTIDO",
            "direccion": "OVER" if (" si" in m or "(si)" in m_raw) else "UNDER",
        }

    # 3) Moneyline explícito "Local (1)" / "Visita (2)" antes o después de normalizar
    if "local (1)" in m_raw or "local 1" in m:
        return {"familia": "MONEYLINE", "equipo_ref": "LOCAL", "direccion": "FAVOR"}
    if "visita (2)" in m_raw or "visitante (2)" in m_raw or "visita 2" in m or "visitante 2" in m:
        return {"familia": "MONEYLINE", "equipo_ref": "VISITA", "direccion": "FAVOR"}

    # 4) Hándicap / spread explícito o por regex [+-]\d+(.\d+)? (ej. "Utah Jazz +8.5")
    match_hc = _REGEX_HANDICAP_SIGNO.search(m)
    if "handicap" in m or "spread" in m or match_hc is not None:
        linea = 0.0
        if match_hc is not None:
            try:
                linea = float(match_hc.group(0).replace(",", "."))
            except ValueError:
                linea = 0.0
        else:
            nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", m)
            if nums:
                try:
                    linea = float(nums[-1].replace(",", "."))
                except ValueError:
                    linea = 0.0

        direccion = "CONTRA" if linea > 0 else ("FAVOR" if linea < 0 else "NEUTRO")
        if equipo_ref == "PARTIDO":
            equipo_ref = "AMBIGUO"
        return {
            "familia": "HANDICAP",
            "equipo_ref": equipo_ref,
            "direccion": direccion,
        }

    # 5) Moneyline / DNB / ganador
    if any(k in m for k in ("ganador", "moneyline", "dnb", "sin empate")) or m in ("local", "visita", "1", "2"):
        if equipo_ref == "PARTIDO":
            equipo_ref = "AMBIGUO"
        return {
            "familia": "MONEYLINE",
            "equipo_ref": equipo_ref,
            "direccion": "FAVOR",
        }

    # 6) Respaldo
    return {
        "familia": "TOTAL_PARTIDO",
        "equipo_ref": equipo_ref if equipo_ref in ("LOCAL", "VISITA", "AMBIGUO") else "PARTIDO",
        "direccion": "NEUTRO",
    }


def _clave_agrupacion_3p(cand: Dict[str, Any], local: str, visita: str) -> str:
    """
    Formato idéntico a Monte Carlo:
- HANDICAP_LOCAL / HANDICAP_VISITA
- MONEYLINE_LOCAL / MONEYLINE_VISITA
- TOTAL_EQUIPO_LOCAL / TOTAL_EQUIPO_VISITA / TOTAL_PARTIDO
    """
    existente = str(cand.get("clave_agrupacion_3p") or "").strip()
    if existente:
        return existente
    clf = clasificar_candidato(str(cand.get("Mercado", "")), local, visita)
    familia = clf["familia"]
    equipo_ref = clf["equipo_ref"]
    if familia in ("HANDICAP", "MONEYLINE"):
        return f"{familia}_{equipo_ref}"
    return familia


def calcular_stake_3p(decision: str, origen: str) -> float:
    """Stakes fijos para fase de muestra: B=1.0 u, C=0.5 u, A=0.0 u."""
    if origen != "JUEZ":
        return 0.0
    if decision == "B":
        return 1.0
    if decision == "C":
        return 0.5
    return 0.0


def _enviar_alerta_permitida(decision: str, origen: str) -> bool:
    """Telegram se dispara para A, B o C de origen JUEZ. Nunca BLOQUEADO ni FALLBACK."""
    return origen == "JUEZ" and decision in {"A", "B", "C"}


def _bloqueado(motivo: str, factores: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "decision": "BLOQUEADO",
        "confianza": "BAJA",
        "motivo": motivo,
        "factores_clave": factores or ["Gate fail-closed: texto inválido o ajeno al partido"],
        "origen": "BLOQUEADO",
        "stake_unidades": 0.0,
        "enviar_telegram": False,
        "registrar_bitacora": False,
        "modelo_usado": "NONE",
    }


def _fallback(motivo: str, modelo: str = "NONE", factores: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "decision": "C",
        "confianza": "BAJA",
        "motivo": motivo,
        "factores_clave": factores or ["Fallback automático sin alerta"],
        "origen": "FALLBACK",
        "stake_unidades": 0.0,
        "enviar_telegram": False,
        "registrar_bitacora": False,
        "modelo_usado": modelo,
    }


def _extraer_equipos_paso1(datos_paso1: Dict[str, Any]) -> Tuple[str, str]:
    local = str(datos_paso1.get("local") or datos_paso1.get("home") or datos_paso1.get("equipo_local") or "").strip()
    visitante = str(datos_paso1.get("visitante") or datos_paso1.get("away") or datos_paso1.get("equipo_visitante") or "").strip()
    if local and visitante:
        return local, visitante

    partido = str(datos_paso1.get("partido") or datos_paso1.get("matchup") or "").strip()
    for sep in (" vs ", " VS ", " @ ", " - "):
        if sep in partido:
            p1, p2 = partido.split(sep, 1)
            return p1.strip(), p2.strip()
    return "", ""


def _coincide_equipo(nombre_equipo: str, texto_lower: str) -> bool:
    if not nombre_equipo:
        return True
    n_low = nombre_equipo.lower()
    if n_low in texto_lower:
        return True
    tokens = [t for t in n_low.replace(".", "").split() if len(t) >= 4]
    return any(t in texto_lower for t in tokens)


def validar_contexto_paso2(datos_paso1: Dict[str, Any], contexto_paso2: str) -> Optional[str]:
    """
    Gate fail-closed en Python con coincidencia por palabra completa.
    Retorna None si el contexto es válido, o un mensaje de error si debe bloquearse.
    """
    if not isinstance(contexto_paso2, str) or len(contexto_paso2.strip()) < 15:
        return "Contexto del Paso 2 vacío o demasiado corto."

    texto_lower = contexto_paso2.lower()
    local, visitante = _extraer_equipos_paso1(datos_paso1)

    if local and not _coincide_equipo(local, texto_lower):
        return f"El contexto no menciona al equipo local ({local})."
    if visitante and not _coincide_equipo(visitante, texto_lower):
        return f"El contexto no menciona al equipo visitante ({visitante})."

    if not _REGEX_KW_CONTEXTO.search(contexto_paso2):
        return (
            "El contexto no contiene palabras clave verificables de estado, bajas o tipo de partido "
            "(OUT, AVAILABLE, QUESTIONABLE, BAJAS, DESCANSO, SUPLENTES, etc.)."
        )

    return None


def _construir_prompts_contexto(
    datos_paso1: Dict[str, Any],
    contexto_paso2: str,
    local: str = "",
    visita: str = "",
) -> Tuple[str, str]:
    if not local or not visita:
        local, visita = _extraer_equipos_paso1(datos_paso1)

    system_prompt = (
        "Eres el extractor de contexto estructurado para el Juez 3P en apuestas deportivas (NBA y Fútbol). "
        "NO decidas A/B/C, NO elijas mercados y NO calcules stake.\n\n"
        "Responde EXCLUSIVAMENTE un objeto JSON válido, sin markdown, con estas claves exactas:\n"
        "{\n"
        '  "contexto_valido": true,\n'
        '  "equipos_afectados": [\n'
        "    {\n"
        '      "equipo": "Nombre del equipo",\n'
        '      "lado": "LOCAL | VISITA",\n'
        '      "jugadores": ["Jugador 1"],\n'
        '      "estado": "OUT_CONFIRMADO | DUDA | DESCANSO | SIN_NOVEDAD",\n'
        '      "tipo_impacto": "ATAQUE | DEFENSA | RITMO | ROTACION | PORTERIA | MIXTO",\n'
        '      "nivel_riesgo": "BAJO | MEDIO | ALTO"\n'
        "    }\n"
        "  ],\n"
        '  "impacto_ritmo_rotacion_ambos": false,\n'
        '  "nivel_riesgo_partido": "BAJO | MEDIO | ALTO",\n'
        '  "resumen_hechos": "1 frase concreta resumiendo las bajas, dudas o limpieza del partido"\n'
        "}\n\n"
        "Si no hay equipos afectados (partido limpio), devuelve equipos_afectados: [], "
        "impacto_ritmo_rotacion_ambos: false, nivel_riesgo_partido: 'BAJO'."
    )

    user_prompt = (
        f"LOCAL = {local} | VISITA = {visita}\n"
        "DATOS PASO 1 (Partido):\n"
        f"{json.dumps(datos_paso1, ensure_ascii=False, indent=2)}\n\n"
        "CONTEXTO PASO 2 (Bajas oficiales y situación del partido):\n"
        f"{contexto_paso2.strip()}\n"
    )
    return system_prompt, user_prompt


def _llamar_gemini(api_key: str, modelo: str, system_prompt: str, user_prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEGUNDOS) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _llamar_groq(api_key: str, modelo: str, system_prompt: str, user_prompt: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": modelo,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEGUNDOS) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _validar_json_contexto(texto_crudo: str, local: str, visita: str) -> Dict[str, Any]:
    """
    Validación fail-closed estricta del JSON estructurado de contexto.
    Cualquier campo faltante o ítem malformado en equipos_afectados levanta ValueError (sin 'continue').
    """
    limpio = texto_crudo.strip()
    if limpio.startswith("```"):
        limpio = limpio.strip("`")
        if limpio.lower().startswith("json"):
            limpio = limpio[4:].strip()

    parsed = json.loads(limpio)
    if not isinstance(parsed, dict):
        raise ValueError("La respuesta del Juez no es un objeto JSON.")

    if not isinstance(parsed.get("contexto_valido"), bool):
        raise ValueError("contexto_valido debe ser booleano.")
    if not isinstance(parsed.get("impacto_ritmo_rotacion_ambos"), bool):
        raise ValueError("impacto_ritmo_rotacion_ambos debe ser booleano.")

    nivel_partido = str(parsed.get("nivel_riesgo_partido", "")).strip().upper()
    if nivel_partido not in _NIVELES_RIESGO_VALIDOS:
        raise ValueError(f"nivel_riesgo_partido inválido: {nivel_partido!r}")

    resumen = str(parsed.get("resumen_hechos", "")).strip()
    if not resumen:
        raise ValueError("resumen_hechos vacío.")

    equipos_raw = parsed.get("equipos_afectados")
    if not isinstance(equipos_raw, list):
        raise ValueError("equipos_afectados debe ser una lista.")

    equipos_validados: List[Dict[str, Any]] = []
    for idx, item in enumerate(equipos_raw):
        if not isinstance(item, dict):
            raise ValueError(f"equipos_afectados[{idx}] no es un objeto JSON.")

        equipo = str(item.get("equipo", "")).strip()
        if not equipo:
            raise ValueError(f"equipos_afectados[{idx}].equipo vacío.")

        lado_real = _lado_segun_nombre(equipo, local, visita)

        jugadores = item.get("jugadores")
        if not isinstance(jugadores, list) or not all(isinstance(j, str) and j.strip() for j in jugadores):
            raise ValueError(f"equipos_afectados[{idx}].jugadores debe ser lista de strings no vacíos.")

        estado = str(item.get("estado", "")).strip().upper()
        if estado not in _ESTADOS_VALIDOS:
            raise ValueError(f"equipos_afectados[{idx}].estado inválido: {estado!r}")

        tipo_impacto = str(item.get("tipo_impacto", "")).strip().upper()
        if tipo_impacto not in _TIPOS_IMPACTO_VALIDOS:
            raise ValueError(f"equipos_afectados[{idx}].tipo_impacto inválido: {tipo_impacto!r}")

        nivel_riesgo = str(item.get("nivel_riesgo", "")).strip().upper()
        if nivel_riesgo not in _NIVELES_RIESGO_VALIDOS:
            raise ValueError(f"equipos_afectados[{idx}].nivel_riesgo inválido: {nivel_riesgo!r}")

        equipos_validados.append(
            {
                "equipo": equipo,
                "lado": lado_real,
                "jugadores": [j.strip() for j in jugadores],
                "estado": estado,
                "tipo_impacto": tipo_impacto,
                "nivel_riesgo": nivel_riesgo,
            }
        )

    return {
        "contexto_valido": parsed["contexto_valido"],
        "equipos_afectados": equipos_validados,
        "impacto_ritmo_rotacion_ambos": parsed["impacto_ritmo_rotacion_ambos"],
        "nivel_riesgo_partido": nivel_partido,
        "resumen_hechos": resumen,
    }


def _contaminacion(ctx: Dict[str, Any], clf: Dict[str, str]) -> Optional[str]:
    """
    Mapa de contaminación determinístico en Python:
- impacto_ritmo_rotacion_ambos bloquea solo TOTAL_PARTIDO.
- nivel_riesgo_partido ALTO no bloquea, solo degrada a C.
- Solo OUT_CONFIRMADO o DESCANSO con nivel_riesgo ALTO bloquean. DUDA nunca bloquea (degrada a C).
- MIXTO/ROTACION/RITMO en ALTO bloquean solo mercados que dependan de ese equipo o TOTAL_PARTIDO (BLOQUEO_V1_MIXTO_ROTACION).
- ATAQUE debilitado bloquea OVER de ese equipo y OVER total partido (el UNDER pasa).
- DEFENSA/PORTERIA debilitada bloquea UNDER del rival y UNDER total partido (el OVER pasa).
- HANDICAP/MONEYLINE del equipo afectado bloqueados solo con OUT_CONFIRMADO/DESCANSO en ALTO.
    """
    familia = clf.get("familia", "")
    equipo_ref = clf.get("equipo_ref", "")
    direccion = clf.get("direccion", "")

    if equipo_ref == "AMBIGUO":
        return "BLOQUEO_EQUIPO_AMBIGUO"

    if ctx.get("impacto_ritmo_rotacion_ambos") and familia == "TOTAL_PARTIDO":
        return "BLOQUEO_V1_MIXTO_ROTACION"

    for item in ctx.get("equipos_afectados", []):
        estado = item.get("estado", "SIN_NOVEDAD")
        nivel = item.get("nivel_riesgo", "BAJO")
        lado = item.get("lado", "")
        rival = "VISITA" if lado == "LOCAL" else "LOCAL"
        tipo_raw = item.get("tipo_impacto", "MIXTO")
        tipo = "DEFENSA" if tipo_raw == "PORTERIA" else tipo_raw

        # Solo OUT_CONFIRMADO o DESCANSO con nivel ALTO bloquean
        if estado not in ("OUT_CONFIRMADO", "DESCANSO") or nivel != "ALTO":
            continue

        depende_de_ese_equipo = (
            (familia in ("HANDICAP", "MONEYLINE") and equipo_ref == lado)
            or (familia == "TOTAL_EQUIPO_LOCAL" and lado == "LOCAL")
            or (familia == "TOTAL_EQUIPO_VISITA" and lado == "VISITA")
        )

        # MIXTO / ROTACION / RITMO en ALTO bloquean mercados dependientes de ese equipo o TOTAL_PARTIDO
        if tipo in ("MIXTO", "ROTACION", "RITMO"):
            if depende_de_ese_equipo or familia == "TOTAL_PARTIDO":
                return "BLOQUEO_V1_MIXTO_ROTACION"
            continue

        # HANDICAP / MONEYLINE del equipo afectado bloqueados con OUT_CONFIRMADO/DESCANSO en ALTO
        if familia in ("HANDICAP", "MONEYLINE") and equipo_ref == lado:
            return f"CONTAMINACION_{familia}_{lado}"

        # ATAQUE debilitado bloquea Over de ese equipo y Over total partido (Under pasa)
        if tipo == "ATAQUE" and direccion == "OVER":
            if (familia == "TOTAL_EQUIPO_LOCAL" and lado == "LOCAL") or (
                familia == "TOTAL_EQUIPO_VISITA" and lado == "VISITA"
            ):
                return f"CONTAMINACION_OVER_{lado}_ATAQUE"
            if familia == "TOTAL_PARTIDO":
                return "CONTAMINACION_TOTAL_PARTIDO_OVER_ATAQUE"

        # DEFENSA / PORTERIA debilitada bloquea Under del rival y Under total partido (Over pasa)
        if tipo == "DEFENSA" and direccion == "UNDER":
            if (familia == "TOTAL_EQUIPO_LOCAL" and rival == "LOCAL") or (
                familia == "TOTAL_EQUIPO_VISITA" and rival == "VISITA"
            ):
                return f"CONTAMINACION_UNDER_{rival}_DEFENSA_RIVAL"
            if familia == "TOTAL_PARTIDO":
                return "CONTAMINACION_TOTAL_PARTIDO_UNDER_DEFENSA"

    return None


def evaluar_contexto_juez(
    datos_paso1: Dict[str, Any],
    contexto_paso2: str,
    proveedor_preferido: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Realiza exactamente 1 llamada al Juez (Gemini o Groq) para extraer el JSON estructurado de contexto.
    """
    error_gate = validar_contexto_paso2(datos_paso1, contexto_paso2)
    if error_gate:
        return _bloqueado(
            error_gate,
            factores=["Gate fail-closed activado", "No se llama a la IA ni se registra en bitácora"],
        )

    local, visita = _extraer_equipos_paso1(datos_paso1)
    if not local or not visita:
        return _bloqueado("No se pudo identificar local/visita en datos_paso1.")

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    orden = []
    if proveedor_preferido == "groq":
        if groq_key:
            orden.append(("groq", groq_key, GROQ_MODEL_DEFAULT))
        if gemini_key:
            orden.append(("gemini", gemini_key, GEMINI_MODEL_DEFAULT))
    else:
        if gemini_key:
            orden.append(("gemini", gemini_key, GEMINI_MODEL_DEFAULT))
        if groq_key:
            orden.append(("groq", groq_key, GROQ_MODEL_DEFAULT))

    if not orden:
        return _fallback(
            "No hay GEMINI_API_KEY ni GROQ_API_KEY activas en .env.",
            modelo="NONE",
            factores=["Sin llave API", "Fallback obligatorio sin alerta"],
        )

    system_prompt, user_prompt = _construir_prompts_contexto(datos_paso1, contexto_paso2, local, visita)

    proveedor, api_key, modelo = orden[0]
    modelo_intentado = f"{proveedor}:{modelo}"
    try:
        if proveedor == "gemini":
            texto_crudo = _llamar_gemini(api_key, modelo, system_prompt, user_prompt)
        else:
            texto_crudo = _llamar_groq(api_key, modelo, system_prompt, user_prompt)

        ctx = _validar_json_contexto(texto_crudo, local, visita)
        if not ctx["contexto_valido"]:
            return _bloqueado(
                f"La IA determinó que el contexto no corresponde al partido: {ctx['resumen_hechos']}",
                factores=[ctx["resumen_hechos"]],
            )

        return {
            "ok": True,
            "contexto": ctx,
            "modelo_usado": modelo_intentado,
            "origen": "JUEZ",
        }
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        return _fallback(
            f"Error o JSON inválido del modelo ({type(exc).__name__}): {exc}",
            modelo=modelo_intentado,
            factores=["Fallo de validación o API", "Fallback obligatorio sin alerta"],
        )


def _hay_degradacion_a_c(ctx: Dict[str, Any]) -> bool:
    """
    Determina si un candidato no contaminado debe degradarse a C:
- nivel_riesgo_partido en MEDIO o ALTO.
- Cualquier equipo afectado con estado DUDA, OUT_CONFIRMADO o DESCANSO, o nivel_riesgo MEDIO/ALTO.
    """
    if ctx.get("nivel_riesgo_partido") in ("MEDIO", "ALTO"):
        return True
    for item in ctx.get("equipos_afectados", []):
        if item.get("estado") in ("DUDA", "OUT_CONFIRMADO", "DESCANSO"):
            return True
        if item.get("nivel_riesgo") in ("MEDIO", "ALTO"):
            return True
    return False


def cascada_top3(
    candidatos_top3: List[Dict[str, Any]],
    ctx: Dict[str, Any],
    local: str,
    visita: str,
    modelo_usado: str = "NONE",
) -> Dict[str, Any]:
    """
    Evalúa en cascada determinística (sin llamar a la IA) los candidatos del Top-3.
- Usa clave_agrupacion_3p en familias_vistas y en el resultado.
- B solo con partido limpio; si hay duda, baja/descanso o riesgo MEDIO/ALTO -> C.
- Si ninguno es elegible -> BLOQUEADO_CASCADA (decision='A', decision_final='BLOQUEADO', stake=0.0).
    """
    if not candidatos_top3:
        return _bloqueado(
            "Lista de candidatos Top-3 vacía.",
            factores=["Sin candidatos válidos", "No se registra en bitácora"],
        )

    familias_vistas: Set[str] = set()
    descartes: List[str] = []
    degradar_a_c = _hay_degradacion_a_c(ctx)

    for idx, cand in enumerate(candidatos_top3, start=1):
        mercado = str(cand.get("Mercado", "")).strip()
        clf = clasificar_candidato(mercado, local, visita)
        clave = _clave_agrupacion_3p(cand, local, visita)

        if clave in familias_vistas:
            descartes.append(f"#{idx} {mercado}: clave duplicada ({clave})")
            continue
        familias_vistas.add(clave)

        motivo_cont = _contaminacion(ctx, clf)
        if motivo_cont:
            descartes.append(f"#{idx} {mercado}: {motivo_cont}")
            continue

        decision = "C" if degradar_a_c else "B"
        confianza = "MEDIA" if decision == "C" else "ALTA"
        origen = "JUEZ"
        return {
            "decision": decision,
            "decision_final": decision,
            "confianza": confianza,
            "motivo": ctx.get("resumen_hechos", ""),
            "factores_clave": descartes + [f"Seleccionado #{idx} ({clave})"],
            "contexto_estructurado": ctx,
            "origen": origen,
            "stake_unidades": calcular_stake_3p(decision, origen),
            "enviar_telegram": _enviar_alerta_permitida(decision, origen),
            "registrar_bitacora": True,
            "modelo_usado": modelo_usado,
            "candidato_seleccionado": cand,
            "candidato_posicion": idx,
            "clave_agrupacion_3p": clave,
            "depurados": len(descartes),
            "previos_descartados": descartes,
            "historial": descartes,
        }

    primer_cand = candidatos_top3[0]
    primer_clave = _clave_agrupacion_3p(primer_cand, local, visita)
    return {
        "decision": "A",
        "decision_final": "BLOQUEADO",
        "estado": "BLOQUEADO_CASCADA",
        "confianza": "ALTA",
        "motivo": f"BLOQUEADO_CASCADA: {ctx.get('resumen_hechos', '')}",
        "factores_clave": descartes,
        "contexto_estructurado": ctx,
        "origen": "JUEZ",
        "stake_unidades": 0.0,
        "enviar_telegram": _enviar_alerta_permitida("A", "JUEZ"),
        "registrar_bitacora": True,
        "modelo_usado": modelo_usado,
        "candidato_seleccionado": primer_cand,
        "candidato_posicion": 1,
        "clave_agrupacion_3p": primer_clave,
        "depurados": len(descartes),
        "previos_descartados": descartes,
        "historial": descartes,
    }


def evaluar_paso3(
    datos_paso1: Dict[str, Any],
    contexto_paso2: str,
    proveedor_preferido: Optional[str] = None,
    candidatos_top3: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Orquestador del Paso 3:
    1) Llama una sola vez a evaluar_contexto_juez.
    2) Si falla el gate fail-closed o hay fallback, retorna de inmediato sin registrar.
    3) Ejecuta cascada_top3 determinística en Python.
    """
    if candidatos_top3 is not None and len(candidatos_top3) == 0:
        return _bloqueado(
            "Lista de candidatos Top-3 vacía.",
            factores=["Sin candidatos para evaluar", "No se registra en bitácora"],
        )

    resp_ctx = evaluar_contexto_juez(datos_paso1, contexto_paso2, proveedor_preferido)
    if not resp_ctx.get("ok"):
        return resp_ctx

    local, visitante = _extraer_equipos_paso1(datos_paso1)
    if candidatos_top3 is None:
        mercado_unico = str(datos_paso1.get("mercado", "")).strip()
        if not mercado_unico:
            return _bloqueado(
                "No se proporcionaron candidatos_top3 ni mercado único en datos_paso1.",
                factores=["Sin mercado para evaluar", "No se registra en bitácora"],
            )
        lista_cands = [
            {
                "Mercado": mercado_unico,
                "Cuota_BetPlay": datos_paso1.get("cuota", ""),
                "Prob_Modelo_%": datos_paso1.get("prob_modelo_pct", ""),
                "Prob_Push_%": datos_paso1.get("prob_push_pct", ""),
                "EV_%": datos_paso1.get("ev_pct", ""),
            }
        ]
    else:
        lista_cands = candidatos_top3

    return cascada_top3(
        lista_cands,
        resp_ctx["contexto"],
        local,
        visitante,
        modelo_usado=resp_ctx.get("modelo_usado", "NONE"),
    )


def formatear_notas_3p(resultado: Dict[str, Any]) -> str:
    """Construye el texto para la columna 'Notas' de bitacora.csv / Bitacora_AXIOM."""
    factores = "; ".join(resultado.get("factores_clave", []))
    pos = resultado.get("candidato_posicion", 1)
    dep = resultado.get("depurados", 0)
    prev = ", ".join(resultado.get("previos_descartados", [])) or "Ninguno"
    clave = resultado.get("clave_agrupacion_3p", "N/A")
    estado = resultado.get("estado")
    estado_txt = f" | Estado: {estado}" if estado else ""
    return (
        f"Origen: {resultado['origen']}{estado_txt} | "
        f"Pos: #{pos} | "
        f"Dep: {dep} | "
        f"Prev: [{prev}] | "
        f"Clave: {clave} | "
        f"Confianza: {resultado['confianza']} | "
        f"Modelo: {resultado['modelo_usado']} | "
        f"Motivo: {resultado['motivo']} | "
        f"Factores: {factores}"
    )