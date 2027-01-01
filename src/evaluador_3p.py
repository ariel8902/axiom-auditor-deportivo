"""
Módulo puro: Evaluador automático del Paso 3 (Juez 3P) para El Filtro 3P.
- Sin scraping, sin Tavily, sin Aleia, sin consejo_ia.py.
- Gate fail-closed en Python con coincidencia por palabra completa (no llama a la IA ni registra A/FALLBACK si el texto no es del partido).
- Checklist binario: la IA solo llena 3 booleanos; Python decide A/B/C y el stake fijo.
- Llamada directa a Gemini o Groq según llave activa en .env.
- Temperatura 0, timeout corto, JSON estricto, un solo intento.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv

    ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=ENV_PATH)
except ImportError:
    pass

TIMEOUT_SEGUNDOS = 15
GEMINI_MODEL_DEFAULT = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL_DEFAULT = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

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
    """Telegram solo se dispara para B o C de origen JUEZ. Nunca A, BLOQUEADO ni FALLBACK."""
    return origen == "JUEZ" and decision in {"B", "C"}


def _bloqueado(motivo: str, factores: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Bloqueo fail-closed: NO se debe registrar en bitácora CSV ni en Google Sheets.
    panel_control.py verifica resultado.get('registrar_bitacora', True) y corta.
    """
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
    """Intenta leer local y visitante desde claves comunes de datos_paso1."""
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
    """Verifica si el nombre completo o la palabra distintiva (ej. 'Knicks', 'Suns') aparece en el texto."""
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


def _construir_prompts(datos_paso1: Dict[str, Any], contexto_paso2: str) -> tuple[str, str]:
    system_prompt = (
        "Eres un extractor de hechos binario para el Juez 3P en apuestas deportivas (NBA y Fútbol). "
        "NO decidas A/B/C, NO calcules stake y NO inventes estadísticas.\n\n"
        "Tu único trabajo es leer el CONTEXTO PASO 2 y responder 3 booleanos estrictos:\n"
        "1. contexto_valido (true/false): ¿El texto corresponde realmente al partido indicado en DATOS PASO 1 "
        "y contiene información verificable de bajas/alineaciones o situación del partido?\n"
        "2. baja_critica_no_descontada (true/false): ¿Hay al menos un jugador titular habitual o figura conocida "
        "confirmado como OUT / fuera / baja en cualquiera de los dos equipos?\n"
        "3. contexto_anomalo_partido (true/false): ¿El texto indica partido de trámite, rotación de suplentes, "
        "descanso masivo (rest), back-to-back pesado o duda fuerte de titulares (Questionable/GTD/Doubtful)?\n\n"
        "SALIDA OBLIGATORIA:\n"
        "Responde EXCLUSIVAMENTE un objeto JSON válido, sin markdown, con estas claves exactas:\n"
        '{"contexto_valido": true, "baja_critica_no_descontada": false, "contexto_anomalo_partido": false, '
        '"motivo": "1 frase concreta resumiendo el hecho principal", "factores_clave": ["punto 1", "punto 2"]}'
    )

    user_prompt = (
        "DATOS PASO 1 (Partido y captura):\n"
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


def _validar_json_binario(texto_crudo: str) -> Dict[str, Any]:
    limpio = texto_crudo.strip()
    if limpio.startswith("```"):
        limpio = limpio.strip("`")
        if limpio.lower().startswith("json"):
            limpio = limpio[4:].strip()
    parsed = json.loads(limpio)
    if not isinstance(parsed, dict):
        raise ValueError("La respuesta no es un objeto JSON.")

    for clave in ("contexto_valido", "baja_critica_no_descontada", "contexto_anomalo_partido"):
        if not isinstance(parsed.get(clave), bool):
            raise ValueError(f"La clave {clave!r} debe ser booleana (true/false).")

    motivo = str(parsed.get("motivo", "")).strip()
    if not motivo:
        raise ValueError("motivo vacío.")

    factores = parsed.get("factores_clave")
    if not isinstance(factores, list) or len(factores) < 1:
        raise ValueError("factores_clave debe ser una lista con al menos 1 punto.")
    factores_limpios = [str(f).strip() for f in factores if str(f).strip()][:3]

    return {
        "contexto_valido": parsed["contexto_valido"],
        "baja_critica_no_descontada": parsed["baja_critica_no_descontada"],
        "contexto_anomalo_partido": parsed["contexto_anomalo_partido"],
        "motivo": motivo,
        "factores_clave": factores_limpios,
    }


def _aplicar_regla_binaria(flags: Dict[str, Any]) -> Tuple[str, str]:
    """
    Python decide A/B/C de forma determinística:
    - contexto_valido == False -> se maneja antes como BLOQUEADO.
    - Ambos flags True -> A (0.0 u)
    - Uno True -> C (0.5 u)
    - Ambos False -> B (1.0 u)
    """
    baja = flags["baja_critica_no_descontada"]
    anomalo = flags["contexto_anomalo_partido"]
    if baja and anomalo:
        return "A", "ALTA"
    if baja or anomalo:
        return "C", "MEDIA"
    return "B", "ALTA"


def evaluar_paso3(
    datos_paso1: Dict[str, Any],
    contexto_paso2: str,
    proveedor_preferido: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Función pura del Juez 3P con gate fail-closed y checklist binario.
    """
    error_gate = validar_contexto_paso2(datos_paso1, contexto_paso2)
    if error_gate:
        return _bloqueado(
            error_gate,
            factores=["Gate fail-closed activado", "No se llama a la IA ni se registra en bitácora"],
        )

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

    system_prompt, user_prompt = _construir_prompts(datos_paso1, contexto_paso2)

    proveedor, api_key, modelo = orden[0]
    modelo_intentado = f"{proveedor}:{modelo}"
    try:
        if proveedor == "gemini":
            texto_crudo = _llamar_gemini(api_key, modelo, system_prompt, user_prompt)
        else:
            texto_crudo = _llamar_groq(api_key, modelo, system_prompt, user_prompt)

        flags = _validar_json_binario(texto_crudo)
        if not flags["contexto_valido"]:
            return _bloqueado(
                f"La IA determinó que el contexto no corresponde al partido: {flags['motivo']}",
                factores=flags["factores_clave"],
            )

        decision, confianza = _aplicar_regla_binaria(flags)
        origen = "JUEZ"

        return {
            "decision": decision,
            "confianza": confianza,
            "motivo": flags["motivo"],
            "factores_clave": flags["factores_clave"],
            "flags_binarios": {
                "contexto_valido": flags["contexto_valido"],
                "baja_critica_no_descontada": flags["baja_critica_no_descontada"],
                "contexto_anomalo_partido": flags["contexto_anomalo_partido"],
            },
            "origen": origen,
            "stake_unidades": calcular_stake_3p(decision, origen),
            "enviar_telegram": _enviar_alerta_permitida(decision, origen),
            "registrar_bitacora": True,
            "modelo_usado": modelo_intentado,
        }
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        return _fallback(
            f"Error o JSON inválido del modelo ({type(exc).__name__}): {exc}",
            modelo=modelo_intentado,
            factores=["Fallo de validación o API", "Fallback obligatorio sin alerta"],
        )


def formatear_notas_3p(resultado: Dict[str, Any]) -> str:
    """Construye el texto para la columna 'Notas' de bitacora.csv / Bitacora_AXIOM, incluyendo flags."""
    factores = "; ".join(resultado.get("factores_clave", []))
    flags = resultado.get("flags_binarios") or {}
    flags_txt = (
        f"val={flags.get('contexto_valido')},"
        f"baja={flags.get('baja_critica_no_descontada')},"
        f"anom={flags.get('contexto_anomalo_partido')}"
        if flags
        else "N/A"
    )
    return (
        f"Origen: {resultado['origen']} | "
        f"Confianza: {resultado['confianza']} | "
        f"Modelo: {resultado['modelo_usado']} | "
        f"Flags: [{flags_txt}] | "
        f"Motivo: {resultado['motivo']} | "
        f"Factores: {factores}"
    )