# ==============================================================================
# MÓDULO 2 (CONGELADO): GESTIÓN DE BANCA (KELLY BLINDADO) + DESPACHO A TELEGRAM
# Penaliza tanto el Kelly fraccionado como el tope de confianza ante RIESGO.
# Usa únicamente librería estándar de Python (sin parse_mode ni dependencias).
# ==============================================================================

import json
import math
import re
import urllib.error
import urllib.request

REGLAS_STAKE = {
    "fraccion_kelly": 0.25,          # Quarter-Kelly (25% del Kelly óptimo teórico)
    "factor_dictamen_riesgo": 0.50,  # Recorte al 50% en stake Y en tope de confianza si hay RIESGO
    "tope_diario_pct": 4.0,          # Exposición máxima acumulada en una misma jornada (%)
    "stake_minimo_pct": 0.25,        # Por debajo de 0.25% de banca no vale la pena ejecutar
    "topes_confianza_pct": {
        "alta": 2.50,
        "media-alta": 2.00,
        "media": 1.50,
        "baja": 0.75,
    },
}


def _num_valido(valor, default: float = 0.0) -> float:
    if valor is None or isinstance(valor, bool):
        return default
    try:
        num = float(str(valor).replace(",", "."))
        return default if not math.isfinite(num) else num
    except (TypeError, ValueError):
        return default


def calcular_stake_kelly(
    prob_modelo_pct: float,
    cuota_betplay: float,
    banca_cop: float,
    confianza: str = "media",
    dictamen_contexto: str = "RESPALDA",
    fraccion_kelly: float = REGLAS_STAKE["fraccion_kelly"],
) -> dict:
    """
    Calcula el stake sugerido bajo Quarter-Kelly blindado con topes duros
    por confianza, dictamen contextual y exposición máxima de banca.
    """
    prob_raw = _num_valido(prob_modelo_pct, 0.0)
    p = prob_raw / 100.0 if prob_raw > 1.0 else prob_raw
    cuota = _num_valido(cuota_betplay, 0.0)
    banca = _num_valido(banca_cop, 0.0)
    frac_kelly = _num_valido(fraccion_kelly, REGLAS_STAKE["fraccion_kelly"])

    if cuota <= 1.0 or banca <= 0.0 or not (0.0 < p < 1.0):
        return {
            "ejecutable": False,
            "motivo": "Cuota, probabilidad o banca inválida",
            "kelly_puro_pct": 0.0,
            "stake_pct": 0.0,
            "stake_cop": 0,
            "unidades": 0.0,
        }

    # Si el contexto bloquea, stake cero inmediato
    dictamen_norm = (dictamen_contexto or "RESPALDA").strip().upper()
    if "BLOQUEA" in dictamen_norm or "RECHAZA" in dictamen_norm:
        return {
            "ejecutable": False,
            "motivo": f"Bloqueado por contexto ({dictamen_norm})",
            "kelly_puro_pct": 0.0,
            "stake_pct": 0.0,
            "stake_cop": 0,
            "unidades": 0.0,
        }

    # Fórmula clásica de Kelly: f* = (b*p - q) / b, donde b = cuota - 1, q = 1 - p
    b = cuota - 1.0
    q = 1.0 - p
    kelly_puro = ((b * p) - q) / b

    if kelly_puro <= 0.0:
        return {
            "ejecutable": False,
            "motivo": "Sin ventaja matemática (Kelly <= 0)",
            "kelly_puro_pct": 0.0,
            "stake_pct": 0.0,
            "stake_cop": 0,
            "unidades": 0.0,
        }

    # 1. Aplicar Quarter-Kelly
    stake_frac = kelly_puro * frac_kelly

    # 2. Determinar multiplicador de riesgo contextual
    hay_riesgo = "RIESGO" in dictamen_norm
    factor_riesgo = REGLAS_STAKE["factor_dictamen_riesgo"] if hay_riesgo else 1.0

    stake_pct = (stake_frac * factor_riesgo) * 100.0

    # 3. Aplicar tope duro según nivel de confianza (escalado por factor_riesgo)
    conf_norm = (confianza or "media").strip().lower()
    tope_base = REGLAS_STAKE["topes_confianza_pct"].get(conf_norm, 1.50)
    tope_efectivo = tope_base * factor_riesgo
    stake_pct = min(stake_pct, tope_efectivo)

    # 4. Verificar umbral mínimo operativo
    if stake_pct < REGLAS_STAKE["stake_minimo_pct"]:
        return {
            "ejecutable": False,
            "motivo": f"Stake calculado ({stake_pct:.2f}%) inferior al mínimo operativo",
            "kelly_puro_pct": round(kelly_puro * 100.0, 2),
            "stake_pct": 0.0,
            "stake_cop": 0,
            "unidades": 0.0,
        }

    # Redondeo limpio a múltiplos de $1.000 COP para BetPlay
    monto_bruto = banca * (stake_pct / 100.0)
    stake_cop = max(1000, int(round(monto_bruto / 1000.0) * 1000))

    # 1 Unidad estándar = 1% de la banca
    unidades = round(stake_pct, 2)

    return {
        "ejecutable": True,
        "motivo": "OK (Penalizado 0.5x por RIESGO)" if hay_riesgo else "OK",
        "kelly_puro_pct": round(kelly_puro * 100.0, 2),
        "stake_pct": round(stake_pct, 2),
        "stake_cop": stake_cop,
        "unidades": unidades,
    }


def aplicar_control_exposicion_diaria(
    picks_con_stake: list[dict],
    banca_cop: float,
    tope_diario_pct: float = REGLAS_STAKE["tope_diario_pct"],
) -> list[dict]:
    """
    Si la suma de stakes de los picks aprobados en el día supera el tope diario
    (default 4.0% de banca), escala proporcionalmente cada stake para respetar el límite.
    """
    banca = _num_valido(banca_cop, 0.0)
    tope_pct = _num_valido(tope_diario_pct, REGLAS_STAKE["tope_diario_pct"])

    ejecutables = [
        p for p in picks_con_stake
        if isinstance(p.get("stake"), dict) and p["stake"].get("ejecutable")
    ]
    if not ejecutables:
        return picks_con_stake

    suma_pct = sum(_num_valido(p["stake"].get("stake_pct"), 0.0) for p in ejecutables)
    if suma_pct <= tope_pct or suma_pct <= 0.0:
        return picks_con_stake

    factor_escala = tope_pct / suma_pct
    for p in ejecutables:
        st_actual = _num_valido(p["stake"].get("stake_pct"), 0.0)
        nuevo_pct = round(st_actual * factor_escala, 2)
        monto_bruto = banca * (nuevo_pct / 100.0)
        nuevo_cop = max(1000, int(round(monto_bruto / 1000.0) * 1000)) if banca > 0 else 0
        p["stake"]["stake_pct"] = nuevo_pct
        p["stake"]["unidades"] = nuevo_pct
        p["stake"]["stake_cop"] = nuevo_cop
        p["stake"]["motivo"] = f"Ajustado por tope diario ({tope_pct}%)"

    return picks_con_stake


def sanitizar_texto_plano(texto: str) -> str:
    """
    Limpia símbolos Markdown (*, _, `, #) y espacios redundantes para que
    Telegram entregue texto plano limpio y fácil de copiar/pegar.
    """
    limpio = str(texto or "")
    limpio = re.sub(r"[*_`#]+", "", limpio)
    limpio = re.sub(r"\n{3,}", "\n\n", limpio)
    return limpio.strip()


def formatear_reporte_telegram(
    fecha_str: str,
    partido: str,
    competicion: str,
    picks_aprobados: list[dict],
    banca_cop: float,
) -> str:
    """
    Genera el bloque final de texto plano listo para Telegram integrando
    las métricas calibradas y el stake blindado por pick.
    """
    banca = _num_valido(banca_cop, 0.0)
    lineas = [
        f"INFORME CUANTITATIVO + AUDITORIA IA ({fecha_str})",
        f"Evento: {partido} ({competicion})",
        f"Banca Base: ${int(banca):,} COP".replace(",", "."),
        "",
    ]

    if not picks_aprobados:
        lineas.append("VEREDICTO: SIN OPERACION (Ningun mercado supero los filtros de riesgo).")
        return sanitizar_texto_plano("\n".join(lineas))

    for idx, item in enumerate(picks_aprobados, start=1):
        st = item.get("stake", {})
        stake_cop = int(_num_valido(st.get("stake_cop"), 0))
        unidades = _num_valido(st.get("unidades"), 0.0)
        stake_txt = (
            f"{unidades:.2f} u (${stake_cop:,} COP)".replace(",", ".")
            if st.get("ejecutable")
            else f"NO EJECUTAR ({st.get('motivo', 'Sin stake')})"
        )
        lineas.extend([
            f"{idx}. {item.get('Mercado', '')} (Linea: {item.get('Linea', '')})",
            f"Cuota: {item.get('Cuota_BetPlay', '')} | Justa: {item.get('Cuota_Justa', '')} | Prob: {item.get('Prob_Modelo_%', '')}% | EV: +{item.get('EV_%', '')}%",
            f"Contexto: {item.get('Dictamen', 'RESPALDA')} | Confianza: {item.get('Confianza', 'Media')}",
            f"Stake Sugerido: {stake_txt}",
            "",
        ])

    return sanitizar_texto_plano("\n".join(lineas))


def despachar_telegram(
    token_bot: str,
    chat_id: str,
    mensaje: str,
    timeout_seg: int = 12,
) -> dict:
    """
    Envía el reporte en texto plano (sin parse_mode) a Telegram usando urllib estándar.
    Retorna {"ok": bool, "detalle": str}.
    """
    if not token_bot or not chat_id:
        return {"ok": False, "detalle": "Falta TELEGRAM_TOKEN o TELEGRAM_CHAT_ID"}

    texto_limpio = sanitizar_texto_plano(mensaje)
    url = f"https://api.telegram.org/bot{token_bot.strip()}/sendMessage"
    payload = json.dumps({
        "chat_id": str(chat_id).strip(),
        "text": texto_limpio,
        "disable_web_page_preview": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seg) as resp:
            cuerpo = json.loads(resp.read().decode("utf-8"))
            if cuerpo.get("ok"):
                return {"ok": True, "detalle": "Mensaje enviado correctamente a Telegram"}
            return {"ok": False, "detalle": f"Respuesta Telegram: {cuerpo}"}
    except urllib.error.HTTPError as e:
        return {"ok": False, "detalle": f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')}"}
    except Exception as e:
        return {"ok": False, "detalle": f"Error de conexión Telegram: {e}"}