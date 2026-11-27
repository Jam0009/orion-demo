"""
earnings_quality.py — Calidad de Earnings para ORION
=====================================================
Tres modelos complementarios de calidad contable y financiera:

1. Accruals Ratio (Sloan 1996)
   Mide qué porcentaje de las utilidades son "papel" vs cash real.
   Alto accrual → utilidades de baja calidad, riesgo de reversión.

2. Piotroski F-Score (Piotroski 2000)
   9 señales binarias (0 o 1) sobre rentabilidad, apalancamiento y eficiencia.
   Score 0-9. Alto (≥7) = mejora fundamental real. Bajo (≤2) = deterioro.

3. Beneish M-Score (Beneish 1999)
   Modelo de 8 variables que estima probabilidad de manipulación contable.
   M-Score > -1.78 → señal de alerta (no acusación, señal estadística).

Todos los cálculos usan datos de raw_data y metrics ya en DB.
Sin llamadas adicionales a APIs.
"""

from __future__ import annotations
from typing import Optional
import math


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe(v, default=None):
    if isinstance(v, (int, float)) and not math.isnan(float(v)):
        return float(v)
    return default


def _get_year(series: list[dict], year: int, key: str) -> Optional[float]:
    """Extrae un valor de una serie histórica por año."""
    for e in series:
        if e.get("year") == year:
            return _safe(e.get(key))
    return None


def _last_two_years(series: list[dict], key: str) -> tuple[Optional[float], Optional[float]]:
    """Retorna (valor_año_más_reciente, valor_año_anterior) de una serie."""
    vals = [(e.get("year", 0), _safe(e.get(key)))
            for e in series if _safe(e.get(key)) is not None]
    vals.sort(key=lambda x: x[0], reverse=True)
    t0 = vals[0][1] if len(vals) >= 1 else None
    t1 = vals[1][1] if len(vals) >= 2 else None
    return t0, t1


# ─────────────────────────────────────────────────────────────────────────────
# 1. Accruals Ratio (Sloan 1996)
# ─────────────────────────────────────────────────────────────────────────────

def calc_accruals(raw: dict, mets: dict) -> dict:
    """
    Accruals Ratio = (Net Income - CFO) / Average Total Assets

    CFO se aproxima como FCF + Capex (convención estándar cuando no
    hay estado de flujo de caja directamente disponible).

    Interpretación:
      < -0.10  → earnings de alta calidad (FCF >> NI, conservador)
      -0.10 a 0.10 → normal
      > 0.10   → earnings de baja calidad (NI >> FCF, accrual alto)
      > 0.25   → señal de alerta fuerte

    La evidencia empírica (Sloan 1996, replicado múltiples veces) muestra
    que empresas con accruals altos tienen retornos futuros
    significativamente menores que empresas con accruals bajos.
    """
    cur  = raw.get("current_data",    {})
    hist = raw.get("historical_data", {})

    ni_ttm  = _safe(cur.get("net_income_ttm"))
    fcf_ttm = _safe(cur.get("free_cash_flow_ttm"))

    # CFO = FCF + Capex (Capex es negativo por convención, lo sumamos)
    capex_h = hist.get("capex_history", [])
    ta_h    = hist.get("total_assets_history", [])

    # Capex TTM: usar el más reciente del historial
    capex_recent = None
    if capex_h:
        capex_vals = sorted(
            [(e.get("year", 0), abs(_safe(e.get("capex", 0), 0)))
             for e in capex_h if _safe(e.get("capex")) is not None],
            key=lambda x: x[0], reverse=True
        )
        if capex_vals:
            capex_recent = capex_vals[0][1]

    cfo = None
    if fcf_ttm is not None and capex_recent is not None:
        cfo = fcf_ttm + capex_recent
    elif fcf_ttm is not None:
        # Sin capex: usar FCF como proxy conservador de CFO
        cfo = fcf_ttm

    # Total assets promedio (t y t-1)
    ta_t0, ta_t1 = _last_two_years(ta_h, "total_assets")
    avg_ta = None
    if ta_t0 is not None and ta_t1 is not None:
        avg_ta = (ta_t0 + ta_t1) / 2
    elif ta_t0 is not None:
        avg_ta = ta_t0

    # Accruals ratio
    ratio = None
    if ni_ttm is not None and cfo is not None and avg_ta and avg_ta > 0:
        ratio = (ni_ttm - cfo) / avg_ta

    # Clasificación
    if ratio is None:
        quality   = "Sin datos"
        signal    = "NEUTRAL"
        score_0_10 = None
    elif ratio < -0.10:
        quality   = "Alta calidad — FCF supera ampliamente al NI"
        signal    = "POSITIVO"
        score_0_10 = 9
    elif ratio < 0.0:
        quality   = "Buena calidad — FCF ligeramente bajo NI"
        signal    = "POSITIVO"
        score_0_10 = 7
    elif ratio < 0.10:
        quality   = "Normal — NI y FCF alineados"
        signal    = "NEUTRAL"
        score_0_10 = 5
    elif ratio < 0.25:
        quality   = "Calidad moderada — NI supera FCF"
        signal    = "PRECAUCIÓN"
        score_0_10 = 3
    else:
        quality   = "Baja calidad — accruals muy altos"
        signal    = "ALERTA"
        score_0_10 = 1

    return {
        "ratio":        round(ratio, 4)       if ratio       is not None else None,
        "ni_ttm":       round(ni_ttm, 0)      if ni_ttm      is not None else None,
        "cfo":          round(cfo, 0)          if cfo         is not None else None,
        "fcf_ttm":      round(fcf_ttm, 0)     if fcf_ttm     is not None else None,
        "avg_total_assets": round(avg_ta, 0)  if avg_ta      is not None else None,
        "quality":      quality,
        "signal":       signal,
        "score_0_10":   score_0_10,
        "note": (
            "Accruals = (NI - CFO) / Activos promedio. "
            "Negativo: FCF > NI (conservador). "
            "Positivo alto: NI > FCF (accrual, menor calidad)."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Piotroski F-Score
# ─────────────────────────────────────────────────────────────────────────────

def calc_piotroski(raw: dict, mets: dict) -> dict:
    """
    F-Score de Piotroski: 9 señales binarias (0 o 1).
    Score total entre 0 y 9.

    RENTABILIDAD (4 señales):
      F1: ROA > 0
      F2: CFO > 0
      F3: ΔROA > 0 (ROA mejora vs año anterior)
      F4: Accrual < 0 (CFO > NI — calidad de earnings)

    APALANCAMIENTO / LIQUIDEZ (3 señales):
      F5: ΔDeuda largo plazo < 0 (deuda bajó)
      F6: ΔCurrent ratio > 0 (liquidez mejoró)
      F7: No dilución (acciones no aumentaron)

    EFICIENCIA OPERATIVA (2 señales):
      F8: ΔMargen bruto > 0 (margen mejoró)
      F9: ΔRotación de activos > 0 (eficiencia mejoró)

    Interpretación:
      0-2  → Débil, posible short
      3-4  → Por debajo del promedio
      5-6  → Promedio
      7-8  → Fuerte
      9    → Excepcional
    """
    cur  = raw.get("current_data",    {})
    hist = raw.get("historical_data", {})

    # ── Datos necesarios ─────────────────────────────────────────────────────
    ta_h    = hist.get("total_assets_history",     [])
    ni_h    = hist.get("net_income_history",        [])
    fcf_h   = hist.get("free_cash_flow_history",    [])
    capex_h = hist.get("capex_history",             [])
    debt_h  = hist.get("debt_history",              [])
    ca_h    = hist.get("current_assets_history",    [])
    cl_h    = hist.get("current_liabilities_history",[])
    rev_h   = hist.get("revenue_history",           [])
    gm_h    = hist.get("gross_margin_history",      [])
    eps_h   = hist.get("eps_history",               [])

    ta_t0, ta_t1  = _last_two_years(ta_h,   "total_assets")
    ni_t0, ni_t1  = _last_two_years(ni_h,   "net_income")
    fcf_t0, _     = _last_two_years(fcf_h,  "free_cash_flow")
    cap_t0, _     = _last_two_years(capex_h,"capex")
    debt_t0, debt_t1 = _last_two_years(debt_h, "total_debt")
    ca_t0, ca_t1  = _last_two_years(ca_h,   "current_assets")
    cl_t0, cl_t1  = _last_two_years(cl_h,   "current_liabilities")
    rev_t0, rev_t1= _last_two_years(rev_h,  "revenue")
    gm_t0, gm_t1  = _last_two_years(gm_h,   "gross_margin_pct")
    eps_t0, eps_t1= _last_two_years(eps_h,  "eps")

    avg_ta_t0 = ((ta_t0 + ta_t1) / 2) if (ta_t0 and ta_t1) else ta_t0
    avg_ta_t1 = ta_t1  # proxy: usar t-1 como avg del período anterior

    # CFO aproximado = FCF + |Capex|
    cfo_t0 = None
    if fcf_t0 is not None:
        cfo_t0 = fcf_t0 + (abs(cap_t0) if cap_t0 is not None else 0)

    # ROA actual y anterior
    roa_t0 = (ni_t0 / avg_ta_t0) if (ni_t0 and avg_ta_t0 and avg_ta_t0 > 0) else None
    roa_t1 = (ni_t1 / avg_ta_t1) if (ni_t1 and avg_ta_t1 and avg_ta_t1 > 0) else None

    # Current ratios
    cr_t0 = (ca_t0 / cl_t0) if (ca_t0 and cl_t0 and cl_t0 > 0) else None
    cr_t1 = (ca_t1 / cl_t1) if (ca_t1 and cl_t1 and cl_t1 > 0) else None

    # Asset turnover
    at_t0 = (rev_t0 / avg_ta_t0) if (rev_t0 and avg_ta_t0 and avg_ta_t0 > 0) else None
    at_t1 = (rev_t1 / avg_ta_t1) if (rev_t1 and avg_ta_t1 and avg_ta_t1 > 0) else None

    # Accrual ratio para F4
    accrual = None
    if ni_t0 is not None and cfo_t0 is not None and avg_ta_t0 and avg_ta_t0 > 0:
        accrual = (ni_t0 - cfo_t0) / avg_ta_t0

    # ── 9 señales ────────────────────────────────────────────────────────────
    def _signal(condition, label, detail=""):
        val = 1 if condition else 0
        return {"score": val, "pass": bool(condition),
                "label": label, "detail": detail}

    signals = {}

    # F1: ROA positivo
    signals["F1_roa_positive"] = _signal(
        roa_t0 is not None and roa_t0 > 0,
        "ROA positivo",
        f"ROA={roa_t0*100:.2f}%" if roa_t0 is not None else "Sin datos",
    )

    # F2: CFO positivo
    signals["F2_cfo_positive"] = _signal(
        cfo_t0 is not None and cfo_t0 > 0,
        "CFO positivo",
        f"CFO={cfo_t0/1e9:.2f}B" if cfo_t0 is not None else "Sin datos",
    )

    # F3: ΔROA positivo
    signals["F3_roa_improving"] = _signal(
        roa_t0 is not None and roa_t1 is not None and roa_t0 > roa_t1,
        "ROA mejorando",
        f"Δ={((roa_t0-roa_t1)*100):.2f}pp" if (roa_t0 and roa_t1) else "Sin datos",
    )

    # F4: CFO > NI (accrual negativo = alta calidad)
    signals["F4_accrual_quality"] = _signal(
        accrual is not None and accrual < 0,
        "CFO > NI (alta calidad)",
        f"Accrual={accrual:.3f}" if accrual is not None else "Sin datos",
    )

    # F5: Δdeuda largo plazo negativo (deuda bajó)
    signals["F5_leverage_falling"] = _signal(
        debt_t0 is not None and debt_t1 is not None and debt_t0 < debt_t1,
        "Deuda reduciéndose",
        f"Δ={(debt_t0-debt_t1)/1e9:.2f}B" if (debt_t0 and debt_t1) else "Sin datos",
    )

    # F6: Current ratio mejorando
    signals["F6_liquidity_improving"] = _signal(
        cr_t0 is not None and cr_t1 is not None and cr_t0 > cr_t1,
        "Liquidez mejorando",
        f"CR: {cr_t1:.2f} → {cr_t0:.2f}" if (cr_t0 and cr_t1) else "Sin datos",
    )

    # F7: Sin dilución (EPS o shares no aumentaron)
    signals["F7_no_dilution"] = _signal(
        eps_t0 is not None and eps_t1 is not None and eps_t0 >= eps_t1,
        "Sin dilución",
        f"EPS: {eps_t1:.2f} → {eps_t0:.2f}" if (eps_t0 and eps_t1) else "Sin datos",
    )

    # F8: Margen bruto mejorando
    signals["F8_margin_improving"] = _signal(
        gm_t0 is not None and gm_t1 is not None and gm_t0 > gm_t1,
        "Margen bruto mejorando",
        f"Δ={gm_t0-gm_t1:.2f}pp" if (gm_t0 and gm_t1) else "Sin datos",
    )

    # F9: Rotación de activos mejorando
    signals["F9_asset_turnover"] = _signal(
        at_t0 is not None and at_t1 is not None and at_t0 > at_t1,
        "Eficiencia de activos mejorando",
        f"Δ={at_t0-at_t1:.3f}" if (at_t0 and at_t1) else "Sin datos",
    )

    total = sum(s["score"] for s in signals.values())
    available = sum(1 for s in signals.values() if s["detail"] != "Sin datos")

    if total >= 8:
        interpretation = "Excepcional — mejora fundamental en todas las dimensiones"
        signal_overall = "FUERTE COMPRA"
    elif total >= 7:
        interpretation = "Fuerte — fundamentos mejorando sólidamente"
        signal_overall = "POSITIVO"
    elif total >= 5:
        interpretation = "Moderado — empresa estable sin deterioro significativo"
        signal_overall = "NEUTRAL"
    elif total >= 3:
        interpretation = "Débil — señales de deterioro en varias dimensiones"
        signal_overall = "PRECAUCIÓN"
    else:
        interpretation = "Muy débil — deterioro generalizado"
        signal_overall = "ALERTA"

    return {
        "score":          total,
        "max_score":      9,
        "available_signals": available,
        "signal_overall": signal_overall,
        "interpretation": interpretation,
        "signals":        signals,
        "note": (
            "F-Score 0-9. ≥7 = empresa mejorando fundamentalmente. "
            "≤2 = deterioro. Mide momentum de mejora, no nivel absoluto."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Beneish M-Score
# ─────────────────────────────────────────────────────────────────────────────

def calc_beneish(raw: dict, mets: dict) -> dict:
    """
    M-Score de Beneish (1999): modelo de 8 variables para detectar
    señales estadísticas de manipulación contable.

    M-Score = -4.84 + 0.92*DSRI + 0.528*GMI + 0.404*AQI + 0.892*SGI
              + 0.115*DEPI - 0.172*SGAI + 4.679*ACCRUALS - 0.327*LVGI

    Variables:
      DSRI  : Days Sales Receivables Index — crecimiento de cuentas por cobrar vs ventas
      GMI   : Gross Margin Index — deterioro de margen bruto
      AQI   : Asset Quality Index — aumento de activos intangibles vs totales
      SGI   : Sales Growth Index — crecimiento de ventas
      DEPI  : Depreciation Index — reducción de depreciación (inflar activos)
      SGAI  : SGA Index — aumento de gastos de venta/admin vs ventas
      ACCRUALS: accruals como % de activos totales
      LVGI  : Leverage Index — aumento de apalancamiento

    Umbral: M-Score > -1.78 → señal de posible manipulación
    (detectó correctamente ~75% de empresas que manipularon en el paper original)

    IMPORTANTE: Un M-Score alto NO significa que la empresa manipule.
    Es una señal estadística que merece revisión adicional.
    Muchas empresas de crecimiento genuino tienen M-Scores elevados
    porque sus ventas y activos crecen rápido (DSRI, SGI altos).
    """
    cur  = raw.get("current_data",    {})
    hist = raw.get("historical_data", {})

    # Series históricas
    rev_h   = hist.get("revenue_history",           [])
    gm_h    = hist.get("gross_margin_history",       [])
    ta_h    = hist.get("total_assets_history",       [])
    intg_h  = hist.get("intangibles_history",        [])
    ca_h    = hist.get("current_assets_history",     [])
    cl_h    = hist.get("current_liabilities_history",[])
    debt_h  = hist.get("debt_history",               [])
    fcf_h   = hist.get("free_cash_flow_history",     [])
    capex_h = hist.get("capex_history",              [])
    ni_h    = hist.get("net_income_history",         [])

    rev_t0, rev_t1     = _last_two_years(rev_h,  "revenue")
    gm_t0,  gm_t1      = _last_two_years(gm_h,   "gross_margin_pct")
    ta_t0,  ta_t1      = _last_two_years(ta_h,   "total_assets")
    intg_t0, intg_t1   = _last_two_years(intg_h, "intangibles")
    ca_t0,  ca_t1      = _last_two_years(ca_h,   "current_assets")
    cl_t0,  cl_t1      = _last_two_years(cl_h,   "current_liabilities")
    debt_t0, debt_t1   = _last_two_years(debt_h, "total_debt")
    fcf_t0, fcf_t1     = _last_two_years(fcf_h,  "free_cash_flow")
    capex_t0, capex_t1 = _last_two_years(capex_h,"capex")
    ni_t0, ni_t1       = _last_two_years(ni_h,   "net_income")

    # CFO aproximado = FCF + |Capex|
    def _cfo(fcf, cap):
        if fcf is None: return None
        return fcf + (abs(cap) if cap is not None else 0)

    cfo_t0 = _cfo(fcf_t0, capex_t0)
    cfo_t1 = _cfo(fcf_t1, capex_t1)

    components = {}
    available  = 0

    # ── DSRI — Days Sales Receivables Index ─────────────────────────────────
    # DSRI = (Rec_t / Rev_t) / (Rec_t1 / Rev_t1)
    # Sin receivables directos, usamos (CA - Cash) como proxy.
    # Si > 1: cuentas por cobrar crecen más rápido que ventas (señal)
    ca_net_t0 = ca_t0  # proxy sin receivables granulares
    ca_net_t1 = ca_t1
    dsri = None
    if all(v and v > 0 for v in [ca_net_t0, rev_t0, ca_net_t1, rev_t1]):
        dsri = (ca_net_t0 / rev_t0) / (ca_net_t1 / rev_t1)
        available += 1
    components["DSRI"] = {
        "value": round(dsri, 4) if dsri else None,
        "label": "Índice de cuentas por cobrar",
        "flag":  dsri > 1.465 if dsri else False,
        "note":  ">1 = cobros crecen más que ventas",
    }

    # ── GMI — Gross Margin Index ─────────────────────────────────────────────
    # GMI = GM_t1 / GM_t0. >1 = margen deterioró (señal negativa)
    gmi = None
    if gm_t0 and gm_t1 and gm_t0 > 0:
        gmi = gm_t1 / gm_t0
        available += 1
    components["GMI"] = {
        "value": round(gmi, 4) if gmi else None,
        "label": "Índice de margen bruto",
        "flag":  gmi > 1.193 if gmi else False,
        "note":  ">1 = margen bruto deteriorando",
    }

    # ── AQI — Asset Quality Index ────────────────────────────────────────────
    # AQI = (1 - (CA_t + PPE_t) / TA_t) / (1 - (CA_t1 + PPE_t1) / TA_t1)
    # Proxy: intangibles / total_assets. Alto = activos de menor calidad
    aqi = None
    if all(v and v > 0 for v in [intg_t0, ta_t0, ta_t1]) and intg_t1:
        aqi = (intg_t0 / ta_t0) / max(intg_t1 / ta_t1, 0.001)
        available += 1
    components["AQI"] = {
        "value": round(aqi, 4) if aqi else None,
        "label": "Índice de calidad de activos",
        "flag":  aqi > 1.254 if aqi else False,
        "note":  ">1 = activos intangibles creciendo vs activos totales",
    }

    # ── SGI — Sales Growth Index ─────────────────────────────────────────────
    # SGI = Rev_t / Rev_t1. >1 = ventas creciendo (no siempre señal negativa)
    sgi = None
    if rev_t0 and rev_t1 and rev_t1 > 0:
        sgi = rev_t0 / rev_t1
        available += 1
    components["SGI"] = {
        "value": round(sgi, 4) if sgi else None,
        "label": "Índice de crecimiento de ventas",
        "flag":  sgi > 1.607 if sgi else False,
        "note":  ">1.6 = ventas creciendo muy rápido (puede ser legítimo)",
    }

    # ── DEPI — Depreciation Index ────────────────────────────────────────────
    # DEPI = (Dep_t1/(Dep_t1+PPE_t1)) / (Dep_t/(Dep_t+PPE_t))
    # Proxy: capex / total_assets. Reducción puede indicar subestimación
    depi = None
    if all(v and v > 0 for v in [capex_t0, ta_t0, ta_t1]) and capex_t1:
        r_t0 = abs(capex_t0) / ta_t0
        r_t1 = abs(capex_t1) / ta_t1
        if r_t0 > 0:
            depi = r_t1 / r_t0
            available += 1
    components["DEPI"] = {
        "value": round(depi, 4) if depi else None,
        "label": "Índice de depreciación",
        "flag":  depi > 1.077 if depi else False,
        "note":  ">1 = depreciación reduciéndose relativamente",
    }

    # ── SGAI — SGA Index (proxy: usar (NI/Rev) invertido) ───────────────────
    # Sin gastos SGA directos, usamos (1 - margen neto) como proxy de gastos
    sgai = None
    ni_t0_val = ni_t0
    ni_t1_val = ni_t1
    if all(v for v in [ni_t0_val, ni_t1_val, rev_t0, rev_t1]) and rev_t0 > 0 and rev_t1 > 0:
        exp_rate_t0 = 1 - (ni_t0_val / rev_t0)
        exp_rate_t1 = 1 - (ni_t1_val / rev_t1)
        if exp_rate_t1 and exp_rate_t1 != 0:
            sgai = exp_rate_t0 / exp_rate_t1
            available += 1
    components["SGAI"] = {
        "value": round(sgai, 4) if sgai else None,
        "label": "Índice de gastos operativos",
        "flag":  sgai > 1.041 if sgai else False,
        "note":  ">1 = gastos operativos creciendo más que ventas",
    }

    # ── ACCRUALS ─────────────────────────────────────────────────────────────
    accruals = None
    if ni_t0 and cfo_t0 and ta_t0 and ta_t0 > 0:
        accruals = (ni_t0 - cfo_t0) / ta_t0
        available += 1
    components["ACCRUALS"] = {
        "value": round(accruals, 4) if accruals else None,
        "label": "Accruals (NI-CFO)/TA",
        "flag":  accruals > 0.031 if accruals else False,
        "note":  ">0 = NI supera FCF (menor calidad de earnings)",
    }

    # ── LVGI — Leverage Index ─────────────────────────────────────────────────
    # LVGI = (LTD_t + CL_t)/TA_t / (LTD_t1 + CL_t1)/TA_t1
    lvgi = None
    if all(v for v in [debt_t0, cl_t0, ta_t0, debt_t1, cl_t1, ta_t1]) and ta_t0 > 0 and ta_t1 > 0:
        lev_t0 = (debt_t0 + cl_t0) / ta_t0
        lev_t1 = (debt_t1 + cl_t1) / ta_t1
        if lev_t1 > 0:
            lvgi = lev_t0 / lev_t1
            available += 1
    components["LVGI"] = {
        "value": round(lvgi, 4) if lvgi else None,
        "label": "Índice de apalancamiento",
        "flag":  lvgi > 1.111 if lvgi else False,
        "note":  ">1 = apalancamiento aumentando",
    }

    # ── M-Score ───────────────────────────────────────────────────────────────
    m_score = None
    if available >= 4:   # necesitamos al menos 4 variables para dar score útil
        # Usar 0 para variables sin datos (conservador)
        d  = dsri      or 1.0
        g  = gmi       or 1.0
        a  = aqi       or 1.0
        s  = sgi       or 1.0
        de = depi      or 1.0
        sg = sgai      or 1.0
        ac = accruals  or 0.0
        lv = lvgi      or 1.0

        m_score = (-4.84
                   + 0.920 * d
                   + 0.528 * g
                   + 0.404 * a
                   + 0.892 * s
                   + 0.115 * de
                   - 0.172 * sg
                   + 4.679 * ac
                   - 0.327 * lv)

    # Clasificación
    flags = sum(1 for c in components.values() if c["flag"])

    if m_score is None:
        risk_level = "Sin datos suficientes"
        signal     = "NEUTRAL"
    elif m_score > -1.78:
        risk_level = "Señal de alerta — revisar estados financieros"
        signal     = "ALERTA"
    elif m_score > -2.22:
        risk_level = "Zona gris — monitorear"
        signal     = "PRECAUCIÓN"
    else:
        risk_level = "Sin señales de manipulación"
        signal     = "LIMPIO"

    return {
        "m_score":        round(m_score, 4) if m_score is not None else None,
        "threshold":      -1.78,
        "risk_level":     risk_level,
        "signal":         signal,
        "flags":          flags,
        "available_vars": available,
        "components":     components,
        "note": (
            "M-Score > -1.78 = señal estadística de posible manipulación. "
            "NO es acusación — es punto de partida para revisión. "
            "Empresas de alto crecimiento frecuentemente tienen SGI/DSRI altos "
            "por razones legítimas."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Función principal — calcula los tres modelos
# ─────────────────────────────────────────────────────────────────────────────

def run_earnings_quality(raw: dict, mets: dict) -> dict:
    """
    Calcula Accruals Ratio, Piotroski F-Score y Beneish M-Score.

    Retorna dict con los tres resultados y un resumen consolidado.
    """
    accruals  = calc_accruals(raw, mets)
    piotroski = calc_piotroski(raw, mets)
    beneish   = calc_beneish(raw, mets)

    # ── Semáforo consolidado ─────────────────────────────────────────────────
    signals = [
        accruals.get("signal"),
        piotroski.get("signal_overall"),
        beneish.get("signal"),
    ]
    alerts     = sum(1 for s in signals if s == "ALERTA")
    positives  = sum(1 for s in signals if s in ("POSITIVO", "FUERTE COMPRA", "LIMPIO"))
    precautions= sum(1 for s in signals if s == "PRECAUCIÓN")

    if alerts >= 2:
        overall = "ALERTA"
        overall_msg = "Múltiples señales de alerta en calidad contable — revisar."
    elif alerts == 1 and precautions >= 1:
        overall = "PRECAUCIÓN"
        overall_msg = "Algunas señales que merecen revisión adicional."
    elif positives >= 2:
        overall = "SÓLIDO"
        overall_msg = "Earnings de buena calidad, fundamentos mejorando."
    elif precautions >= 2:
        overall = "PRECAUCIÓN"
        overall_msg = "Señales mixtas — empresa estable pero con áreas de atención."
    else:
        overall = "NEUTRAL"
        overall_msg = "Sin señales destacadas positivas ni negativas."

    return {
        "overall":        overall,
        "overall_msg":    overall_msg,
        "accruals":       accruals,
        "piotroski":      piotroski,
        "beneish":        beneish,
        "ticker":         raw.get("ticker", "?"),
    }
