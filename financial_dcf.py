"""
financial_dcf.py — Módulo de Valuación DCF
============================================
Tres estrategias según perfil de la empresa:

  1. Madurez        : Revenue/FCF CAGR <= 30%
  2. Hipercrecimiento: CAGR > 30%  →  modelo 3 fases (ROIC × RR)
  3. Recuperación   : FCF margin negativo

Modelo hipercrecimiento 3 fases:
  g₁ = min(ROIC_norm × RR, cap)           años 1-3  (fase 1)
  g₂ = decaimiento lineal g₁ → g_mid      años 4-7  (fase 2)
  g₃ = decaimiento lineal g_mid → g_term  años 8-10 (fase 3)

  RR        = S2C / (1 + S2C),  S2C = Revenue_TTM / Invested_Capital
  ROIC_norm = mediana ROIC histórico (ajustable por slider)
  Cap: bear=25% / base=35% / bull=45%
"""

from typing import Optional
import statistics


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe(v, default=None):
    return v if isinstance(v, (int, float)) else default


def _normalize_fcf(fcf_series: list,
                   fcf_margin_pct: Optional[float] = None,
                   rev_ttm: Optional[float] = None) -> Optional[float]:
    """
    FCF normalizado en la moneda consistente con el precio de la acción.

    Estrategia de dos pasos:
      1. Primario — FCF margin × Revenue TTM:
         Ambos vienen de yf.info y están en la MISMA moneda que el precio,
         por lo que no hay inconsistencia en ADRs (BYD, Geely, etc.).
         Solo se usa si fcf_margin_pct y rev_ttm están disponibles Y el
         margen es positivo (para el caso de empresa madura con FCF TTM neg
         usamos la mediana histórica de márgenes).
      2. Fallback — mediana histórica de FCF positivos:
         Se usa cuando el margen TTM no está disponible, o cuando la empresa
         está en recuperación real (margen histórico negativo en mayoría).

    Nota: el margen que se pasa debe ser la mediana de márgenes FCF históricos
    positivos (no el TTM), para suavizar años de capex intensivo.
    """
    # Construir serie histórica
    vals   = [e.get("free_cash_flow") for e in fcf_series
               if isinstance(e.get("free_cash_flow"), (int, float))]
    recent = vals[-5:] if vals else []

    # Mediana de márgenes FCF históricos positivos (para normalización)
    if fcf_margin_pct is not None and rev_ttm and rev_ttm > 0:
        # fcf_margin_pct ya es la mediana normalizada de márgenes positivos
        fcf_from_margin = (fcf_margin_pct / 100) * rev_ttm
        if fcf_from_margin > 0:
            return fcf_from_margin

    # Fallback: mediana de FCF históricos positivos
    if recent:
        pos = sorted(v for v in recent if v > 0)
        if pos:
            n = len(pos)
            return pos[n // 2] if n % 2 else (pos[n//2 - 1] + pos[n//2]) / 2
        # Todos negativos → promedio (recovery genuino)
        return sum(recent) / len(recent)

    return None


def _fcf_margin_norm(fcf_series: list, rev_series: list) -> Optional[float]:
    """
    Margen FCF normalizado para usar en la valuación.

    Lógica:
    - Caso normal (empresa estable): mediana de márgenes históricos positivos.
    - Caso deterioro (tendencia negativa clara): si los 2 años más recientes son
      negativos Y el margen viene bajando consecutivamente, usar el margen positivo
      más reciente en lugar de la mediana histórica. Esto evita que años buenos
      del pasado (ej. 2021 para VW) inflen la estimación de FCF futuro.

    Criterio de deterioro: últimos 2 años negativos + pendiente negativa en
    los últimos 4 años de márgenes (positivos o negativos).
    """
    rev_by_yr = {e["year"]: e.get("revenue") for e in rev_series
                 if isinstance(e.get("revenue"), (int, float))}

    # Serie completa de márgenes por año (positivos y negativos), ordenada
    all_margins = []
    for e in sorted(fcf_series, key=lambda x: x.get("year", 0)):
        yr  = e.get("year")
        fcf = e.get("free_cash_flow")
        rev = rev_by_yr.get(yr)
        if isinstance(fcf, (int, float)) and isinstance(rev, (int, float)) and rev > 0:
            all_margins.append((yr, fcf / rev * 100))

    if not all_margins:
        return None

    recent4 = all_margins[-4:]  # últimos 4 años disponibles
    pos_margins = [m for _, m in all_margins if m > 0]

    # Detectar tendencia de deterioro:
    # condición 1 — los 2 años más recientes son negativos
    last2_neg = len(recent4) >= 2 and all(m < 0 for _, m in recent4[-2:])
    # condición 2 — pendiente negativa en los últimos 4 años
    if len(recent4) >= 3:
        yrs  = [y for y, _ in recent4]
        mgs  = [m for _, m in recent4]
        # pendiente simple: (último - primero) / n_años
        slope = (mgs[-1] - mgs[0]) / max(yrs[-1] - yrs[0], 1)
    else:
        slope = 0

    in_decline = last2_neg and slope < -1.0  # bajando más de 1pp/año

    if in_decline and pos_margins:
        # Usar el margen positivo más reciente (conservador pero honesto)
        most_recent_pos = pos_margins[-1]
        return round(most_recent_pos, 4)

    # Caso normal: mediana de positivos
    if not pos_margins:
        return None
    s = sorted(pos_margins)
    n = len(s)
    return round(s[n // 2] if n % 2 else (s[n//2 - 1] + s[n//2]) / 2, 4)


def _count_negative_fcf(fcf_series: list, window: int = 5) -> int:
    """Cuenta cuántos de los últimos `window` años tienen FCF negativo."""
    vals = [e.get("free_cash_flow") for e in fcf_series
            if isinstance(e.get("free_cash_flow"), (int, float))]
    return sum(1 for v in vals[-window:] if v < 0)


def _detect_strategy(fcf_neg_count: int,
                     fcf_cagr_pct,
                     rev_cagr_pct,
                     op_margin_pct = None) -> str:
    """
    Clasificación por frecuencia de FCF negativos y CAGR.

    Reglas (en orden de prioridad):
      1. Recuperación real   : FCF neg en ≥ 3 de los últimos 5 años
                               O margen operativo negativo
      2. Hipercrecimiento    : CAGR > 30%  (si pasa el filtro de recovery)
      3. Madurez             : todo lo demás
                               (incluye empresas con 1-2 años de FCF neg
                               por capex — KO, AMZN histórico, etc.)

    Nota: un FCF TTM negativo en empresa madura (fcf_neg_count = 1)
    ya NO activa recovery. Solo lo hace si el patrón es estructural (≥ 3/5).
    """
    # Recovery: patrón estructural de FCF negativos
    if fcf_neg_count >= 3:
        return "recovery"
    # Margen operativo negativo significativo (< -5%) — excluye deterioros transitorios
    # como VOW3 con -1.6% por un año difícil. Umbral -5% es la línea entre
    # "problema estructural" y "año complicado en empresa madura".
    if op_margin_pct is not None and op_margin_pct < -5.0:
        return "recovery"

    # Hipercrecimiento: CAGR elevado en empresa fundamentalmente sana
    growth = max((g for g in [fcf_cagr_pct, rev_cagr_pct] if g is not None), default=None)
    if growth is not None and growth > 30:
        return "hypergrowth"

    return "mature"


def _calc_roic_norm(historical: dict, tax_rate: float = 0.25) -> Optional[float]:
    """Mediana del ROIC histórico anual."""
    ebit_s = {e["year"]: e["ebit"]   for e in historical.get("ebit_history",  [])
               if isinstance(e.get("ebit"), (int, float))}
    eq_s   = {e["year"]: e["equity"] for e in historical.get("equity_history",[])
               if isinstance(e.get("equity"), (int, float))}
    dt_s   = {e["year"]: e.get("total_debt", 0) for e in historical.get("debt_history",  [])}
    ca_s   = {e["year"]: e.get("cash",       0) for e in historical.get("cash_history",   [])}

    roics = []
    for yr in sorted(set(ebit_s) & set(eq_s)):
        ic = eq_s[yr] + dt_s.get(yr, 0) - ca_s.get(yr, 0)
        if ic > 0:
            roics.append(ebit_s[yr] * (1 - tax_rate) / ic * 100)
    return round(statistics.median(roics), 2) if roics else None


def _calc_s2c(rev_ttm: float, historical: dict) -> Optional[float]:
    """Revenue TTM / Invested Capital (año más reciente del balance)."""
    eq_s = {e["year"]: e["equity"] for e in historical.get("equity_history",[])
             if isinstance(e.get("equity"), (int, float))}
    dt_s = {e["year"]: e.get("total_debt", 0) for e in historical.get("debt_history",[])}
    ca_s = {e["year"]: e.get("cash",       0) for e in historical.get("cash_history", [])}
    if not eq_s:
        return None
    yr = max(eq_s)
    ic = eq_s[yr] + dt_s.get(yr, 0) - ca_s.get(yr, 0)
    return round(rev_ttm / ic, 4) if ic > 0 else None


# ─────────────────────────────────────────────────────────────────────────────
# Proyecciones
# ─────────────────────────────────────────────────────────────────────────────

def _project_fcf_mature(fcf0: float, g: float, years: int = 10) -> list:
    fcf, fcfs = fcf0, []
    for _ in range(years):
        fcf *= (1 + g / 100)
        fcfs.append(fcf)
    return fcfs


def _project_fcf_3phase(fcf0: float,
                         roic_norm:   float,
                         s2c:         float,
                         g_terminal:  float = 2.0,
                         years:       int   = 10,
                         phase1_end:  int   = 3,
                         phase2_end:  int   = 7,
                         roic_factor: float = 1.0,
                         cap_g1:      float = 35.0) -> tuple:
    """
    Retorna (fcfs, rates, g1_used).
    rates[i] = tasa aplicada en el año i+1.
    """
    roic_use = min(roic_norm * roic_factor, 100.0)
    rr       = min(s2c / (1 + s2c), 0.80)
    g1       = max(min(roic_use * rr, cap_g1), g_terminal + 0.5)
    g_mid    = max((g1 + g_terminal) / 2, g_terminal + 0.5)

    fcf, fcfs, rates = fcf0, [], []
    for i in range(1, years + 1):
        if i <= phase1_end:
            g = g1
        elif i <= phase2_end:
            t = (i - phase1_end) / (phase2_end - phase1_end)
            g = g1 + (g_mid - g1) * t
        else:
            t = (i - phase2_end) / max(years - phase2_end, 1)
            g = g_mid + (g_terminal - g_mid) * t
        rates.append(round(g, 3))
        fcf *= (1 + g / 100)
        fcfs.append(fcf)
    return fcfs, rates, g1


def _project_fcf_recovery(fcf0: float, revenue: float,
                           target_margin_pct: float, g_rev: float,
                           g_terminal: float, years: int = 10,
                           scenario_factor: float = 1.0) -> list:
    rev_final  = revenue * ((1 + g_rev / 100) ** years)
    fcf_target = rev_final * (target_margin_pct / 100) * scenario_factor
    return [fcf0 + (fcf_target - fcf0) * (i / years) ** 1.5
            for i in range(1, years + 1)]


# ─────────────────────────────────────────────────────────────────────────────
# DCF Core
# ─────────────────────────────────────────────────────────────────────────────

def _dcf_value(fcfs: list, wacc_pct: float,
               terminal_g_pct: float, shares: float) -> dict:
    r = wacc_pct / 100
    g = terminal_g_pct / 100
    if r <= g:
        g = r - 0.01

    pv_fcfs       = [fcf / (1 + r) ** i for i, fcf in enumerate(fcfs, 1)]
    tv            = fcfs[-1] * (1 + g) / (r - g)
    pv_tv         = tv / (1 + r) ** len(fcfs)
    total_pv_fcf  = sum(pv_fcfs)
    enterprise_val = total_pv_fcf + pv_tv
    eq_per_share  = enterprise_val / shares if shares and shares > 0 else None

    return {
        "pv_fcfs":                pv_fcfs,
        "projected_fcfs":         fcfs,
        "total_pv_fcf":           total_pv_fcf,
        "pv_terminal":            pv_tv,
        "terminal_value":         tv,
        "enterprise_value":       enterprise_val,
        "equity_value_per_share": eq_per_share,
    }


# ─────────────────────────────────────────────────────────────────────────────
# DCF Inverso
# ─────────────────────────────────────────────────────────────────────────────

def _implied_growth(price: float, fcf0: float, wacc_pct: float,
                    terminal_g_pct: float, shares: float,
                    years: int = 10, tol: float = 0.01) -> Optional[float]:
    if not (price and fcf0 and shares and shares > 0 and wacc_pct):
        return None
    lo, hi = -50.0, 300.0

    def _val(g):
        return (_dcf_value(_project_fcf_mature(fcf0, g, years),
                           wacc_pct, terminal_g_pct, shares
                           )["equity_value_per_share"] or 0)
    try:
        for _ in range(80):
            mid = (lo + hi) / 2
            if abs(_val(mid) - price) < tol:
                return round(mid, 2)
            lo, hi = (mid, hi) if _val(mid) < price else (lo, mid)
        return round((lo + hi) / 2, 2)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Función principal
# ─────────────────────────────────────────────────────────────────────────────

def run_dcf(raw_data:       dict,
            metrics:        dict,
            years:          int   = 10,
            terminal_g_pct: float = 2.0,
            wacc_override:  Optional[float] = None,
            roic_override:  Optional[float] = None) -> dict:
    """
    Parámetros:
        wacc_override  : WACC manual (slider UI)
        roic_override  : ROIC normalizado manual (slider UI, hipercrecimiento)
    """
    cur       = raw_data.get("current_data",    {})
    hist      = raw_data.get("historical_data", {})
    summ      = metrics.get("summary",          {})
    wacc_data = raw_data.get("wacc",            {})

    price  = _safe(cur.get("share_price"))
    shares = _safe(cur.get("shares_outstanding"))
    rev    = _safe(cur.get("revenue_ttm"))
    mktcap = _safe(cur.get("market_cap"))

    # Fix shares para acciones de clase preferente / bolsas europeas:
    # si price × shares difiere del market_cap en más de 2×, las shares reportadas
    # son solo una clase parcial → inferir total desde market_cap / price.
    # (Cubre tanto JSONs nuevos como los ya generados antes del fix del collector.)
    if price and shares and mktcap and price > 0 and shares > 0:
        _implied = mktcap / price
        _ratio   = _implied / shares
        if _ratio > 2.0 or _ratio < 0.5:
            shares = _implied   # usar shares totales implícitas

    # ── Tipo de cambio (FX) ───────────────────────────────────────────────────
    fx_info      = raw_data.get("fx_info", {})
    currency     = fx_info.get("currency", "USD")
    fx_rate      = fx_info.get("fx_to_usd")        # None si no soportada
    fx_supported = fx_info.get("fx_supported", True)
    fx_note      = fx_info.get("fx_note", "")

    # Moneda no soportada → no se puede calcular DCF confiable
    currency_warning = None
    if not fx_supported and fx_rate is None:
        currency_warning = (
            f"Divisa '{currency}' no soportada para conversión automática. "
            f"Los valores del DCF no son confiables y no se muestran."
        )

    # Detección secundaria para JSONs generados antes del fix del collector:
    # si currency="USD" pero P/S < 0.10 o revenue/share > precio × 10, los
    # datos financieros probablemente están en moneda local (CNY típicamente).
    if (currency_warning is None and currency == "USD"
            and price and shares and rev and mktcap
            and shares > 0 and rev > 0 and price > 0):
        _ps  = mktcap / rev
        _rps = rev / shares
        if _ps < 0.20 or _rps > price * 5:
            currency_warning = (
                f"Los estados financieros parecen estar en moneda local (P/S={_ps:.3f}, "
                f"revenue/share={_rps:.1f} vs precio {price:.2f}). "
                f"Re-analiza el ticker para aplicar la conversión de moneda correcta."
            )

    # Factor de escala para convertir FCF/Revenue de moneda local a USD
    # Si es USD (fx_rate=1.0) o FX no disponible, se usa 1.0 sin conversión
    fx = fx_rate if (fx_rate and fx_rate > 0) else 1.0

    # ── FCF normalizado en USD ────────────────────────────────────────────────
    fcf_series  = hist.get("free_cash_flow_history", [])
    rev_series  = hist.get("revenue_history", [])
    margin_norm = _fcf_margin_norm(fcf_series, rev_series)

    # FCF normalizado = mediana(FCF_margin histórico) × Revenue_TTM × FX
    # Revenue_TTM está en moneda local → × FX lo lleva a USD
    # Margin es adimensional (ratio), no necesita conversión
    fcf0 = _normalize_fcf(fcf_series,
                           fcf_margin_pct=margin_norm,
                           rev_ttm=(rev * fx) if rev else None)

    # Si el FX no estaba disponible pero el detector de moneda tampoco disparó
    # warning (caso FX=1.0 con moneda no-USD), verificamos adicionalmente
    if currency_warning is None and currency != "USD" and fx == 1.0:
        # FX falló en runtime → advertencia secundaria
        currency_warning = (
            f"No se pudo obtener el tipo de cambio {currency}/USD en tiempo real. "
            f"Los valores del DCF pueden ser incorrectos — re-analiza el ticker para actualizar."
        )

    wacc_calc = _safe(wacc_data.get("wacc"))
    # Piso mínimo de WACC: ninguna empresa tiene costo de capital real < 5%.
    # WACCs menores suelen ser artefactos de datos (beta mal calculado, deuda 0, etc.)
    WACC_FLOOR = 5.0
    wacc_base = wacc_override if wacc_override is not None else max(wacc_calc or 10.0, WACC_FLOOR)

    # ── Prima de riesgo país ──────────────────────────────────────────────────
    # Empresas chinas (PDD, BABA, JD, NIO, etc.) cotizan con descuento estructural
    # por riesgo de delisting, VIE structure, regulación y opacidad contable.
    # El modelo DCF puro sin este ajuste sobrevalúa sistemáticamente estos ADRs.
    # Prima aplicada solo si el usuario NO está sobreescribiendo el WACC manualmente.
    company_info = raw_data.get("company_info", {})
    country      = (company_info.get("country") or "").strip()
    exchange     = (company_info.get("exchange") or "").strip().upper()

    # Detectar empresas de riesgo elevado por país/exchange
    CHINA_COUNTRIES  = {"China", "Hong Kong"}
    CHINA_EXCHANGES  = {"HKG", "SHH", "SHZ", "HKSE"}   # exchanges chinos
    is_china_risk    = (country in CHINA_COUNTRIES or exchange in CHINA_EXCHANGES)

    # Otros mercados emergentes con prima moderada (Brasil, India, etc.)
    EM_COUNTRIES     = {"Brazil", "India", "Mexico", "Indonesia",
                        "Argentina", "Turkey", "Russia", "Pakistan"}
    is_em_risk       = country in EM_COUNTRIES

    country_risk_premium = 0.0
    country_risk_note    = None

    if wacc_override is None:   # solo aplicar si no hay override manual
        if is_china_risk:
            country_risk_premium = 3.5
            country_risk_note = (
                f"Prima de riesgo país +{country_risk_premium:.1f}% aplicada "
                f"({country or exchange}) — riesgo VIE, regulatorio y de delisting."
            )
        elif is_em_risk:
            country_risk_premium = 2.0
            country_risk_note = (
                f"Prima de riesgo país +{country_risk_premium:.1f}% aplicada "
                f"({country}) — mercado emergente."
            )

    wacc_base = wacc_base + country_risk_premium

    fcf_cagr  = _safe(summ.get("fcf_cagr_pct"))
    rev_cagr  = _safe(summ.get("revenue_cagr_pct"))
    fcf_ttm   = _safe(cur.get("free_cash_flow_ttm"))
    # FCF margin TTM en moneda local (adimensional — no necesita FX)
    rev_local = _safe(cur.get("revenue_ttm"))  # en moneda local
    fcf_margin_ttm = (fcf_ttm / rev_local * 100) if (fcf_ttm and rev_local and rev_local > 0) else None
    op_margin      = _safe(cur.get("operating_margin_pct"))

    # ── Detección de estrategia — por frecuencia de FCF negativos ────────────
    fcf_neg_count = _count_negative_fcf(fcf_series, window=5)
    strategy      = _detect_strategy(fcf_neg_count, fcf_cagr, rev_cagr, op_margin)

    # Razón legible para mostrar en UI
    if strategy == "recovery":
        if fcf_neg_count >= 3:
            strategy_reason = f"FCF negativo en {fcf_neg_count}/5 años recientes"
        else:
            strategy_reason = f"Margen operativo negativo ({op_margin:.1f}%)" if op_margin else "Margen operativo negativo"
    elif strategy == "hypergrowth":
        strategy_reason = "Revenue/FCF CAGR > 30%"
    else:
        if fcf_neg_count in (1, 2):
            strategy_reason = f"FCF neg. en {fcf_neg_count}/5 años (cíclico) — tratado como maduro"
        else:
            strategy_reason = "CAGR ≤ 30%, FCF estructuralmente positivo"

    ref_growth = max((g for g in [fcf_cagr, rev_cagr] if g is not None), default=5.0)

    # Hipercrecimiento inputs
    roic_norm_calc = _calc_roic_norm(hist)
    roic_norm      = roic_override if roic_override is not None else (roic_norm_calc or 25.0)
    s2c            = _calc_s2c(rev, hist) if rev else None
    s2c_use        = s2c or 1.0

    # ── Proyecciones ──────────────────────────────────────────────────────────
    scenarios = {}
    target_margin = 8.0      # solo para recovery
    fcf_margins_pos = []

    if strategy == "mature":
        for label, factor in [("base", 1.0), ("bear", 0.70), ("bull", 1.20)]:
            g_adj    = ref_growth * factor
            wacc_adj = wacc_base + (2.0 if label == "bear" else (-1.0 if label == "bull" else 0))
            fcfs     = _project_fcf_mature(fcf0, g_adj, years)
            result   = _dcf_value(fcfs, wacc_adj, terminal_g_pct, shares)
            scenarios[label] = {"growth_rate_pct": round(g_adj, 2),
                                 "wacc_pct":        round(wacc_adj, 2), **result}

    elif strategy == "hypergrowth":
        configs = {
            "bear": {"roic_factor": 0.6, "cap": 25.0, "wacc_delta":  2.0},
            "base": {"roic_factor": 1.0, "cap": 35.0, "wacc_delta":  0.0},
            "bull": {"roic_factor": 1.2, "cap": 45.0, "wacc_delta": -1.0},
        }
        for label, cfg in configs.items():
            wacc_adj = wacc_base + cfg["wacc_delta"]
            fcfs, rates, g1 = _project_fcf_3phase(
                fcf0        = fcf0,
                roic_norm   = roic_norm,
                s2c         = s2c_use,
                g_terminal  = terminal_g_pct,
                years       = years,
                roic_factor = cfg["roic_factor"],
                cap_g1      = cfg["cap"],
            )
            result = _dcf_value(fcfs, wacc_adj, terminal_g_pct, shares)
            rr_used = min(s2c_use / (1 + s2c_use), 0.80)
            scenarios[label] = {
                "growth_rate_pct":   round(g1, 2),
                "growth_rates":      rates,
                "wacc_pct":          round(wacc_adj, 2),
                "roic_norm_pct":     round(roic_norm * cfg["roic_factor"], 2),
                "s2c":               round(s2c_use, 2),
                "reinvestment_rate": round(rr_used * 100, 2),
                **result,
            }

    else:  # recovery
        fcf_margins_pos = [
            e.get("free_cash_flow", 0) / max(r.get("revenue", 1), 1) * 100
            for e, r in zip(hist.get("free_cash_flow_history", []),
                            hist.get("revenue_history", []))
            if e.get("free_cash_flow", 0) > 0
        ]
        target_margin = (sorted(fcf_margins_pos)[len(fcf_margins_pos) // 2]
                         if fcf_margins_pos else 8.0)
        for label, factor in [("base", 1.0), ("bear", 0.70), ("bull", 1.20)]:
            wacc_adj  = wacc_base + (2.0 if label == "bear" else (-1.0 if label == "bull" else 0))
            g_rev_use = rev_cagr or 10.0
            fcfs      = _project_fcf_recovery(fcf0, rev or 1.0, target_margin,
                                              g_rev_use, terminal_g_pct, years, factor)
            result    = _dcf_value(fcfs, wacc_adj, terminal_g_pct, shares)
            scenarios[label] = {"growth_rate_pct":   round(g_rev_use, 2),
                                 "target_margin_pct": round(target_margin, 2),
                                 "wacc_pct":          round(wacc_adj, 2), **result}

    # ── Sensibilidad ──────────────────────────────────────────────────────────
    wacc_range = [round(wacc_base + d, 2) for d in (-2, -1, 0, 1, 2, 3)]

    if strategy == "hypergrowth":
        roic_range  = [round(max(5, roic_norm + d), 2) for d in (-20, -10, 0, 10, 20)]
        sensitivity = {"wacc_range": wacc_range, "growth_range": roic_range,
                       "growth_label": "ROIC norm. (%)", "matrix": []}
        for w in wacc_range:
            row = []
            for rn in roic_range:
                fp, _, _ = _project_fcf_3phase(fcf0, rn, s2c_use,
                                                terminal_g_pct, years, cap_g1=35.0)
                row.append(round(
                    _dcf_value(fp, w, terminal_g_pct, shares
                               )["equity_value_per_share"] or 0, 2))
            sensitivity["matrix"].append(row)
    else:
        g_range     = [round(max(0, ref_growth + d), 2) for d in (-10, -5, 0, 5, 10)]
        sensitivity = {"wacc_range": wacc_range, "growth_range": g_range,
                       "growth_label": "Crecimiento (%)", "matrix": []}
        for w in wacc_range:
            row = []
            for g in g_range:
                if strategy == "recovery":
                    fp = _project_fcf_recovery(
                        fcf0, rev or 1.0,
                        target_margin if fcf_margins_pos else 8.0,
                        g, terminal_g_pct, years)
                else:
                    fp = _project_fcf_mature(fcf0, g, years)
                row.append(round(
                    _dcf_value(fp, w, terminal_g_pct, shares
                               )["equity_value_per_share"] or 0, 2))
            sensitivity["matrix"].append(row)

    # ── Outputs ───────────────────────────────────────────────────────────────
    impl_g     = _implied_growth(price, fcf0, wacc_base, terminal_g_pct, shares, years)
    base_price = scenarios.get("base", {}).get("equity_value_per_share")
    mos        = (round((base_price - price) / price * 100, 2)
                  if base_price and price and price > 0 else None)

    # ── Sanity check: P/FCF implícito ────────────────────────────────────────
    # El DCF produce un equity_value que implica cierto P/FCF.
    # Si ese múltiplo es > 80x o > 3x el P/FCF actual del mercado, el modelo
    # está en territorio especulativo y conviene señalarlo explícitamente.
    # No cambia el resultado — solo añade contexto para interpretarlo.
    pfcf_warning       = None
    pfcf_market        = None
    pfcf_dcf_implied   = None
    pfcf_ratio_vs_mkt  = None

    if fcf0 and fcf0 > 0 and mktcap and mktcap > 0 and base_price and base_price > 0:
        pfcf_market = round(mktcap / fcf0, 1)

        # P/FCF implícito por el DCF: equity_value_total / FCF0
        base_eq_total = base_price * shares if shares else None
        if base_eq_total:
            pfcf_dcf_implied  = round(base_eq_total / fcf0, 1)
            pfcf_ratio_vs_mkt = round(pfcf_dcf_implied / pfcf_market, 2) if pfcf_market > 0 else None

            if pfcf_dcf_implied > 80:
                pfcf_warning = (
                    f"El precio DCF implica un P/FCF de {pfcf_dcf_implied:.0f}x "
                    f"(mercado actual: {pfcf_market:.0f}x). "
                    f"Múltiplo elevado — el resultado es sensible al FCF base y "
                    f"a la tasa de crecimiento proyectada."
                )
            elif pfcf_ratio_vs_mkt and pfcf_ratio_vs_mkt > 3.0:
                pfcf_warning = (
                    f"El precio DCF ({pfcf_dcf_implied:.0f}x P/FCF) es "
                    f"{pfcf_ratio_vs_mkt:.1f}x el múltiplo actual del mercado "
                    f"({pfcf_market:.0f}x). Revisar supuestos de FCF base."
                )

    return {
        "ticker":   raw_data.get("ticker"),
        "strategy": strategy,
        "strategy_reason": strategy_reason,
        "inputs": {
            "fcf_normalized":     round(fcf0, 0) if fcf0 else None,
            "fcf_margin_norm_pct": round(margin_norm, 2) if margin_norm else None,
            "fcf_neg_count":      fcf_neg_count,
            "shares":             shares,
            "price":              price,
            "revenue_ttm":        rev,
            "fcf_margin_ttm_pct": round(fcf_margin_ttm, 2) if fcf_margin_ttm else None,
            "wacc_base_pct":      round(wacc_base, 2),
            "wacc_before_country_risk": round(wacc_base - country_risk_premium, 2),
            "country_risk_premium_pct": country_risk_premium if country_risk_premium else None,
            "terminal_g_pct":     terminal_g_pct,
            "ref_growth_pct":     round(ref_growth, 2),
            "fcf_cagr_pct":       fcf_cagr,
            "rev_cagr_pct":       rev_cagr,
            "projection_years":   years,
            "roic_norm_pct":      round(roic_norm, 2)      if roic_norm      else None,
            "roic_norm_calc_pct": round(roic_norm_calc, 2) if roic_norm_calc else None,
            "s2c":                round(s2c, 2)            if s2c            else None,
        },
        "scenarios":            scenarios,
        "sensitivity":          sensitivity,
        "implied_growth_pct":   impl_g,
        "margin_of_safety_pct": mos,
        "currency_warning":     currency_warning,
        "country_risk_note":    country_risk_note,
        "pfcf_sanity": {
            "pfcf_market":       pfcf_market,
            "pfcf_dcf_implied":  pfcf_dcf_implied,
            "pfcf_ratio_vs_mkt": pfcf_ratio_vs_mkt,
            "warning":           pfcf_warning,
        },
        "fx": {
            "currency":     currency,
            "fx_rate":      fx_rate,
            "fx_supported": fx_supported,
            "fx_note":      fx_note,
            "revenue_usd":  round(rev * fx, 0) if rev else None,
        },
    }