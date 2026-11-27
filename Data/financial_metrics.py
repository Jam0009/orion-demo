"""
Financial Metrics Calculator
============================
Calcula índices y métricas financieras a partir de los datos
recolectados por financial_data_collector.py.

Categorías:
  - Basic      : EPS, P/E, P/B
  - Profitability : ROE, Net Profit Margin
  - Liquidity  : Current Ratio, Working Capital
  - Growth     : EPS CAGR, Revenue CAGR, Net Income CAGR

Uso independiente:
    python financial_metrics.py Data/Stock_data/AAPL/AAPL_financial_data_20240101.json

Uso como módulo:
    from Data.financial_metrics import calculate_all_metrics
    metrics = calculate_all_metrics(data_dict)
"""

import sys
import json
from pathlib import Path
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _safe_div(numerator, denominator, decimals: int = 4) -> Optional[float]:
    """División segura; devuelve None si el denominador es 0 o None."""
    try:
        if numerator is None or denominator is None or denominator == 0:
            return None
        return round(numerator / denominator, decimals)
    except Exception:
        return None


def _pct(value, decimals: int = 4) -> Optional[float]:
    """Convierte ratio a porcentaje."""
    return round(value * 100, decimals) if value is not None else None


def _get_series(historical_data: dict, key: str) -> list:
    """Devuelve la lista histórica de un campo o [] si no existe."""
    return historical_data.get(key, [])


def _series_values(series: list, value_key: str) -> list:
    """Extrae la lista de valores numéricos de una serie [{year, value_key}, ...]."""
    return [
        entry[value_key]
        for entry in series
        if isinstance(entry.get(value_key), (int, float))
    ]


def _series_by_year(series: list, value_key: str) -> dict:
    """Convierte una serie a {year: value}."""
    return {
        entry["year"]: entry[value_key]
        for entry in series
        if isinstance(entry.get(value_key), (int, float))
    }


def _cagr(values: list, periods: Optional[int] = None) -> Optional[float]:
    """
    Calcula el CAGR de una lista de valores ordenada cronológicamente.
    Si `periods` es None usa len(values) - 1.
    Devuelve None si hay menos de 2 valores o si el valor inicial es <= 0.
    """
    # Filtrar None / 0 inicial
    vals = [v for v in values if isinstance(v, (int, float))]
    if len(vals) < 2:
        return None
    start, end = vals[0], vals[-1]
    n = periods if periods is not None else (len(vals) - 1)
    if n <= 0 or start <= 0:
        return None
    try:
        cagr = (end / start) ** (1 / n) - 1
        return round(cagr * 100, 4)   # en %
    except Exception:
        return None


def _note(notes: list, msg: str):
    """Añade un mensaje de nota a la lista."""
    notes.append(msg)


# ──────────────────────────────────────────────────────────────────────────────
# 1. BASIC METRICS
# ──────────────────────────────────────────────────────────────────────────────

def calc_basic(current: dict, historical: dict) -> dict:
    """
    EPS (TTM, forward, histórico)
    P/E ratio (trailing, forward)
    P/B ratio
    """
    notes = []
    price   = current.get("share_price")
    eps_ttm = current.get("eps_ttm")
    eps_fwd = current.get("eps_forward")
    bvps    = current.get("book_value_per_share")

    # ── P/E trailing ─────────────────────────────────────────────────────────
    pe_trailing = current.get("pe_ratio_trailing")          # ya lo tiene el collector
    if pe_trailing is None:
        pe_trailing = _safe_div(price, eps_ttm)
        if pe_trailing:
            _note(notes, "P/E trailing calculado como Price / EPS TTM.")

    # ── P/E forward ──────────────────────────────────────────────────────────
    pe_forward = current.get("pe_ratio_forward")
    if pe_forward is None:
        pe_forward = _safe_div(price, eps_fwd)
        if pe_forward:
            _note(notes, "P/E forward calculado como Price / EPS forward.")

    # ── P/B ──────────────────────────────────────────────────────────────────
    pb = current.get("price_to_book")
    if pb is None:
        pb = _safe_div(price, bvps)
        if pb:
            _note(notes, "P/B calculado como Price / Book Value per Share.")

    # ── EPS histórico (ya viene del collector) ────────────────────────────────
    eps_hist = _get_series(historical, "eps_history")

    result = {
        "eps_ttm":            eps_ttm,
        "eps_forward":        eps_fwd,
        "eps_history":        eps_hist,
        "pe_ratio_trailing":  pe_trailing,
        "pe_ratio_forward":   pe_forward,
        "price_to_book":      pb,
        "share_price_used":   price,
        "notes":              notes,
    }
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 2. PROFITABILITY METRICS
# ──────────────────────────────────────────────────────────────────────────────

def calc_profitability(current: dict, historical: dict) -> dict:
    """
    ROE  = Net Income / Shareholder Equity
    ROA  = Net Income / Total Assets  (si disponible)
    Net Profit Margin = Net Income / Revenue
    Gross Margin, Operating Margin (histórico)
    """
    notes = []

    # ── ROE ──────────────────────────────────────────────────────────────────
    roe_reported = current.get("return_on_equity")   # ratio, no %
    roe_pct = _pct(roe_reported) if roe_reported is not None else None

    # ROE histórico calculado año a año
    ni_by_year  = _series_by_year(_get_series(historical, "net_income_history"),  "net_income")
    eq_by_year  = _series_by_year(_get_series(historical, "equity_history"),       "equity")
    rev_by_year = _series_by_year(_get_series(historical, "revenue_history"),      "revenue")

    roe_history = []
    for year in sorted(set(ni_by_year) & set(eq_by_year)):
        ni  = ni_by_year[year]
        eq  = eq_by_year[year]
        val = _safe_div(ni, eq)
        if val is not None:
            roe_history.append({"year": year, "roe_pct": round(val * 100, 4)})

    # ── ROA ──────────────────────────────────────────────────────────────────
    roa_pct = _pct(current.get("return_on_assets"))

    # ── Net Profit Margin ─────────────────────────────────────────────────────
    npm_ttm = None
    ni_ttm  = current.get("net_income_ttm")
    rev_ttm = current.get("revenue_ttm")
    if ni_ttm and rev_ttm:
        npm_ttm = _safe_div(ni_ttm, rev_ttm)
        npm_ttm = _pct(npm_ttm)
    elif current.get("profit_margin_pct") is not None:
        npm_ttm = current["profit_margin_pct"]
        _note(notes, "Net Profit Margin TTM tomado de Yahoo Finance directamente.")

    # NPM histórico
    npm_history = []
    for year in sorted(set(ni_by_year) & set(rev_by_year)):
        ni  = ni_by_year[year]
        rev = rev_by_year[year]
        val = _safe_div(ni, rev)
        if val is not None:
            npm_history.append({"year": year, "net_profit_margin_pct": round(val * 100, 4)})

    # ── Márgenes (del collector) ──────────────────────────────────────────────
    gross_margin_history     = _get_series(historical, "gross_margin_history")
    operating_margin_history = _get_series(historical, "operating_margin_history")

    result = {
        "roe_ttm_pct":               roe_pct,
        "roe_history":               roe_history,
        "roa_ttm_pct":               roa_pct,
        "net_profit_margin_ttm_pct": npm_ttm,
        "net_profit_margin_history": npm_history,
        "gross_margin_ttm_pct":      current.get("gross_margin_pct"),
        "gross_margin_history":      gross_margin_history,
        "operating_margin_ttm_pct":  current.get("operating_margin_pct"),
        "operating_margin_history":  operating_margin_history,
        "notes":                     notes,
    }
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 3. LIQUIDITY METRICS
# ──────────────────────────────────────────────────────────────────────────────

def calc_liquidity(current: dict, historical: dict) -> dict:
    """
    Current Ratio  = Activos Circulantes / Pasivos Circulantes
    Working Capital = (Activos Circulantes - Pasivos Circulantes) / Deuda Total

    Estrategia de fallback para datos actuales:
      1. Usa current_assets / current_liabilities de current_data (info de Yahoo)
      2. Si no están, toma el año más reciente de los históricos del balance sheet
    """
    notes = []

    # ── Datos actuales: intentar desde current_data primero ──────────────────
    ca = current.get("current_assets")
    cl = current.get("current_liabilities")
    td = current.get("total_debt")

    # Fallback: usar el año más reciente de los históricos si current_data tiene N/A
    ca_hist_series = _get_series(historical, "current_assets_history")
    cl_hist_series = _get_series(historical, "current_liabilities_history")
    dt_hist_series = _get_series(historical, "debt_history")

    if ca is None and ca_hist_series:
        ca = ca_hist_series[-1].get("current_assets")
        if ca is not None:
            _note(notes, "Current Assets actuales tomados del año más reciente del balance histórico.")

    if cl is None and cl_hist_series:
        cl = cl_hist_series[-1].get("current_liabilities")
        if cl is not None:
            _note(notes, "Current Liabilities actuales tomadas del año más reciente del balance histórico.")

    if td is None and dt_hist_series:
        td = dt_hist_series[-1].get("total_debt")
        if td is not None:
            _note(notes, "Total Debt actual tomado del año más reciente del balance histórico.")

    # ── Current Ratio actual ──────────────────────────────────────────────────
    #    Current Ratio = Activos Circulantes / Pasivos Circulantes
    cr_current = _safe_div(ca, cl)
    if cr_current is None:
        _note(notes, "Current Ratio no calculable: faltan activos o pasivos circulantes.")

    # ── Working Capital actual ────────────────────────────────────────────────
    #    Working Capital = (Activos Circulantes - Pasivos Circulantes) / Deuda Total
    wc_current = None
    if ca is not None and cl is not None and td is not None and td != 0:
        wc_current = round((ca - cl) / td, 4)
    elif ca is not None and cl is not None and td is None:
        _note(notes, "Working Capital no calculable: deuda total no disponible.")
    elif ca is None or cl is None:
        _note(notes, "Working Capital no calculable: faltan activos o pasivos circulantes.")

    # ── Histórico año a año ───────────────────────────────────────────────────
    ca_by_year = _series_by_year(ca_hist_series, "current_assets")
    cl_by_year = _series_by_year(cl_hist_series, "current_liabilities")
    dt_by_year = _series_by_year(dt_hist_series, "total_debt")

    current_ratio_history   = []
    working_capital_history = []

    for year in sorted(set(ca_by_year) & set(cl_by_year)):
        ca_v = ca_by_year[year]
        cl_v = cl_by_year[year]

        cr = _safe_div(ca_v, cl_v)
        if cr is not None:
            current_ratio_history.append({"year": year, "current_ratio": cr})

        # Working Capital histórico con deuda total si está disponible
        if ca_v is not None and cl_v is not None:
            td_v = dt_by_year.get(year)
            if td_v is not None and td_v != 0:
                wc_val = round((ca_v - cl_v) / td_v, 4)
                working_capital_history.append({"year": year, "working_capital": wc_val})
            else:
                # Sin deuda total: guardar el valor absoluto como referencia
                working_capital_history.append({
                    "year":             year,
                    "working_capital":  None,   # no calculable ese año
                    "wc_absolute":      round(ca_v - cl_v, 2),
                })

    result = {
        "current_ratio_current":    cr_current,
        "working_capital_current":  wc_current,
        "current_ratio_history":    current_ratio_history,
        "working_capital_history":  working_capital_history,
        "notes":                    notes,
    }
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 4. GROWTH METRICS
# ──────────────────────────────────────────────────────────────────────────────

def calc_growth(historical: dict) -> dict:
    """
    CAGR de EPS, Revenue y Net Income.
    Se calcula sobre todos los periodos disponibles (hasta 5 años).
    También se reportan las tasas de crecimiento YoY.
    """
    notes = []

    def yoy_growth(series: list, value_key: str, label: str) -> list:
        """Tasa de crecimiento año sobre año."""
        result = []
        entries = [(e["year"], e[value_key]) for e in series
                   if isinstance(e.get(value_key), (int, float))]
        entries.sort(key=lambda x: x[0])
        for i in range(1, len(entries)):
            prev_year, prev_val = entries[i - 1]
            curr_year, curr_val = entries[i]
            if prev_val and prev_val != 0:
                growth = round((curr_val / prev_val - 1) * 100, 4)
                result.append({"year": curr_year, label: growth})
        return result

    # ── EPS ──────────────────────────────────────────────────────────────────
    eps_series = _get_series(historical, "eps_history")
    eps_values = _series_values(eps_series, "eps")
    eps_cagr   = _cagr(eps_values)
    eps_yoy    = yoy_growth(eps_series, "eps", "eps_growth_pct")

    if eps_cagr is None:
        _note(notes, "EPS CAGR no calculable: datos insuficientes o EPS inicial ≤ 0.")

    # ── Revenue ───────────────────────────────────────────────────────────────
    rev_series = _get_series(historical, "revenue_history")
    rev_values = _series_values(rev_series, "revenue")
    rev_cagr   = _cagr(rev_values)
    rev_yoy    = yoy_growth(rev_series, "revenue", "revenue_growth_pct")

    if rev_cagr is None:
        _note(notes, "Revenue CAGR no calculable: datos insuficientes.")

    # ── Net Income ────────────────────────────────────────────────────────────
    ni_series = _get_series(historical, "net_income_history")
    ni_values = _series_values(ni_series, "net_income")
    ni_cagr   = _cagr(ni_values)
    ni_yoy    = yoy_growth(ni_series, "net_income", "net_income_growth_pct")

    if ni_cagr is None:
        _note(notes, "Net Income CAGR no calculable: datos insuficientes o NI inicial ≤ 0.")

    # ── FCF ───────────────────────────────────────────────────────────────────
    fcf_series = _get_series(historical, "free_cash_flow_history")
    fcf_values = _series_values(fcf_series, "free_cash_flow")
    fcf_cagr   = _cagr(fcf_values)
    fcf_yoy    = yoy_growth(fcf_series, "free_cash_flow", "fcf_growth_pct")

    # Periodos efectivos usados
    periods_info = {
        "eps_periods":        len(eps_values),
        "revenue_periods":    len(rev_values),
        "net_income_periods": len(ni_values),
        "fcf_periods":        len(fcf_values),
    }

    result = {
        # CAGR (en %)
        "eps_cagr_pct":        eps_cagr,
        "revenue_cagr_pct":    rev_cagr,
        "net_income_cagr_pct": ni_cagr,
        "fcf_cagr_pct":        fcf_cagr,

        # YoY
        "eps_yoy_growth":        eps_yoy,
        "revenue_yoy_growth":    rev_yoy,
        "net_income_yoy_growth": ni_yoy,
        "fcf_yoy_growth":        fcf_yoy,

        "periods_used": periods_info,
        "notes":        notes,
    }
    return result


# ──────────────────────────────────────────────────────────────────────────────
# ROIC
# ──────────────────────────────────────────────────────────────────────────────

def calc_roic(current: dict, historical: dict, tax_rate: float = 0.25,
              company_info: dict = None) -> dict:
    """
    Calcula el ROIC (Return on Invested Capital).

    Fórmula general:
        NOPAT            = EBIT × (1 - tax_rate)
        Invested Capital = Total Debt + Total Equity - Cash & Equivalents
        ROIC (%)         = NOPAT / Invested Capital × 100

    Excepción — Sector Financiero (bancos, fintechs, seguros, etc.):
        El cash en bancos son depósitos de clientes (pasivo operativo), no caja
        libre. Restar el cash produce un IC negativo sin sentido económico.
        Para estos sectores se usa IC = Equity, lo que hace que ROIC ≈ ROE
        ajustado por impuestos — métrica correcta para instituciones financieras.

    NOTA: El Capital Invertido se toma siempre del balance histórico más
    reciente (no de current_data), ya que current_data puede tener
    inconsistencias de moneda/escala en empresas internacionales (ADRs, HKD,
    CNY, etc.) donde book_value_per_share y shares_outstanding son de fuentes
    distintas.
    """
    # ── Detección de sector financiero ───────────────────────────────────────
    _FINANCIAL_SECTORS = {"Financial Services", "Financials"}
    _FINANCIAL_INDUSTRIES = {
        "Banks - Regional", "Banks - Diversified",
        "Credit Services", "Insurance - Life",
        "Insurance - Property & Casualty", "Insurance - Diversified",
        "Insurance - Specialty", "Insurance Brokers",
        "Asset Management", "Capital Markets",
        "Mortgage Finance", "Financial Data & Stock Exchanges",
    }
    info     = company_info or {}
    sector   = info.get("sector",   current.get("sector",   ""))
    industry = info.get("industry", current.get("industry", ""))
    is_financial = (
        sector   in _FINANCIAL_SECTORS or
        industry in _FINANCIAL_INDUSTRIES
    )

    result = {"tax_rate_pct": round(tax_rate * 100, 2)}
    notes  = []

    # ── Series históricas (fuente primaria y consistente) ────────────────────
    ebit_s = {e["year"]: e["ebit"]       for e in historical.get("ebit_history",  [])
              if isinstance(e.get("ebit"), (int, float))}
    debt_s = {e["year"]: e["total_debt"] for e in historical.get("debt_history",  [])
              if isinstance(e.get("total_debt"), (int, float))}
    eq_s   = {e["year"]: e["equity"]     for e in historical.get("equity_history",[])
              if isinstance(e.get("equity"), (int, float))}
    cash_s = {e["year"]: e["cash"]       for e in historical.get("cash_history",  [])
              if isinstance(e.get("cash"), (int, float))}

    # ── Helper: calcular IC según tipo de empresa ────────────────────────────
    def _invested_capital(eq, debt, cash, is_fin):
        if is_fin:
            # Bancos/fintechs: IC = Equity (el cash son depósitos de clientes)
            return eq
        else:
            return debt + eq - cash

    # ── ROIC actual (TTM): EBIT de current_data + IC del año más reciente ────
    ebit_ttm = current.get("ebit_ttm")

    # Año más reciente del balance que tenga equity Y debt
    ic_years = sorted(set(debt_s) & set(eq_s), reverse=True)
    if ebit_ttm is not None and ic_years:
        yr_last   = ic_years[0]
        eq_last   = eq_s[yr_last]
        debt_last = debt_s[yr_last]
        cash_last = cash_s.get(yr_last, 0)

        nopat = ebit_ttm * (1 - tax_rate)
        ic    = _invested_capital(eq_last, debt_last, cash_last, is_financial)

        if ic and ic != 0:
            result["nopat"]            = round(nopat, 2)
            result["invested_capital"] = round(ic, 2)
            result["roic_pct"]         = round(nopat / ic * 100, 4)
            result["ic_year_used"]     = yr_last
            if is_financial:
                notes.append(
                    f"Sector financiero — IC = Equity del balance {yr_last} "
                    f"(cash excluido: son depósitos de clientes, no caja libre). "
                    f"ROIC ≈ ROE ajustado por impuestos."
                )
            else:
                notes.append(
                    f"Capital Invertido tomado del balance {yr_last} "
                    f"(Equity + Deuda − Cash del estado financiero anual)."
                )
        else:
            notes.append("Capital invertido calculado como 0 o negativo — ROIC no disponible.")
    elif ebit_ttm is None:
        notes.append("ROIC no calculado — EBIT TTM no disponible.")
    else:
        notes.append("ROIC no calculado — sin datos de balance histórico.")

    # ── Serie histórica año a año ────────────────────────────────────────────
    years = sorted(set(ebit_s) & set(debt_s) & set(eq_s))
    roic_history = []
    for yr in years:
        nopat_yr = ebit_s[yr] * (1 - tax_rate)
        ic_yr    = _invested_capital(eq_s[yr], debt_s[yr],
                                     cash_s.get(yr, 0), is_financial)
        if ic_yr and ic_yr != 0:
            roic_history.append({
                "year":             yr,
                "ebit":             round(ebit_s[yr], 2),
                "nopat":            round(nopat_yr, 2),
                "invested_capital": round(ic_yr, 2),
                "roic_pct":         round(nopat_yr / ic_yr * 100, 4),
            })

    result["roic_history"] = roic_history
    result["notes"]        = notes
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Z-Score de Altman
# ──────────────────────────────────────────────────────────────────────────────

# Sectores que usan Z'' (Altman 1977) en lugar del Z original
_ZSCORE_PRIME_SECTORS = {
    "financial services", "financials",
    "utilities",
    "real estate",
}
_ZSCORE_PRIME_INDUSTRIES = {
    "banks - regional", "banks - diversified",
    "insurance - life", "insurance - property & casualty",
    "insurance - diversified", "insurance - specialty",
    "asset management", "capital markets",
    "mortgage finance", "financial data & stock exchanges",
    "credit services",                     # fintechs de crédito (SoFi, Affirm)
    "insurance brokers",
    "utilities - regulated electric",
    "utilities - diversified",
    "reit - diversified", "reit - office", "reit - retail",
    "reit - residential", "reit - industrial", "reit - hotel & motel",
    "reit - specialty", "reit - healthcare facilities",
}

# Límite superior de X4 para evitar que empresas con poca deuda inflen el score
_X4_CAP = 10.0


def _zscore_model(sector: str, industry: str) -> str:
    """
    Devuelve 'original' o 'prime' según el sector/industria.
    Z original  : empresas manufactureras, tecnología, consumo, industriales.
    Z'' (prime) : financieros, utilities, real estate, sin revenue.
    """
    s = (sector   or "").lower().strip()
    i = (industry or "").lower().strip()
    if s in _ZSCORE_PRIME_SECTORS or i in _ZSCORE_PRIME_INDUSTRIES:
        return "prime"
    return "original"


def _zscore_zone(z: float, model: str) -> dict:
    """Clasifica el Z-score en zona de salud financiera."""
    if model == "prime":
        # Z'' — Altman 1977
        if z > 2.6:
            return {"label": "SANO",     "color": "green",  "threshold_safe": 2.6, "threshold_distress": 1.1}
        if z > 1.1:
            return {"label": "ZONA GRIS","color": "orange", "threshold_safe": 2.6, "threshold_distress": 1.1}
        return     {"label": "DISTRESS", "color": "pink",   "threshold_safe": 2.6, "threshold_distress": 1.1}
    else:
        # Z original — Altman 1968
        if z > 2.99:
            return {"label": "SANO",     "color": "green",  "threshold_safe": 2.99, "threshold_distress": 1.81}
        if z > 1.81:
            return {"label": "ZONA GRIS","color": "orange", "threshold_safe": 2.99, "threshold_distress": 1.81}
        return     {"label": "DISTRESS", "color": "pink",   "threshold_safe": 2.99, "threshold_distress": 1.81}


def _calc_zscore_year(ta: float, re: float, ca: float, cl: float,
                       ebit: float, debt: float, rev: float,
                       mktcap_usd: float, fx: float, model: str) -> Optional[dict]:
    """
    Calcula Z-score para un año dado.

    Todos los valores de balance/income están en moneda local → se usan
    como ratios entre sí (adimensionales), no necesitan conversión FX.
    X4 usa market_cap en USD vs deuda en moneda local — se aplica FX a la
    deuda para que ambos estén en USD antes de calcular el ratio.

    Cap de X4: min(ratio, _X4_CAP) — evita que deuda casi nula infle el score.
    """
    if not ta or ta <= 0:
        return None

    wc   = ca - cl
    debt_usd = debt * fx if fx else debt

    x1 = wc   / ta
    x2 = re   / ta
    x3 = ebit / ta
    x4_raw = (mktcap_usd / debt_usd) if debt_usd and debt_usd > 0 else _X4_CAP
    x4 = min(x4_raw, _X4_CAP)

    if model == "prime":
        # Z'' = 6.56·X1 + 3.26·X2 + 6.72·X3 + 1.05·X4  (sin X5)
        z = 6.56*x1 + 3.26*x2 + 6.72*x3 + 1.05*x4
        components = {"x1": round(x1,4), "x2": round(x2,4),
                      "x3": round(x3,4), "x4": round(x4,4), "x5": None}
    else:
        x5 = rev / ta
        # Z  = 1.2·X1 + 1.4·X2 + 3.3·X3 + 0.6·X4 + 1.0·X5
        z = 1.2*x1 + 1.4*x2 + 3.3*x3 + 0.6*x4 + 1.0*x5
        components = {"x1": round(x1,4), "x2": round(x2,4),
                      "x3": round(x3,4), "x4": round(x4,4), "x5": round(x5,4)}

    zone = _zscore_zone(z, model)
    return {
        "z_score":    round(z, 4),
        "zone":       zone["label"],
        "color":      zone["color"],
        "components": components,
        "x4_capped":  x4_raw > _X4_CAP,
        "x4_raw":     round(x4_raw, 4),
    }


def calc_zscore(current: dict, historical: dict, company_info: dict,
                fx: float = 1.0) -> dict:
    """
    Calcula el Z-score de Altman (o Z'') para cada año disponible
    y devuelve la tendencia histórica + el valor más reciente.

    fx : tipo de cambio local→USD (para convertir deuda al calcular X4).
    """
    sector   = company_info.get("sector",   "") or ""
    industry = company_info.get("industry", "") or ""
    model    = _zscore_model(sector, industry)
    mktcap   = current.get("market_cap", 0) or 0

    # Fuentes históricas
    ta_s  = _series_by_year(_get_series(historical, "total_assets_history"),      "total_assets")
    re_s  = _series_by_year(_get_series(historical, "retained_earnings_history"),  "retained_earnings")
    ca_s  = _series_by_year(_get_series(historical, "current_assets_history"),     "current_assets")
    cl_s  = _series_by_year(_get_series(historical, "current_liabilities_history"),"current_liabilities")
    eb_s  = _series_by_year(_get_series(historical, "ebit_history"),               "ebit")
    dt_s  = _series_by_year(_get_series(historical, "debt_history"),               "total_debt")
    rv_s  = _series_by_year(_get_series(historical, "revenue_history"),            "revenue")

    years = sorted(ta_s.keys())
    history = []
    for yr in years:
        entry = _calc_zscore_year(
            ta      = ta_s.get(yr, 0) or 0,
            re      = re_s.get(yr, 0) or 0,
            ca      = ca_s.get(yr, 0) or 0,
            cl      = cl_s.get(yr, 0) or 0,
            ebit    = eb_s.get(yr, 0) or 0,
            debt    = dt_s.get(yr, 0) or 0,
            rev     = rv_s.get(yr, 0) or 0,
            mktcap_usd = mktcap,
            fx      = fx,
            model   = model,
        )
        if entry:
            history.append({"year": yr, **entry})

    latest = history[-1] if history else None

    # Zona de umbrales (para la UI)
    thresholds = _zscore_zone(0, model)   # solo para leer los umbrales

    return {
        "model":      model,
        "sector":     sector,
        "industry":   industry,
        "latest":     latest,
        "history":    history,
        "thresholds": {
            "safe":     thresholds["threshold_safe"],
            "distress": thresholds["threshold_distress"],
        },
        "x4_cap":     _X4_CAP,
        "notes":      (
            "Modelo Z'' de Altman (1977) — para empresas financieras, "
            "utilities y real estate. X5 excluido."
            if model == "prime" else
            "Modelo Z original de Altman (1968). X4 acotado a 10× "
            "para evitar distorsión en empresas con deuda mínima."
        ),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Agregador principal
# ──────────────────────────────────────────────────────────────────────────────

def calculate_all_metrics(data: dict) -> dict:
    """
    Recibe el dict completo del collector y devuelve todas las métricas.

    Parámetros:
        data : dict — output de collect_financial_data()

    Retorna:
        dict con secciones: basic, profitability, liquidity, growth, meta
    """
    current    = data.get("current_data",    {})
    historical = data.get("historical_data", {})
    company    = data.get("company_info",    {})

    print(f"\n  📐 Calculando métricas para {data.get('ticker', '?')}...")

    fx_info = data.get("fx_info", {})
    fx_rate = fx_info.get("fx_to_usd") or 1.0

    metrics = {
        "ticker":       data.get("ticker"),
        "company_name": company.get("name"),
        "sector":       company.get("sector"),
        "industry":     company.get("industry"),
        "calculated_at": __import__("datetime").datetime.now().isoformat(),
        "source_collected_at": data.get("collected_at"),

        "basic":          calc_basic(current, historical),
        "profitability":  calc_profitability(current, historical),
        "liquidity":      calc_liquidity(current, historical),
        "growth":         calc_growth(historical),
        "roic":           calc_roic(current, historical, company_info=company),
        "zscore":         calc_zscore(current, historical, company, fx=fx_rate),
    }

    # Resumen ejecutivo de métricas clave
    metrics["summary"] = _build_summary(metrics)

    _print_summary(metrics)
    return metrics


def _build_summary(m: dict) -> dict:
    """Extrae los KPIs más importantes en un dict plano para acceso rápido."""
    b  = m.get("basic",         {})
    pr = m.get("profitability", {})
    li = m.get("liquidity",     {})
    gr = m.get("growth",        {})

    return {
        "eps_ttm":                  b.get("eps_ttm"),
        "pe_trailing":              b.get("pe_ratio_trailing"),
        "pe_forward":               b.get("pe_ratio_forward"),
        "price_to_book":            b.get("price_to_book"),
        "roe_pct":                  pr.get("roe_ttm_pct"),
        "roa_pct":                  pr.get("roa_ttm_pct"),
        "net_profit_margin_pct":    pr.get("net_profit_margin_ttm_pct"),
        "gross_margin_pct":         pr.get("gross_margin_ttm_pct"),
        "operating_margin_pct":     pr.get("operating_margin_ttm_pct"),
        "current_ratio":            li.get("current_ratio_current"),
        "working_capital":          li.get("working_capital_current"),
        "eps_cagr_pct":             gr.get("eps_cagr_pct"),
        "revenue_cagr_pct":         gr.get("revenue_cagr_pct"),
        "net_income_cagr_pct":      gr.get("net_income_cagr_pct"),
        "fcf_cagr_pct":             gr.get("fcf_cagr_pct"),
        "roic_pct":                 m.get("roic", {}).get("roic_pct"),
    }


def _print_summary(m: dict):
    """Imprime el resumen de una sola acción (llamado internamente por calculate_all_metrics)."""
    s      = m.get("summary", {})
    ticker = m.get("ticker", "?")
    print(f"\n  ┌─ RESUMEN: {ticker} {'─' * max(0, 45 - len(ticker))}")
    _fmt = lambda v: f"{v:>10.2f}" if isinstance(v, (int, float)) else f"{'N/A':>10}"
    rows = [
        ("EPS TTM",          s.get("eps_ttm")),
        ("P/E trailing",     s.get("pe_trailing")),
        ("P/E forward",      s.get("pe_forward")),
        ("P/B",              s.get("price_to_book")),
        ("ROE (%)",          s.get("roe_pct")),
        ("ROA (%)",          s.get("roa_pct")),
        ("Net Margin (%)",   s.get("net_profit_margin_pct")),
        ("Gross Margin (%)", s.get("gross_margin_pct")),
        ("Op. Margin (%)",   s.get("operating_margin_pct")),
        ("Current Ratio",    s.get("current_ratio")),
        ("Working Capital",  s.get("working_capital")),
        ("Rev. CAGR (%)",    s.get("revenue_cagr_pct")),
        ("NI CAGR (%)",      s.get("net_income_cagr_pct")),
        ("EPS CAGR (%)",     s.get("eps_cagr_pct")),
        ("FCF CAGR (%)",     s.get("fcf_cagr_pct")),
    ]
    for label, val in rows:
        print(f"  │  {label:<20} {_fmt(val)}")
    print(f"  └{'─' * 55}")


def print_comparison_table(metrics_list: list):
    """
    Imprime una tabla comparativa lado a lado para varias acciones.

    Parámetros:
        metrics_list : lista de dicts devueltos por calculate_all_metrics()
    """
    if not metrics_list:
        return

    tickers = [m.get("ticker", "?") for m in metrics_list]
    col_w   = max(12, max(len(t) for t in tickers) + 2)  # ancho de cada columna de datos

    # Filas de la tabla: (etiqueta, clave en summary)
    rows = [
        ("EPS TTM",          "eps_ttm"),
        ("P/E trailing",     "pe_trailing"),
        ("P/E forward",      "pe_forward"),
        ("P/B",              "price_to_book"),
        ("ROE (%)",          "roe_pct"),
        ("ROA (%)",          "roa_pct"),
        ("Net Margin (%)",   "net_profit_margin_pct"),
        ("Gross Margin (%)", "gross_margin_pct"),
        ("Op. Margin (%)",   "operating_margin_pct"),
        ("Current Ratio",    "current_ratio"),
        ("Working Capital",  "working_capital"),
        ("Rev. CAGR (%)",    "revenue_cagr_pct"),
        ("NI CAGR (%)",      "net_income_cagr_pct"),
        ("EPS CAGR (%)",     "eps_cagr_pct"),
        ("FCF CAGR (%)",     "fcf_cagr_pct"),
    ]

    label_w  = 22
    sep_col  = "─" * col_w
    sep_line = f"  ├{'─' * label_w}┼" + "┼".join(sep_col for _ in tickers) + "┤"
    top_line = f"  ┌{'─' * label_w}┬" + "┬".join("─" * col_w for _ in tickers) + "┐"
    bot_line = f"  └{'─' * label_w}┴" + "┴".join("─" * col_w for _ in tickers) + "┘"

    def _cell(val) -> str:
        if isinstance(val, (int, float)):
            return f"{val:>{col_w}.2f}"
        return f"{'N/A':>{col_w}}"

    # Cabecera
    print(f"\n{'='*60}")
    print("  TABLA COMPARATIVA DE MÉTRICAS")
    print(f"{'='*60}")
    print(top_line)
    header_cells = "│".join(f"{t:^{col_w}}" for t in tickers)
    print(f"  │{'MÉTRICA':<{label_w}}│{header_cells}│")
    print(sep_line)

    # Categorías con separador visual
    categories = {
        "── BÁSICOS ──────────":  ["eps_ttm", "pe_trailing", "pe_forward", "price_to_book"],
        "── RENTABILIDAD ─────":  ["roe_pct", "roa_pct", "net_profit_margin_pct",
                                    "gross_margin_pct", "operating_margin_pct"],
        "── LIQUIDEZ ─────────":  ["current_ratio", "working_capital"],
        "── CRECIMIENTO ──────":  ["revenue_cagr_pct", "net_income_cagr_pct",
                                    "eps_cagr_pct", "fcf_cagr_pct"],
    }

    label_map = {key: lbl for lbl, key in rows}
    summaries = [m.get("summary", {}) for m in metrics_list]

    first_cat = True
    for cat_title, keys in categories.items():
        if not first_cat:
            print(sep_line)
        first_cat = False
        # Título de categoría
        cat_cells = "│".join(" " * col_w for _ in tickers)
        print(f"  │{cat_title:<{label_w}}│{cat_cells}│")
        for key in keys:
            label = label_map.get(key, key)
            vals  = [s.get(key) for s in summaries]
            cells = "│".join(_cell(v) for v in vals)
            print(f"  │  {label:<{label_w - 2}}│{cells}│")

    print(bot_line)
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Exportación
# ──────────────────────────────────────────────────────────────────────────────

def _get_stock_data_dir() -> Path:
    """
    Data/Stock_data/ relativo a este script.
    El script vive en <proyecto>/Data/ → Stock_data/ queda en la misma carpeta.
    """
    return Path(__file__).resolve().parent / "Stock_data"


def save_metrics(metrics: dict, output_path: Optional[str] = None) -> str:
    """
    Guarda las métricas en:
        Data/Stock_data/{TICKER}/{TICKER}_metrics_{YYYYMMDD}.json
    O en output_path si se especifica.
    """
    import datetime

    ticker   = metrics.get("ticker", "UNKNOWN")
    date_str = datetime.datetime.now().strftime("%Y%m%d")

    if output_path is None:
        out_dir = _get_stock_data_dir() / ticker
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / f"{ticker}_metrics_{date_str}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n  💾 Métricas → {output_path}")
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# Entry point (uso standalone)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Modos de uso:
      1) Un JSON explícito:
            python Data/financial_metrics.py Data/Stock_data/AAPL/AAPL_financial_data_20260305.json

      2) Varios JSONs (tabla comparativa automática):
            python Data/financial_metrics.py Data/Stock_data/AAPL/AAPL_financial_data_20260305.json \\
                                             Data/Stock_data/MSFT/MSFT_financial_data_20260305.json

      3) Tickers directamente (busca el JSON más reciente en Stock_data/):
            python Data/financial_metrics.py AAPL
            python Data/financial_metrics.py AAPL MSFT GOOGL
    """

    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    args       = sys.argv[1:]
    stock_dir  = _get_stock_data_dir()
    json_paths = []

    for arg in args:
        p = Path(arg)

        # Caso 1/2: se pasó una ruta a un JSON directamente
        if p.suffix == ".json":
            if not p.exists():
                print(f"  ✗ Archivo no encontrado: {p}")
                sys.exit(1)
            json_paths.append(p)

        # Caso 3: se pasó un ticker → buscar el JSON más reciente
        else:
            ticker    = arg.upper()
            ticker_dir = stock_dir / ticker
            if not ticker_dir.exists():
                print(f"  ✗ No existe carpeta para {ticker} en {stock_dir}")
                print(f"     Ejecuta primero: python Data/financial_data_collector.py {ticker}")
                sys.exit(1)

            candidates = sorted(ticker_dir.glob(f"{ticker}_financial_data_*.json"), reverse=True)
            if not candidates:
                print(f"  ✗ No se encontró ningún JSON para {ticker} en {ticker_dir}")
                sys.exit(1)

            json_paths.append(candidates[0])
            print(f"  ✓ Usando: {candidates[0].name}")

    # Calcular métricas para cada ticker
    all_metrics = []
    for jp in json_paths:
        with open(jp, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        m = calculate_all_metrics(raw_data)
        save_metrics(m)
        all_metrics.append(m)

    # Tabla comparativa (siempre, incluso con 1 ticker)
    print_comparison_table(all_metrics)
    print("✅ Métricas calculadas.\n")