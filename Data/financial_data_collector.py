"""
Financial Data Collector - Yahoo Finance API
============================================
Recolecta datos financieros históricos (hasta 5 años) para cualquier ticker.
Maneja datos faltantes, balances incompletos y periodos menores a 5 años.

Estructura de salida:
    Data/
    └── Stock_data/
        └── {TICKER}/
            ├── {TICKER}_financial_data_{YYYYMMDD}.json
            └── csv/
                └── {TICKER}_*.csv   (opcional, via export_to_csv)

Dependencias:
    pip install yfinance pandas numpy

Uso:
    python financial_data_collector.py               # Ticker por defecto (AAPL)
    python financial_data_collector.py MSFT          # Un ticker
    python financial_data_collector.py MSFT GOOGL    # Múltiples tickers
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta
try:
    from symbols import yf_symbol
except ImportError:  # importado como paquete (Data.xxx)
    from Data.symbols import yf_symbol

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Configuración de rutas
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_stock_data_dir() -> Path:
    """
    Determina la carpeta Data/Stock_data/ de forma robusta.

    Regla: el script vive en <proyecto>/Data/financial_data_collector.py
    → su carpeta padre ES Data/, y Stock_data/ queda dentro de ella.

    Se usa .resolve() para convertir cualquier ruta relativa a absoluta,
    independientemente del directorio de trabajo desde el que se llame.
    """
    script_dir     = Path(__file__).resolve().parent   # → .../proyecto/Data/
    stock_data_dir = script_dir / "Stock_data"         # → .../proyecto/Data/Stock_data/
    stock_data_dir.mkdir(parents=True, exist_ok=True)
    return stock_data_dir

STOCK_DATA_DIR = _resolve_stock_data_dir()


def get_ticker_dir(ticker: str) -> Path:
    """Devuelve (y crea si no existe) Data/Stock_data/{TICKER}/"""
    path = STOCK_DATA_DIR / ticker.upper()
    path.mkdir(parents=True, exist_ok=True)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Helpers genéricos
# ──────────────────────────────────────────────────────────────────────────────

def to_python(val):
    """Convierte tipos NumPy/Pandas a tipos nativos Python para JSON."""
    if val is None:
        return None
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return None if np.isnan(val) else float(val)
    if isinstance(val, float) and np.isnan(val):
        return None
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    return val


def series_to_dict(series, label="value"):
    """
    pd.Series indexada por fecha → [{year, label: value}, ...]
    Ordenada ascendente. Filtra nulos.
    """
    if series is None or (isinstance(series, pd.Series) and series.empty):
        return []
    result = []
    for idx, val in series.items():
        year = idx.year if isinstance(idx, pd.Timestamp) else str(idx)
        v    = to_python(val)
        if v is not None:
            result.append({"year": year, label: v})
    return sorted(result, key=lambda x: x["year"])


def extract_row(df: pd.DataFrame, *possible_names):
    """
    Busca la primera fila cuyo nombre coincida (insensible a mayúsculas/espacios)
    con alguno de los nombres dados y devuelve esa pd.Series.
    """
    if df is None or df.empty:
        return None
    normalized = {str(k).strip().lower(): k for k in df.index}
    for name in possible_names:
        key = str(name).strip().lower()
        if key in normalized:
            return df.loc[normalized[key]]
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Información de empresa y sector
# ──────────────────────────────────────────────────────────────────────────────

def collect_company_info(info: dict) -> dict:
    """
    Extrae metadata descriptiva de la empresa desde yf.Ticker.info.
    Todos los campos pueden ser None si Yahoo Finance no los reporta.
    """
    return {
        # ── Identificación ──────────────────────────────────────────────────
        "name":               info.get("longName") or info.get("shortName"),
        "ticker":             info.get("symbol"),
        "exchange":           info.get("exchange"),
        "currency":           info.get("currency"),
        "country":            info.get("country"),
        "website":            info.get("website"),
        "ir_website":         info.get("irWebsite"),

        # ── Clasificación sectorial ─────────────────────────────────────────
        "sector":             info.get("sector"),           # e.g. "Technology"
        "industry":           info.get("industry"),         # e.g. "Consumer Electronics"
        "sector_key":         info.get("sectorKey"),        # slug GICS
        "industry_key":       info.get("industryKey"),      # slug GICS
        "sector_display":     info.get("sectorDisp"),       # nombre display GICS
        "industry_display":   info.get("industryDisp"),     # nombre display GICS

        # ── Descripción ─────────────────────────────────────────────────────
        "description":         info.get("longBusinessSummary"),
        "full_time_employees": info.get("fullTimeEmployees"),

        # ── Clasificaciones adicionales (ETFs / Fondos) ─────────────────────
        "quote_type":          info.get("quoteType"),       # EQUITY / ETF / MUTUALFUND
        "category":            info.get("category"),
        "fund_family":         info.get("fundFamily"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# WACC
# ──────────────────────────────────────────────────────────────────────────────

def calc_wacc(info: dict, ticker_obj) -> dict:
    """
    WACC = (E/V)*Re + (D/V)*Rd*(1-T)
      Re  = Rf + β * ERP   (CAPM)
      Rd  = Interest Expense / Total Debt  (o 5% si no disponible)
      T   = 21%  (tasa federal EE.UU. por defecto)
      ERP = 5.5%
      Rf  = 4.5%  (10-year UST aproximado)
    """
    result = {"wacc": None, "components": {}, "notes": []}

    try:
        beta       = info.get("beta") or info.get("beta3Year")
        market_cap = info.get("marketCap")
        total_debt = info.get("totalDebt")
        rf, erp, tax_rate = 0.045, 0.055, 0.21

        if beta is None:
            result["notes"].append("Beta no disponible; se usará 1.0 como estimación.")
            beta = 1.0

        re = rf + beta * erp

        # Costo de deuda desde Interest Expense
        rd = None
        try:
            fin = ticker_obj.financials
            ie  = extract_row(fin, "Interest Expense", "interestExpense",
                              "Interest Expense Non Operating")
            if ie is not None:
                interest = abs(ie.dropna().iloc[0]) if not ie.dropna().empty else None
                if interest and total_debt and total_debt > 0:
                    rd = interest / total_debt
        except Exception:
            pass

        if rd is None:
            rd = 0.05
            result["notes"].append("Rd no calculable; se usará 5% estimado.")

        e = market_cap or 0
        d = total_debt  or 0
        v = e + d

        if v == 0:
            result["notes"].append("WACC incalculable: capitalización + deuda = 0.")
            return result

        wacc = (e / v) * re + (d / v) * rd * (1 - tax_rate)
        result["wacc"]       = round(wacc * 100, 4)
        result["components"] = {
            "beta":                    round(beta, 4),
            "risk_free_rate_pct":      round(rf  * 100, 2),
            "equity_risk_premium_pct": round(erp * 100, 2),
            "cost_of_equity_pct":      round(re  * 100, 4),
            "cost_of_debt_pct":        round(rd  * 100, 4),
            "tax_rate_pct":            round(tax_rate * 100, 2),
            "market_cap":              to_python(market_cap),
            "total_debt":              to_python(total_debt),
            "weight_equity_pct":       round((e / v) * 100, 2),
            "weight_debt_pct":         round((d / v) * 100, 2),
        }

    except Exception as ex:
        result["notes"].append(f"Error calculando WACC: {ex}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Recolector principal
# ──────────────────────────────────────────────────────────────────────────────

def collect_financial_data(ticker_symbol: str) -> dict:
    """
    Recolecta todos los datos financieros requeridos para un ticker.
    Devuelve un dict estructurado listo para JSON.
    """
    print(f"\n{'='*60}")
    print(f"  Recolectando datos para: {ticker_symbol.upper()}")
    print(f"{'='*60}")

    output = {
        "ticker":          ticker_symbol.upper(),
        "collected_at":    datetime.now().isoformat(),
        "company_info":    {},
        "data_quality":    {},
        "current_data":    {},
        "historical_data": {},
        "wacc":            {},
        "errors":          [],
        "warnings":        [],
    }

    # ── Objeto Ticker ─────────────────────────────────────────────────────────
    try:
        tk   = yf.Ticker(yf_symbol(ticker_symbol))
        info = tk.info or {}
    except Exception as e:
        output["errors"].append(f"No se pudo obtener el ticker: {e}")
        return output

    if not info or (info.get("regularMarketPrice") is None
                    and info.get("currentPrice") is None):
        output["warnings"].append("Ticker inválido o sin datos de mercado.")

    # ── Empresa / Sector ──────────────────────────────────────────────────────
    print("  ⟳ Información de empresa y sector...")
    output["company_info"] = collect_company_info(info)
    print(f"     Nombre:   {output['company_info'].get('name', 'N/A')}")
    print(f"     Sector:   {output['company_info'].get('sector', 'N/A')}")
    print(f"     Industry: {output['company_info'].get('industry', 'N/A')}")
    print(f"     País:     {output['company_info'].get('country', 'N/A')}")

    # ── Estados financieros ───────────────────────────────────────────────────
    def safe_stmt(attr, label):
        try:
            df = getattr(tk, attr)
            if df is not None and not df.empty:
                print(f"  ✓ {label} ({len(df.columns)} periodos)")
                return df
            output["warnings"].append(f"{label}: sin datos.")
        except Exception as e:
            output["errors"].append(f"{label}: {e}")
        return None

    income_stmt   = safe_stmt("financials",    "Income Statement (anual)")
    balance_sheet = safe_stmt("balance_sheet", "Balance Sheet (anual)")
    cash_flow     = safe_stmt("cashflow",      "Cash Flow (anual)")

    # ── Precio histórico 5 años ───────────────────────────────────────────────
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=5 * 365)
    try:
        price_hist = tk.history(
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            interval="1mo"
        )
        print(f"  ✓ Precio histórico: {len(price_hist)} meses")
    except Exception as e:
        price_hist = pd.DataFrame()
        output["errors"].append(f"Precio histórico: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # DATOS ACTUALES
    # ──────────────────────────────────────────────────────────────────────────
    cur = {}

    cur["share_price"]        = to_python(
        info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    )
    _shares_raw = to_python(
        info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
    )
    cur["market_cap"] = to_python(info.get("marketCap"))

    # Fix: para acciones de clase preferente o bolsas europeas, yfinance a veces
    # reporta solo el float de esa clase (ej. VOW3.DE = 206M preferentes).
    # Si price × shares difiere del market_cap en más de 2×, inferimos las
    # shares totales desde market_cap / price, que siempre está en la misma moneda.
    _price = cur["share_price"]
    _mktcap = cur["market_cap"]
    if _shares_raw and _price and _mktcap and _price > 0:
        _implied = _mktcap / _price
        _ratio   = _implied / _shares_raw
        if _ratio > 2.0 or _ratio < 0.5:
            # Discrepancia significativa → usar shares implícitas desde market_cap
            cur["shares_outstanding"] = to_python(_implied)
            cur["shares_source"]      = "market_cap / price (inferido)"
        else:
            cur["shares_outstanding"] = _shares_raw
            cur["shares_source"]      = "sharesOutstanding (yfinance)"
    else:
        cur["shares_outstanding"] = _shares_raw
        cur["shares_source"]      = "sharesOutstanding (yfinance)"

    cur["total_debt"] = to_python(info.get("totalDebt"))

    # EPS
    cur["eps_ttm"]            = to_python(info.get("trailingEps"))
    cur["eps_forward"]        = to_python(info.get("forwardEps"))

    # Ratios rápidos (detalle en metrics.py)
    cur["pe_ratio_trailing"]  = to_python(info.get("trailingPE"))
    cur["pe_ratio_forward"]   = to_python(info.get("forwardPE"))
    cur["price_to_book"]      = to_python(info.get("priceToBook"))
    cur["price_to_sales_ttm"] = to_python(info.get("priceToSalesTrailing12Months"))

    # Dividendos
    cur["dividend_per_share"]     = to_python(info.get("dividendRate"))
    # Yield = dividendo anual / precio. No usar info["dividendYield"]: yfinance
    # cambió su formato (antes fracción 0.003, ahora porcentaje 0.3) y multiplicarlo
    # por 100 daba yields de 30%+ (AAPL) o 599% (VZ).
    if cur["dividend_per_share"] and _price:
        cur["dividend_yield_pct"] = to_python(round(cur["dividend_per_share"] / _price * 100, 4))
    elif info.get("trailingAnnualDividendYield"):   # este sí sigue en fracción
        cur["dividend_yield_pct"] = to_python(round(info["trailingAnnualDividendYield"] * 100, 4))
    else:
        cur["dividend_yield_pct"] = None
    cur["annual_dividends_total"] = (
        round(cur["dividend_per_share"] * cur["shares_outstanding"], 2)
        if cur["dividend_per_share"] and cur["shares_outstanding"] else None
    )

    # Márgenes
    cur["gross_margin_pct"]     = to_python(
        round(info["grossMargins"]    * 100, 4) if info.get("grossMargins")    else None
    )
    cur["operating_margin_pct"] = to_python(
        round(info["operatingMargins"] * 100, 4) if info.get("operatingMargins") else None
    )
    cur["profit_margin_pct"]    = to_python(
        round(info["profitMargins"]   * 100, 4) if info.get("profitMargins")   else None
    )

    # Rentabilidad
    cur["return_on_equity"]  = to_python(info.get("returnOnEquity"))
    cur["return_on_assets"]  = to_python(info.get("returnOnAssets"))

    # P&L / Balance resumen
    cur["ebitda"]              = to_python(info.get("ebitda"))
    cur["revenue_ttm"]         = to_python(info.get("totalRevenue"))
    cur["net_income_ttm"]      = to_python(info.get("netIncomeToCommon"))
    cur["current_assets"]      = to_python(info.get("totalCurrentAssets"))
    cur["current_liabilities"] = to_python(info.get("totalCurrentLiabilities"))
    cur["current_ratio"]       = (
        round(cur["current_assets"] / cur["current_liabilities"], 4)
        if cur["current_assets"] and cur["current_liabilities"] else None
    )
    cur["book_value_per_share"] = to_python(info.get("bookValue"))
    cur["equity_total"]         = (
        round(cur["book_value_per_share"] * cur["shares_outstanding"], 2)
        if cur["book_value_per_share"] and cur["shares_outstanding"] else None
    )
    cur["free_cash_flow_ttm"]   = to_python(info.get("freeCashflow"))
    # ROIC inputs — EBIT TTM calculado como Revenue × Operating Margin
    # (yfinance no expone "ebit" directamente en info)
    _rev  = info.get("totalRevenue")
    _opm  = info.get("operatingMargins")
    cur["ebit_ttm"] = to_python(
        round(_rev * _opm, 2) if (_rev and _opm) else None
    )
    cur["cash_and_equivalents"] = to_python(
        info.get("totalCash") or info.get("cashAndCashEquivalents")
    )
    # Z-score inputs
    cur["total_assets"]      = to_python(info.get("totalAssets"))
    cur["retained_earnings"] = to_python(info.get("retainedEarnings"))

    output["current_data"] = cur

    # ──────────────────────────────────────────────────────────────────────────
    # DATOS HISTÓRICOS
    # ──────────────────────────────────────────────────────────────────────────
    hist = {}

    # Revenue
    rev_row = extract_row(income_stmt, "Total Revenue", "Revenue", "Revenues",
                          "Net Revenue", "Sales")
    hist["revenue_history"] = series_to_dict(rev_row, "revenue")

    # Net Income
    ni_row = extract_row(income_stmt, "Net Income", "Net Income Common Stockholders",
                         "Net Income From Continuing Operations",
                         "Net Income Applicable To Common Shares")
    hist["net_income_history"] = series_to_dict(ni_row, "net_income")

    # EPS
    eps_row = extract_row(income_stmt, "Basic EPS", "Diluted EPS",
                          "Earnings Per Share", "EPS")
    if eps_row is not None:
        hist["eps_history"] = series_to_dict(eps_row, "eps")
    else:
        try:
            so = info.get("sharesOutstanding")
            if ni_row is not None and so:
                hist["eps_history"] = series_to_dict(ni_row / so, "eps")
                output["warnings"].append("EPS calculado como Net Income / Shares Outstanding.")
            else:
                hist["eps_history"] = []
                output["warnings"].append("EPS histórico no disponible.")
        except Exception:
            hist["eps_history"] = []

    # Equity
    eq_row = extract_row(balance_sheet,
                         "Stockholders Equity", "Total Stockholders Equity",
                         "Common Stock Equity", "Total Equity Gross Minority Interest")
    hist["equity_history"] = series_to_dict(eq_row, "equity")

    # Total Assets
    ta_row = extract_row(balance_sheet,
                         "Total Assets", "TotalAssets")
    hist["total_assets_history"] = series_to_dict(ta_row, "total_assets")

    # Retained Earnings
    re_row = extract_row(balance_sheet,
                         "Retained Earnings", "RetainedEarnings",
                         "Retained Earnings (Accumulated Deficit)")
    hist["retained_earnings_history"] = series_to_dict(re_row, "retained_earnings")

    # Goodwill + Intangibles (para Altman Z' de empresas con activos intangibles)
    gw_row  = extract_row(balance_sheet, "Goodwill", "GoodWill")
    int_row = extract_row(balance_sheet,
                          "Other Intangible Assets", "Intangible Assets",
                          "Goodwill And Other Intangible Assets",
                          "Net Intangible Assets Including Goodwill")
    # Preferir la fila combinada; si no, sumar las individuales
    if int_row is not None and "goodwill" in str(int_row.name).lower():
        hist["intangibles_history"] = series_to_dict(int_row, "intangibles")
    elif gw_row is not None and int_row is not None:
        try:
            idx = gw_row.index.intersection(int_row.index)
            combined = gw_row[idx] + int_row[idx]
            hist["intangibles_history"] = series_to_dict(combined, "intangibles")
        except Exception:
            hist["intangibles_history"] = series_to_dict(gw_row, "intangibles")
    elif gw_row is not None:
        hist["intangibles_history"] = series_to_dict(gw_row, "intangibles")
    else:
        hist["intangibles_history"] = []

    # Current Assets / Liabilities
    ca_row = extract_row(balance_sheet, "Current Assets", "Total Current Assets")
    hist["current_assets_history"] = series_to_dict(ca_row, "current_assets")

    cl_row = extract_row(balance_sheet, "Current Liabilities", "Total Current Liabilities")
    hist["current_liabilities_history"] = series_to_dict(cl_row, "current_liabilities")

    # Deuda
    dt_row = extract_row(balance_sheet,
                         "Total Debt", "Long Term Debt",
                         "Long Term Debt And Capital Lease Obligation",
                         "Total Long Term Debt")
    hist["debt_history"] = series_to_dict(dt_row, "total_debt")

    # New Debt
    nd_row = extract_row(cash_flow,
                         "Issuance Of Debt", "Proceeds From Issuance Of Debt",
                         "Long Term Debt Issuance", "Net Issuance Payments Of Debt",
                         "Repayment Of Debt")
    hist["new_debt_history"] = series_to_dict(nd_row, "new_debt")

    # Free Cash Flow
    fcf_row = extract_row(cash_flow, "Free Cash Flow", "FreeCashFlow")
    if fcf_row is None:
        try:
            ocf = extract_row(cash_flow, "Operating Cash Flow",
                              "Cash From Operations",
                              "Net Cash Provided By Operating Activities")
            cap = extract_row(cash_flow, "Capital Expenditure", "Capital Expenditures",
                              "Purchase Of PPE",
                              "Purchases Of Property Plant And Equipment")
            if ocf is not None and cap is not None:
                idx     = ocf.index.intersection(cap.index)
                fcf_row = ocf[idx] - abs(cap[idx])
                output["warnings"].append("FCF calculado como OCF - CAPEX.")
        except Exception:
            pass
    hist["free_cash_flow_history"] = series_to_dict(fcf_row, "free_cash_flow")

    # CAPEX
    capex_row = extract_row(cash_flow,
                            "Capital Expenditure", "Capital Expenditures",
                            "Purchase Of PPE",
                            "Purchases Of Property Plant And Equipment",
                            "Capital Expenditure Reported")
    if capex_row is not None:
        capex_s = capex_row.apply(
            lambda x: abs(to_python(x)) if to_python(x) is not None else None
        )
        hist["capex_history"] = series_to_dict(capex_s, "capex")
    else:
        hist["capex_history"] = []

    # I+D
    rd_row = extract_row(income_stmt,
                         "Research And Development", "Research Development",
                         "Research And Development Expense", "R&D Expense")
    hist["rd_history"] = series_to_dict(rd_row, "rd_expense")

    # Gross Margin
    gp_row = extract_row(income_stmt, "Gross Profit", "Gross Income")
    if gp_row is not None and rev_row is not None:
        try:
            idx  = gp_row.index.intersection(rev_row.index)
            gm_s = (gp_row[idx] / rev_row[idx] * 100).round(4)
            hist["gross_margin_history"] = series_to_dict(gm_s, "gross_margin_pct")
        except Exception:
            hist["gross_margin_history"] = []
    else:
        hist["gross_margin_history"] = []

    # Operating Margin
    oi_row = extract_row(income_stmt,
                         "Operating Income", "Total Operating Income As Reported",
                         "Operating Revenue", "Ebit")
    if oi_row is not None and rev_row is not None:
        try:
            idx  = oi_row.index.intersection(rev_row.index)
            om_s = (oi_row[idx] / rev_row[idx] * 100).round(4)
            hist["operating_margin_history"] = series_to_dict(om_s, "operating_margin_pct")
        except Exception:
            hist["operating_margin_history"] = []
    else:
        hist["operating_margin_history"] = []

    # EBITDA
    ebitda_row = extract_row(income_stmt, "EBITDA", "Normalized EBITDA")
    if ebitda_row is None:
        try:
            dep_row = extract_row(cash_flow,
                                  "Depreciation And Amortization",
                                  "Depreciation Amortization Depletion",
                                  "Depreciation")
            if oi_row is not None and dep_row is not None:
                idx        = oi_row.index.intersection(dep_row.index)
                ebitda_row = oi_row[idx] + dep_row[idx].abs()
                output["warnings"].append("EBITDA calculado como EBIT + D&A.")
        except Exception:
            pass
    hist["ebitda_history"] = series_to_dict(ebitda_row, "ebitda")

    # EBIT histórico — reusar oi_row; si es None intentar desde EBITDA - D&A
    if oi_row is not None:
        hist["ebit_history"] = series_to_dict(oi_row, "ebit")
    else:
        # Fallback: EBITDA − Depreciación
        try:
            dep_row2 = extract_row(cash_flow,
                                   "Depreciation And Amortization",
                                   "Depreciation Amortization Depletion",
                                   "Depreciation")
            if ebitda_row is not None and dep_row2 is not None:
                idx2     = ebitda_row.index.intersection(dep_row2.index)
                ebit_fb  = ebitda_row[idx2] - dep_row2[idx2].abs()
                hist["ebit_history"] = series_to_dict(ebit_fb, "ebit")
                output["warnings"].append("EBIT histórico calculado como EBITDA − D&A.")
            else:
                hist["ebit_history"] = []
        except Exception:
            hist["ebit_history"] = []

    # Cash & Equivalents histórico
    cash_row = extract_row(balance_sheet,
                           "Cash And Cash Equivalents",
                           "Cash Cash Equivalents And Short Term Investments",
                           "Cash And Short Term Investments",
                           "Cash")
    hist["cash_history"] = series_to_dict(cash_row, "cash")

    # Dividendos históricos
    try:
        divs = tk.dividends
        if divs is not None and not divs.empty:
            divs.index = pd.to_datetime(divs.index).tz_localize(None)
            annual_div = divs.resample("YE").sum()
            annual_div = annual_div[annual_div.index >= pd.Timestamp(start_date)]
            hist["dividends_per_share_history"] = series_to_dict(annual_div, "dividends_per_share")
            so = cur.get("shares_outstanding")
            hist["annual_dividends_total_history"] = (
                series_to_dict(annual_div * so, "annual_dividends_total") if so else []
            )
        else:
            hist["dividends_per_share_history"]    = []
            hist["annual_dividends_total_history"] = []
            output["warnings"].append("Sin historial de dividendos.")
    except Exception as e:
        hist["dividends_per_share_history"]    = []
        hist["annual_dividends_total_history"] = []
        output["errors"].append(f"Dividendos históricos: {e}")

    # Precio acción (mensual + cierre anual)
    if not price_hist.empty:
        try:
            price_annual = price_hist["Close"].resample("YE").last()
            hist["share_price_history"] = series_to_dict(price_annual, "share_price")
            hist["share_price_monthly"] = [
                {"date": idx.strftime("%Y-%m"), "close": to_python(v)}
                for idx, v in price_hist["Close"].items()
                if to_python(v) is not None
            ]
        except Exception as e:
            hist["share_price_history"] = []
            hist["share_price_monthly"] = []
            output["errors"].append(f"Precio histórico: {e}")
    else:
        hist["share_price_history"] = []
        hist["share_price_monthly"] = []

    output["historical_data"] = hist

    # ── WACC ──────────────────────────────────────────────────────────────────
    print("  ⟳ Calculando WACC...")
    output["wacc"] = calc_wacc(info, tk)

    # ── Tipo de cambio a USD (para ADRs de empresas no-USD) ───────────────────
    # Divisas soportadas: pares con liquidez suficiente en yfinance.
    # Si la moneda es USD o no está en la lista, fx_to_usd = 1.0 y no se convierte.
    SUPPORTED_FX = {
        "CNY": "CNYUSD=X", "CNH": "CNHUSD=X",
        "HKD": "HKDUSD=X",
        "EUR": "EURUSD=X",
        "GBP": "GBPUSD=X",
        "JPY": "JPYUSD=X",
        "KRW": "KRWUSD=X",
        "INR": "INRUSD=X",
        "BRL": "BRLUSD=X",
        "CAD": "CADUSD=X",
        "CHF": "CHFUSD=X",
        "AUD": "AUDUSD=X",
        "SEK": "SEKUSD=X",
        "NOK": "NOKIUSD=X",
        "DKK": "DKKUSD=X",
        "SGD": "SGDUSD=X",
        "TWD": "TWDUSD=X",
        "MXN": "MXNUSD=X",
        "ZAR": "ZARUSD=X",
    }

    currency = info.get("currency", "USD") or "USD"
    fx_info  = {"currency": currency, "fx_to_usd": None, "fx_supported": None}

    if currency == "USD":
        fx_info["fx_to_usd"]    = 1.0
        fx_info["fx_supported"] = True
        fx_info["fx_note"]      = "Moneda base USD — sin conversión necesaria."
    elif currency in SUPPORTED_FX:
        try:
            fx_ticker = yf.Ticker(SUPPORTED_FX[currency])
            rate      = fx_ticker.fast_info.get("lastPrice") or fx_ticker.fast_info.get("last_price")
            if rate and rate > 0:
                fx_info["fx_to_usd"]    = round(float(rate), 6)
                fx_info["fx_supported"] = True
                fx_info["fx_note"]      = (
                    f"1 {currency} = {rate:.6f} USD  "
                    f"(fuente: {SUPPORTED_FX[currency]})"
                )
                print(f"  ✓ FX {currency}/USD: {rate:.6f}")
            else:
                raise ValueError("rate inválido")
        except Exception as e:
            fx_info["fx_to_usd"]    = None
            fx_info["fx_supported"] = False
            fx_info["fx_note"]      = f"No se pudo obtener el tipo de cambio {currency}/USD: {e}"
            output["warnings"].append(fx_info["fx_note"])
            print(f"  ⚠  FX {currency}/USD no disponible: {e}")
    else:
        fx_info["fx_to_usd"]    = None
        fx_info["fx_supported"] = False
        fx_info["fx_note"]      = (
            f"Divisa '{currency}' no soportada para conversión automática. "
            f"El DCF no estará disponible para este ticker."
        )
        output["warnings"].append(fx_info["fx_note"])
        print(f"  ⚠  Divisa no soportada: {currency}")

    # ── Detección de moneda mal reportada (ADRs OTC chinos y similares) ───────
    # yfinance a veces reporta currency="USD" para ADRs cuyo revenue real
    # está en CNY/HKD. Criterios de detección (cualquiera activa la alerta):
    #   1. P/S < 0.10  (revenue tan grande vs market_cap que solo tiene sentido en moneda local)
    #   2. revenue/share > precio × 10  (revenue por acción >> precio del ADR)
    # Si se detecta, intentamos CNY como divisa más probable y avisamos al usuario.
    _price_chk   = cur.get("share_price")
    _shares_chk  = cur.get("shares_outstanding")
    _rev_chk     = cur.get("revenue_ttm")
    _mktcap_chk  = cur.get("market_cap")

    if currency == "USD" and _price_chk and _shares_chk and _rev_chk and _mktcap_chk:
        _ps_ratio      = _mktcap_chk / _rev_chk if _rev_chk > 0 else None
        _rev_per_share = _rev_chk / _shares_chk if _shares_chk > 0 else None
        _mismatch      = (
            (_ps_ratio      is not None and _ps_ratio < 0.20) or
            (_rev_per_share is not None and _rev_per_share > _price_chk * 5)
        )
        if _mismatch:
            # Intentar CNY (moneda más común para este caso)
            _probable_currency = "CNY"
            print(f"  ⚠  Posible moneda incorrecta (P/S={_ps_ratio:.3f}, "
                  f"rev/share={_rev_per_share:.1f} vs price={_price_chk}). "
                  f"Intentando FX {_probable_currency}/USD...")
            try:
                fx_ticker2 = yf.Ticker(SUPPORTED_FX[_probable_currency])
                rate2 = (fx_ticker2.fast_info.get("lastPrice")
                         or fx_ticker2.fast_info.get("last_price"))
                if rate2 and rate2 > 0:
                    fx_info["currency"]         = _probable_currency
                    fx_info["currency_original"]= "USD"
                    fx_info["fx_to_usd"]        = round(float(rate2), 6)
                    fx_info["fx_supported"]     = True
                    fx_info["fx_note"]          = (
                        f"⚠ yfinance reportó currency=USD pero los datos parecen estar en "
                        f"{_probable_currency} (P/S={_ps_ratio:.3f}). "
                        f"Conversión aplicada: 1 {_probable_currency} = {rate2:.6f} USD."
                    )
                    output["warnings"].append(
                        f"Moneda inferida como {_probable_currency} (yfinance reportó USD). "
                        f"Verifica manualmente si los estados están en otra moneda."
                    )
                    print(f"  ✓ Moneda corregida a {_probable_currency}/USD: {rate2:.6f}")
                else:
                    raise ValueError("rate inválido")
            except Exception as e:
                fx_info["fx_note"] = (
                    f"⚠ Posible inconsistencia de moneda (P/S={_ps_ratio:.3f}) "
                    f"pero no se pudo obtener FX de corrección: {e}. "
                    f"El DCF puede ser incorrecto."
                )
                output["warnings"].append(fx_info["fx_note"])
                print(f"  ⚠  No se pudo corregir moneda: {e}")

    output["fx_info"] = fx_info

    # ── Calidad de datos ──────────────────────────────────────────────────────
    quality = {}
    for field, values in hist.items():
        if isinstance(values, list):
            quality[field] = {"periods_available": len(values), "has_data": len(values) > 0}
    filled = sum(1 for v in cur.values() if v is not None)
    quality["current_data_completeness_pct"] = round(filled / max(len(cur), 1) * 100, 1)
    output["data_quality"] = quality

    # ── Resumen consola ───────────────────────────────────────────────────────
    print(f"\n  📊 Completitud datos actuales: {quality['current_data_completeness_pct']}%")
    print("  📅 Periodos históricos:")
    for k, v in quality.items():
        if isinstance(v, dict):
            print(f"     {'✓' if v['has_data'] else '✗'} {k}: {v['periods_available']} periodos")
    for w in output["warnings"]:
        print(f"  ⚠  {w}")
    for e in output["errors"]:
        print(f"  ✗  {e}")

    return output


# ──────────────────────────────────────────────────────────────────────────────
# Exportación
# ──────────────────────────────────────────────────────────────────────────────

def export_to_json(data: dict) -> str:
    """Guarda en Data/Stock_data/{TICKER}/{TICKER}_financial_data_{YYYYMMDD}.json"""
    ticker   = data["ticker"]
    date_str = datetime.now().strftime("%Y%m%d")
    filepath = get_ticker_dir(ticker) / f"{ticker}_financial_data_{date_str}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  💾 JSON → {filepath}")
    return str(filepath)


def export_to_csv(data: dict) -> list:
    """Exporta series históricas a Data/Stock_data/{TICKER}/csv/"""
    ticker  = data["ticker"]
    out_dir = get_ticker_dir(ticker) / "csv"
    out_dir.mkdir(exist_ok=True)
    files   = []
    for key, values in data.get("historical_data", {}).items():
        if isinstance(values, list) and values:
            fpath = out_dir / f"{ticker}_{key}.csv"
            pd.DataFrame(values).to_csv(fpath, index=False)
            files.append(str(fpath))
    fpath = out_dir / f"{ticker}_current_data.csv"
    pd.DataFrame([data.get("current_data", {})]).to_csv(fpath, index=False)
    files.append(str(fpath))
    print(f"  💾 {len(files)} CSVs → {out_dir}")
    return files


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL"]

    all_results = {}
    for symbol in tickers:
        result = collect_financial_data(symbol)
        all_results[symbol.upper()] = result
        export_to_json(result)

    if len(tickers) > 1:
        date_str = datetime.now().strftime("%Y%m%d")
        STOCK_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out = STOCK_DATA_DIR / f"consolidated_{date_str}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n✅ Consolidado → {out}")

    print("\n✅ Recolección completada.\n")