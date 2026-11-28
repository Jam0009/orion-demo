"""
ORION // Financial Terminal — Dash
===================================
Entry point principal de la aplicación.

Uso:
    python orion_dash.py

Estructura esperada:
    Stock_Analizer/
    ├── orion_dash.py
    ├── financial_dcf.py
    └── Data/
        ├── financial_data_collector.py
        ├── financial_metrics.py
        └── Stock_data/
"""

import os
import sys
import io
import csv
import json
import math
import re
import time
import base64
import glob
import threading
from pathlib import Path
from datetime import datetime, date

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output, State, callback_context, no_update, ALL
import dash_bootstrap_components as dbc

# ─────────────────────────────────────────────────────────────────────────────
# Paths e imports del backend (idénticos al app.py de Streamlit)
# ─────────────────────────────────────────────────────────────────────────────
ROOT       = Path(os.environ.get("ORION_ROOT", Path(__file__).resolve().parent))
DATA_DIR   = ROOT / "Data"
STOCK_DATA = DATA_DIR / "Stock_data"
sys.path.insert(0, str(DATA_DIR))

from financial_data_collector import collect_financial_data, export_to_json
from financial_metrics        import calculate_all_metrics, save_metrics, calc_zscore
from financial_dcf            import run_dcf, _calc_roic_norm as _crn
from data_manager             import DataManager
from symbols                import yf_symbol
from scoring_engine           import ScoringEngine, get_cap_tier

# ── DataManager global ────────────────────────────────────────────────────────
_dm = DataManager()

# ── Caché de scores con TTL de 5 segundos ────────────────────────────────────
_scores_cache: dict = {"data": None, "ts": 0.0}

# ── Caché de DCF por (ticker, last_refresh) ──────────────────────────────────
_dcf_cache: dict = {}

def _get_dcf_cached(tk: str, raw: dict, mets: dict) -> dict:
    """Corre run_dcf solo si los datos del ticker cambiaron desde el último cálculo."""
    last_refresh = _dm.get_last_refresh(tk)
    key = (tk, last_refresh)
    if key not in _dcf_cache:
        _dcf_cache[key] = run_dcf(raw, mets)
        # Limpia entradas antiguas del mismo ticker para no acumular memoria
        for old_key in [k for k in _dcf_cache if k[0] == tk and k != key]:
            del _dcf_cache[old_key]
    return _dcf_cache[key]

_results_cache: dict = {}   # {ticker: {"raw": ..., "metrics": ...}}
_results_v: int = 0

def _make_store() -> dict:
    """Returns the lightweight store-results value. Increments version on every call."""
    global _results_v
    _results_v += 1
    return {"tickers": list(_results_cache.keys()), "v": _results_v}

_SCORES_TTL = 5.0

def _get_scores_cached() -> list:
    """Devuelve todos los scores; refresca la caché si han pasado más de 5 s."""
    now = time.time()
    if _scores_cache["data"] is None or now - _scores_cache["ts"] > _SCORES_TTL:
        _scores_cache["data"] = _dm.get_scores()
        _scores_cache["ts"]   = now
    return _scores_cache["data"]

# SectorComparables — se construye en background al iniciar
try:
    from sector_comparables import SectorComparables as _SC
    _sc = _SC(_dm)
    import threading as _threading
    _threading.Thread(target=_sc.build, daemon=True, name="orion-comparables").start()
except Exception as _e:
    import logging as _logging
    _logging.getLogger("orion").warning(f"SectorComparables no disponible: {_e}")
    _sc = None

VERSION = "1.1.6"

# ─────────────────────────────────────────────────────────────────────────────
# Paleta (idéntica)
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "green":  "#54B88B",
    "pink":   "#C82B8C",
    "purple": "#BA27E6",
    "blue":   "#469DF6",
    "orange": "#ED792F",
    "bg":     "#090D1A",
    "panel":  "#0D1225",
    "border": "#1A2240",
    "muted":  "#3A4A6B",
    "dim":    "#8899BB",
    "text":   "#C8D8F0",
    "bright": "#E8F0FF",
}

TICKER_COLORS = [
    C["green"], C["blue"], C["orange"],
    C["pink"],  C["purple"],
    "#3A8B6A",  "#2A6DB5",  "#B55A20",  "#8A1A6A",  "#7A18A6",
]

def ticker_color(idx):
    return TICKER_COLORS[idx % len(TICKER_COLORS)]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _div_yield(cur: dict):
    """Dividend yield en % calculado como dividendo anual / precio.
    Los snapshots guardados antes del fix traen dividend_yield_pct inflado ×100
    (yfinance cambió el formato de dividendYield), así que no se usa ese campo
    cuando hay datos para recalcularlo."""
    dps, px = cur.get("dividend_per_share"), cur.get("share_price")
    if dps and px:
        return round(dps / px * 100, 2)
    return cur.get("dividend_yield_pct")


def fmt(val, decimals=2, suffix="", prefix="", na="—"):
    if val is None:
        return na
    if isinstance(val, (int, float)):
        if abs(val) >= 1e12: return f"{prefix}{val/1e12:.{decimals}f}T{suffix}"
        if abs(val) >= 1e9:  return f"{prefix}{val/1e9:.{decimals}f}B{suffix}"
        if abs(val) >= 1e6:  return f"{prefix}{val/1e6:.{decimals}f}M{suffix}"
        return f"{prefix}{val:.{decimals}f}{suffix}"
    return str(val)


def load_ticker_data(ticker: str) -> tuple:
    """
    Carga datos para un ticker desde DB, inyectando el precio más reciente
    de price_daily sobre el raw (que puede tener precio del último full refresh).
    Retorna (raw, mets) o (None, None).
    """
    raw, mets = _dm.load(ticker)
    if raw is None:
        return None, None

    # Sobrescribir precio con el valor más fresco de price_daily
    today = __import__("datetime").date.today().isoformat()
    price_row = _dm.conn.execute(
        """SELECT price, market_cap, pe_trailing FROM price_daily
           WHERE ticker=? ORDER BY date DESC LIMIT 1""",
        (ticker.upper(),)
    ).fetchone()

    if price_row and price_row["price"]:
        cur = raw.get("current_data", {})
        cur["share_price"] = price_row["price"]
        if price_row["market_cap"]:
            cur["market_cap"] = price_row["market_cap"]
        if price_row["pe_trailing"]:
            cur["pe_ratio_trailing"] = price_row["pe_trailing"]
        raw["current_data"] = cur

    return raw, mets


# Mantener alias para compatibilidad con cualquier código externo
def load_latest_json(ticker, kind="financial_data"):
    """Alias de compatibilidad — usa load_ticker_data en su lugar."""
    raw, mets = _dm.load(ticker)
    if kind == "financial_data":
        return raw
    if kind == "metrics":
        return mets
    return None


def validate_ticker(ticker: str) -> tuple[bool, str]:
    """
    Verifica rápidamente que un ticker existe en Yahoo Finance.
    Usa fast_info — una sola llamada ligera, sin descargar estados financieros.
    Retorna (is_valid: bool, message: str).
    """
    try:
        import yfinance as yf
        info = yf.Ticker(yf_symbol(ticker)).fast_info
        price = getattr(info, "last_price", None)
        if price and price > 0:
            return True, f"${price:.2f}"
        # fast_info puede devolver 0 o None para tickers inválidos
        return False, f"ticker no encontrado o sin precio"
    except Exception as e:
        return False, str(e)


def collect_and_compute(ticker):
    """
    Valida, descarga y calcula — retorna (raw, mets) o None si el ticker no existe.
    Guarda en DB solo si la descarga es exitosa y el ticker tiene precio válido.
    """
    try:
        # Validar antes de descargar el dataset completo
        is_valid, msg = validate_ticker(ticker)
        if not is_valid:
            print(f"[INVALID] {ticker}: {msg}")
            return None

        raw  = collect_financial_data(ticker)
        export_to_json(raw)
        mets = calculate_all_metrics(raw)
        save_metrics(mets)

        # Verificar que el raw tiene datos reales (precio > 0)
        price = raw.get("current_data", {}).get("share_price")
        if not price or price <= 0:
            print(f"[INVALID] {ticker}: sin precio en datos descargados — no se guarda en DB")
            return None

        # Persistir en DB solo si los datos son válidos
        _dm._save_to_db(ticker, raw, mets)
        _dm._update_earnings_meta(ticker)

        # zscore en mets viejos
        if not mets.get("zscore"):
            fx = (raw.get("fx_info", {}).get("fx_to_usd") or 1.0)
            mets["zscore"] = calc_zscore(
                raw.get("current_data", {}),
                raw.get("historical_data", {}),
                raw.get("company_info", {}),
                fx=fx,
            )
        return raw, mets
    except Exception as e:
        print(f"[ERROR] {ticker}: {e}")
        return None


def parse_tickers(raw_str):
    return [t.upper() for t in re.split(r"[\s,;]+", (raw_str or "").strip()) if t]

# ─────────────────────────────────────────────────────────────────────────────
# SVG lupa (inline, sin depender de fuentes)
# ─────────────────────────────────────────────────────────────────────────────
# SVG lupa — renderizado vía html.Img con data URI en el layout


# ─────────────────────────────────────────────────────────────────────────────
# App Dash
# ─────────────────────────────────────────────────────────────────────────────
# CSS cargado automáticamente desde assets/orion.css
_ASSETS = str(Path(__file__).resolve().parent / "assets")
app = Dash(
    __name__,
    assets_folder=_ASSETS,
    external_stylesheets=[],   # sin Bootstrap — CSS propio completo
    suppress_callback_exceptions=True,
    title="ORION // Financial Terminal",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server   # expone Flask para deployment

# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────
# Placeholder para el screener persistente; se puebla después de que
# render_screener_view() quede definida, antes de app.run().
_screener_ph = html.Div(id="screener-container", style={"display": "none"})

app.layout = html.Div(
    style={
        "background": "#090D1A",
        "minHeight": "100vh",
        "fontFamily": "'JetBrains Mono', monospace",
        "color": "#C8D8F0",
    },
    children=[

    # Store: resultados + estado de navegación
    dcc.Store(id="store-results",       storage_type="memory", data={"tickers": [], "v": 0}),
    dcc.Store(id="store-active-view",   storage_type="memory", data="screener"),
    dcc.Store(id="store-active-ticker", storage_type="memory", data=None),
    dcc.Store(id="detail-active-tab",   storage_type="memory", data="metricas"),
    dcc.Store(id="detail-tk",           storage_type="memory", data=None),
    dcc.Store(id="store-screener-exp",  storage_type="memory", data=[]),
    dcc.Interval(id="screener-poll", interval=3000, n_intervals=0, disabled=True),
    dcc.Store(id="store-screener-trigger", storage_type="memory", data=0),
    dcc.Store(id="store-screener-status",  storage_type="memory", data=""),
    dcc.Store(id="store-screener-table",   storage_type="memory", data=None),
    dcc.Store(id="store-screener-grade",   storage_type="memory", data="TODOS"),
    dcc.Store(id="store-screener-config",  storage_type="local",  data={
        "universes":    ["sp500"],
        "top_n":        100,
        "min_mktcap":   1_000_000_000,
        "max_mktcap":   None,
        "custom_tickers": "",
    }),
    dcc.Store(id="store-screener-panel",        storage_type="memory", data=False),
    dcc.Store(id="store-delete-pending",        storage_type="memory", data=None),
    dcc.Store(id="store-watchlist",        storage_type="memory", data=[]),
    dcc.Store(id="store-add-ticker",       storage_type="memory", data=None),
    dcc.Store(id="store-screener-sector",  storage_type="memory", data="TODOS"),
    dcc.Store(id="store-wl-sector",        storage_type="memory", data="TODOS"),
    dcc.Store(id="store-toppicks-n",       storage_type="memory", data=20),
    dcc.Store(id="store-toppicks-seccap",  storage_type="memory", data=True),
    dcc.Store(id="store-toppicks-sector",  storage_type="memory", data="TODOS"),
    dcc.Store(id="store-screener-subtab",  storage_type="memory", data="main"),
    dcc.Store(id="store-screener-page",    storage_type="memory", data=0),
    dcc.Store(id="store-toppicks-subtab",  storage_type="memory", data="main"),
    dcc.Download(id="toppicks-download"),
    dcc.Download(id="detail-download"),

    # (stubs eliminados — screener vive permanentemente en screener-container)

    # ── Modal de confirmación de borrado ─────────────────────────────────
    html.Div(
        id="delete-confirm-modal",
        children=[
            html.Div([
                html.Div("ELIMINAR TICKER", style={
                    "fontSize": "0.60rem", "fontWeight": "700", "letterSpacing": "0.14em",
                    "color": C["pink"], "marginBottom": "12px",
                }),
                html.Div(id="delete-modal-body", style={
                    "fontSize": "0.80rem", "color": C["text"], "marginBottom": "6px",
                }),
                html.Div(
                    "Se eliminarán todos los datos históricos: scores, métricas, precios y metadata. "
                    "Esta acción no se puede deshacer.",
                    style={
                        "fontSize": "0.65rem", "color": C["muted"],
                        "marginBottom": "20px", "lineHeight": "1.5",
                    },
                ),
                html.Div([
                    html.Button("Confirmar", id="delete-confirm-btn", n_clicks=0, style={
                        "cursor": "pointer",
                        "background": f"rgba(200,43,140,0.2)",
                        "border": f"1px solid {C['pink']}",
                        "borderRadius": "4px", "color": C["pink"],
                        "fontFamily": "'JetBrains Mono', monospace",
                        "fontSize": "0.68rem", "fontWeight": "700",
                        "padding": "6px 20px", "marginRight": "10px",
                    }),
                    html.Button("Cancelar", id="delete-cancel-btn", n_clicks=0, style={
                        "cursor": "pointer",
                        "background": "rgba(180,180,180,0.1)",
                        "border": f"1px solid {C['border']}",
                        "borderRadius": "4px", "color": C["dim"],
                        "fontFamily": "'JetBrains Mono', monospace",
                        "fontSize": "0.68rem", "fontWeight": "600",
                        "padding": "6px 20px",
                    }),
                ], style={"display": "flex", "gap": "8px"}),
            ], style={
                "background": C["panel"],
                "border": f"1px solid {C['pink']}66",
                "borderRadius": "8px",
                "padding": "24px 28px",
                "minWidth": "360px",
                "maxWidth": "440px",
                "boxShadow": "0 8px 32px rgba(0,0,0,0.6)",
            }),
        ],
        style={
            "display": "none",
            "position": "fixed", "top": "0", "left": "0",
            "width": "100vw", "height": "100vh",
            "background": "rgba(0,0,0,0.65)",
            "zIndex": "9999",
            "alignItems": "center", "justifyContent": "center",
        },
    ),

    # ── Topbar ────────────────────────────────────────────────────────────
    html.Div([
        html.Div("ORION", id="logo"),

        html.Div([
            dcc.Input(
                id="ticker-input",
                type="text",
                placeholder="AAPL, MSFT, GOOGL, AMZN ...",
                debounce=False,
                n_submit=0,
            ),
            html.Div(
                id="search-btn",
                n_clicks=0,
                style={
                    "width": "34px", "height": "34px",
                    "minWidth": "34px", "maxWidth": "34px",
                    "background": "#387FD3",
                    "border": "none",
                    "borderRadius": "50%",
                    "marginLeft": "8px",
                    "cursor": "pointer",
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "flexShrink": "0",
                    "alignSelf": "center",
                },
                children=html.Img(
                    src=(
                        "data:image/svg+xml;charset=utf-8,"
                        "%3Csvg xmlns='http://www.w3.org/2000/svg' "
                        "width='18' height='18' viewBox='0 0 24 24' "
                        "fill='none' stroke='white' stroke-width='1.5' "
                        "stroke-linecap='round' stroke-linejoin='round'%3E"
                        "%3Ccircle cx='11' cy='11' r='6'/%3E"
                        "%3Cline x1='16' y1='16' x2='21' y2='21'/%3E"
                        "%3C/svg%3E"
                    ),
                    style={"width": "18px", "height": "18px", "display": "block",
                           "pointerEvents": "none"},
                ),
            ),
        ], id="search-wrap"),


        # Botón screener — siempre en DOM pero permanentemente oculto (vive en screener view)
        html.Button([
            html.Span("◉", style={"color": "#54B88B", "fontSize": "0.65rem",
                                   "marginRight": "5px"}),
            "CORRER",
        ], id="screener-run-btn", n_clicks=0,
           className="screener-run-btn",
           style={"display": "none"}),

        # Botón config screener — siempre en DOM pero permanentemente oculto (vive en screener view)
        html.Button("⚙  CONFIG",
            id="screener-config-toggle",
            n_clicks=0,
            className="screener-filter-btn",
            style={"display": "none"},
        ),

    ], id="topbar"),

    # ── Body ──────────────────────────────────────────────────────────────
    html.Div([

        # Sidebar
        html.Div([
            html.Div("VISTA", style={
                "fontSize": "0.60rem", "color": "#3A4A6B",
                "letterSpacing": "0.12em", "padding": "0 16px 8px 16px",
                "textTransform": "uppercase",
            }),
            html.Div(id="sidebar-content"),
            html.Div(f"v{VERSION}", style={
                "fontSize": "0.58rem", "color": "#2A3A5A",
                "letterSpacing": "0.08em", "padding": "12px 16px 0 16px",
                "marginTop": "auto",
            }),
        ], id="sidebar", style={
            "width": "160px",
            "minWidth": "160px",
            "flexShrink": "0",
            "background": "#090D1A",
            "borderRight": "1px solid #1A2240",
            "display": "flex",
            "flexDirection": "column",
            "padding": "16px 0 12px 0",
            "overflowY": "auto",
        }),

        # Main
        html.Div([
            html.Div(id="status-bar", style={
                "minHeight": "24px", "padding": "4px 0",
                "fontSize": "0.72rem", "color": "#8899BB",
            }),
            _screener_ph,
            html.Div(id="main-content"),
        ], id="main", style={
            "flex": "1",
            "overflowY": "auto",
            "padding": "16px 24px",
        }),

    ], id="body", style={
        "display": "flex",
        "flex": "1",
        "overflow": "hidden",
        "height": "calc(100vh - 58px)",
    }),

], id="root")


# ─────────────────────────────────────────────────────────────────────────────
# Callback: buscar tickers
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("store-results",       "data"),
    Output("store-active-view",   "data"),
    Output("store-active-ticker", "data"),
    Output("status-bar",          "children"),
    Input("search-btn",   "n_clicks"),
    Input("ticker-input", "n_submit"),
    State("ticker-input", "value"),
    State("store-results","data"),
    prevent_initial_call=True,
)
def run_search(n_clicks, n_submit, raw_input, existing_results):
    tickers = parse_tickers(raw_input)
    if not tickers:
        return no_update, no_update, no_update, ""

    use_cache = True
    results   = {}
    status_parts = []   # lista de html.Span individuales para colores distintos

    for tk in tickers:
        raw, mets = None, None

        if use_cache:
            raw, mets = load_ticker_data(tk)
            if raw and mets:
                def _bg_check(ticker=tk):
                    try:
                        is_stale, reason = _dm.check_staleness(ticker)
                        if is_stale:
                            print(f"[BG] {ticker}: stale — {reason}")
                            _dm.full_refresh(ticker, force=True)
                    except Exception as e:
                        print(f"[BG] {ticker}: error en check — {e}")
                threading.Thread(target=_bg_check, daemon=True).start()
                status_parts.append(html.Span(
                    f"{tk} cargado desde DB",
                    style={"color": C["dim"]},
                ))

        if raw is None or mets is None:
            # Validar antes de intentar la descarga completa
            is_valid, val_msg = validate_ticker(tk)
            if not is_valid:
                status_parts.append(html.Span(
                    f"{tk} — ticker no encontrado",
                    style={"color": C["pink"], "fontWeight": "600"},
                ))
                continue

            status_parts.append(html.Span(
                f"Descargando {tk}...",
                style={"color": C["dim"]},
            ))
            res = collect_and_compute(tk)
            if res:
                raw, mets = res
                # Reemplazar el "Descargando..." por confirmación
                status_parts[-1] = html.Span(
                    f"{tk} descargado",
                    style={"color": C["dim"]},
                )
            else:
                status_parts[-1] = html.Span(
                    f"{tk} — error al descargar",
                    style={"color": C["orange"]},
                )
                continue

        # zscore en mets viejos (JSONs migrados sin zscore)
        if raw and mets and not mets.get("zscore"):
            fx = (raw.get("fx_info", {}).get("fx_to_usd") or 1.0)
            mets["zscore"] = calc_zscore(
                raw.get("current_data", {}),
                raw.get("historical_data", {}),
                raw.get("company_info", {}),
                fx=fx,
            )

        if raw and mets:
            results[tk] = {"raw": raw, "metrics": mets}

            # Calcular score en background si aún no existe para este ticker
            if not _dm.get_scores(tk):
                def _bg_score(ticker=tk, r=raw, m=mets):
                    try:
                        score_result = ScoringEngine().score(r, m)
                        _dm._save_score(ticker, score_result)
                        _scores_cache["ts"] = 0.0
                        _screener_view_cache = None
                        _last_navigate_build["key"] = None
                        print(f"[SCORE] {ticker}: {score_result.get('score'):.1f} {score_result.get('grade')}")
                    except Exception as e:
                        print(f"[SCORE] {ticker}: error — {e}")
                threading.Thread(target=_bg_score, daemon=True, name=f"orion-score-{tk}").start()

    # Construir status bar con separadores
    status_children = []
    for i, part in enumerate(status_parts):
        status_children.append(part)
        if i < len(status_parts) - 1:
            status_children.append(html.Span("  ·  ", style={"color": C["border"]}))

    status = html.Span(status_children, style={"fontSize": "0.72rem"})
    _results_cache.clear()
    _results_cache.update(results)
    return _make_store(), "compare", None, status


# ─────────────────────────────────────────────────────────────────────────────
# Callback: navegación sidebar
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("store-active-view",   "data", allow_duplicate=True),
    Output("store-active-ticker", "data", allow_duplicate=True),
    Output("detail-tk",           "data", allow_duplicate=True),
    Output("detail-active-tab",   "data", allow_duplicate=True),
    Input({"type": "sidebar-ticker-btn", "ticker": ALL}, "n_clicks"),
    State("store-results", "data"),
    prevent_initial_call=True,
)
def nav_ticker(n_clicks_list, results):
    ctx = callback_context
    if not ctx.triggered or not n_clicks_list or not any(n_clicks_list):
        return no_update, no_update, no_update, no_update
    triggered_id = ctx.triggered[0]["prop_id"]
    try:
        tk = json.loads(triggered_id.split(".")[0])["ticker"]
        return "detail", tk, tk, "metricas"
    except Exception:
        return no_update, no_update, no_update, no_update


# ─────────────────────────────────────────────────────────────────────────────
# Callback: toggle CSS del screener persistente
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("screener-container", "style"),
    Output("main-content",       "style"),
    Input("store-active-view",   "data"),
)
def toggle_screener_container(active_view):
    if active_view == "screener":
        return {"display": "block"}, {"display": "none"}
    return {"display": "none"}, {"display": "block"}


# ─────────────────────────────────────────────────────────────────────────────
# Callback: sidebar content
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("sidebar-content", "children"),
    Input("store-results",       "data"),
    Input("store-active-view",   "data"),
    Input("store-active-ticker", "data"),
)
def render_sidebar(results, active_view, active_ticker):
    results = _results_cache
    from dash import dcc as _dcc

    def btn_style(is_active):
        return {
            "display": "block", "width": "100%",
            "background": "#0D1225" if is_active else "transparent",
            "border": "none",
            "borderLeft": "2px solid #469DF6" if is_active else "2px solid transparent",
            "borderBottom": "1px solid #1A224044",
            "color": "#E8F0FF" if is_active else "#C8D8F0",
            "fontFamily": "'JetBrains Mono', monospace",
            "fontSize": "0.82rem", "fontWeight": "600",
            "letterSpacing": "0.06em",
            "padding": "10px 14px",
            "textAlign": "left",
            "cursor": "pointer",
        }

    items = [
        html.Button(
            "COMPARACIÓN",
            id={"type": "sidebar-compare-btn", "index": "compare"},
            n_clicks=0,
            style=btn_style(active_view == "compare"),
        ),
        html.Button(
            "SCREENER",
            id={"type": "sidebar-compare-btn", "index": "screener"},
            n_clicks=0,
            style=btn_style(active_view == "screener"),
        ),
        html.Button(
            "WATCHLIST",
            id={"type": "sidebar-compare-btn", "index": "watchlist"},
            n_clicks=0,
            style=btn_style(active_view == "watchlist"),
        ),
        html.Button(
            "TOP PICKS",
            id={"type": "sidebar-compare-btn", "index": "toppicks"},
            n_clicks=0,
            style={**btn_style(active_view == "toppicks"),
                   "borderLeft": f"2px solid {C['purple']}" if active_view == "toppicks" else "2px solid transparent"},
        ),
    ]

    if results:
        items.append(html.Div(
            "ACCIONES",
            style={
                "fontSize": "0.58rem", "color": "#3A4A6B",
                "letterSpacing": "0.12em", "padding": "14px 16px 6px 16px",
                "textTransform": "uppercase",
            },
        ))
        for tk in results:
            is_active = (active_view == "detail" and active_ticker == tk)
            items.append(html.Div([
                html.Button(
                    tk,
                    id={"type": "sidebar-ticker-btn", "ticker": tk},
                    n_clicks=0,
                    style={**btn_style(is_active),
                           "flex": "1", "borderBottom": "none",
                           "width": "auto"},
                ),
                html.Span(
                    "✕",
                    id={"type": "sidebar-remove-btn", "ticker": tk},
                    n_clicks=0,
                    title=f"Quitar {tk} del análisis",
                    style={
                        "padding": "0 10px",
                        "color": "#3A4A6B",
                        "cursor": "pointer",
                        "fontSize": "0.7rem",
                        "display": "flex",
                        "alignItems": "center",
                        "flexShrink": "0",
                        "borderBottom": "1px solid #1A224044",
                        "background": "#0D1225" if is_active else "transparent",
                    },
                ),
            ], style={
                "display": "flex",
                "alignItems": "stretch",
                "borderBottom": "1px solid #1A224044",
            }))

    return items


@app.callback(
    Output("store-results",       "data",  allow_duplicate=True),
    Output("store-active-view",   "data",  allow_duplicate=True),
    Output("store-active-ticker", "data",  allow_duplicate=True),
    Input({"type": "sidebar-remove-btn", "ticker": ALL}, "n_clicks"),
    State("store-results",       "data"),
    State("store-active-view",   "data"),
    State("store-active-ticker", "data"),
    prevent_initial_call=True,
)
def remove_ticker_from_analysis(n_clicks_list, results, active_view, active_ticker):
    ctx = callback_context
    if not ctx.triggered or not any(n_clicks_list):
        return no_update, no_update, no_update
    try:
        tk = json.loads(ctx.triggered[0]["prop_id"].split(".")[0])["ticker"]
    except Exception:
        return no_update, no_update, no_update

    _results_cache.pop(tk, None)

    # Si quitamos el ticker activo, volver a compare
    new_view   = active_view
    new_ticker = active_ticker
    if active_ticker == tk:
        new_view   = "compare"
        new_ticker = None

    return _make_store(), new_view, new_ticker


@app.callback(
    Output("store-active-view",   "data", allow_duplicate=True),
    Output("store-active-ticker", "data", allow_duplicate=True),
    Input({"type": "sidebar-compare-btn", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def nav_compare(n_clicks_list):
    ctx = callback_context
    if not ctx.triggered or not any(n_clicks_list):
        return no_update, no_update
    triggered_id = ctx.triggered[0]["prop_id"]
    try:
        idx = json.loads(triggered_id.split(".")[0]).get("index", "compare")
    except Exception:
        idx = "compare"
    return idx, None


@app.callback(
    Output("screener-run-btn",      "style"),
    Output("screener-config-toggle","style"),
    Input("store-active-view", "data"),
)
def toggle_screener_btn_visibility(active_view):
    # Botones movidos al interior de la vista screener — siempre ocultos en topbar
    return {"display": "none"}, {"display": "none"}


# ─────────────────────────────────────────────────────────────────────────────
# Callback: contenido principal
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("main-content", "children"),
    Input("store-results",       "data"),
    Input("store-active-view",   "data"),
    Input("store-active-ticker", "data"),
)
def render_main(results, active_view, active_ticker):
    results = _results_cache
    # ── Vista screener — manejada por screener-container persistente ─────────
    if active_view == "screener":
        return html.Div()

    # ── Vista watchlist ──────────────────────────────────────────────────────
    if active_view == "watchlist":
        return render_watchlist_view()

    # ── Vista Top Picks ──────────────────────────────────────────────────────
    if active_view == "toppicks":
        return render_toppicks_view()


    # ── Empty state ─────────────────────────────────────────────────────────
    if not results:
        return html.Div([
            html.Div("ORION", id="empty-logo"),
            html.Div([
                "Ingresa uno o más tickers en la barra superior",
                html.Br(),
                "separados por coma o espacio y presiona ",
                html.Span("⌕", style={"color": "#387FD3", "fontWeight": "700"}),
                " para analizar",
            ], id="empty-hint"),
            html.Div(
                "AAPL · MSFT · GOOGL · AMZN · NVDA · TSLA",
                id="empty-tickers",
            ),
        ], id="empty-state")

    tickers_list = list(results.keys())

    # ── Vista comparación ────────────────────────────────────────────────────
    if active_view == "compare":
        return render_compare(results, tickers_list)

    # ── Vista detalle ────────────────────────────────────────────────────────
    if active_view == "detail" and active_ticker and active_ticker in results:
        return render_detail(results, active_ticker)

    return html.Div()


# ─────────────────────────────────────────────────────────────────────────────
# Vista comparación
# ─────────────────────────────────────────────────────────────────────────────
def render_compare(results, tickers_list):
    return html.Div([
        # Tab bar
        html.Div([
            html.Button("TABLA COMPARATIVA", id="tab-btn-tabla",
                        className="tab-btn active", n_clicks=0),
            html.Button("GRÁFICOS",          id="tab-btn-charts",
                        className="tab-btn",        n_clicks=0),
            html.Button("PRECIO HISTÓRICO",  id="tab-btn-price",
                        className="tab-btn",        n_clicks=0),
        ], className="tab-bar"),

        dcc.Tabs(
            id="compare-tabs",
            value="tabla",
            style={"display": "none"},   # oculto — usamos nuestra propia tab bar
        ),

        # Contenido de tabs
        html.Div(
            render_tabla(results, tickers_list),
            id="compare-tab-content",
        ),

        # Store para tab activo
        dcc.Store(id="compare-active-tab", data="tabla"),
    ])


@app.callback(
    Output("compare-tab-content", "children"),
    Output("tab-btn-tabla",  "className"),
    Output("tab-btn-charts", "className"),
    Output("tab-btn-price",  "className"),
    Output("compare-active-tab", "data"),
    Input("tab-btn-tabla",  "n_clicks"),
    Input("tab-btn-charts", "n_clicks"),
    Input("tab-btn-price",  "n_clicks"),
    State("store-results",  "data"),
    State("compare-active-tab", "data"),
    prevent_initial_call=True,
)
def switch_compare_tab(n_tabla, n_charts, n_price, results, current_tab):
    results = _results_cache
    ctx  = callback_context
    if not ctx.triggered or not results:
        return no_update, no_update, no_update, no_update, no_update

    btn_id = ctx.triggered[0]["prop_id"].split(".")[0]
    tickers_list = list(results.keys())

    tab_map = {
        "tab-btn-tabla":  "tabla",
        "tab-btn-charts": "charts",
        "tab-btn-price":  "price",
    }
    active = tab_map.get(btn_id, current_tab)

    def cls(btn):
        return "tab-btn active" if tab_map[btn] == active else "tab-btn"

    if active == "tabla":
        content = render_tabla(results, tickers_list)
    elif active == "charts":
        content = render_charts(results, tickers_list)
    else:
        content = render_price(results, tickers_list)

    return (content,
            cls("tab-btn-tabla"),
            cls("tab-btn-charts"),
            cls("tab-btn-price"),
            active)


# ─────────────────────────────────────────────────────────────────────────────
# Tabla comparativa
# ─────────────────────────────────────────────────────────────────────────────
def render_tabla(results, tickers_list):
    # ── Scores por ticker (de la DB) ─────────────────────────────────────────
    score_map = {}
    try:
        score_rows = _dm.get_scores(*tickers_list)
        score_map  = {r["ticker"]: r for r in score_rows}
    except Exception as e:
        print(f"[render_tabla] get_scores error: {e}")

    # Colores de grade
    _grade_color = {
        "A+": C["green"], "A": C["green"], "A-": C["green"],
        "B+": C["blue"],  "B": C["blue"],  "B-": C["blue"],
        "C+": C["orange"],"C": C["orange"],"C-": C["orange"],
        "D":  C["pink"],  "F": C["pink"],
    }

    rows_def = [
        ("BÁSICOS",           None,                     None,   None),
        ("EPS TTM",           "eps_ttm",               "num",  "$"),
        ("P/E Trailing",      "pe_trailing",           "num",  "x"),
        ("P/E Forward",       "pe_forward",            "num",  "x"),
        ("P/B",               "price_to_book",         "num",  "x"),
        ("RENTABILIDAD",      None,                     None,   None),
        ("ROE (%)",           "roe_pct",               "pct",  None),
        ("ROA (%)",           "roa_pct",               "pct",  None),
        ("Net Margin (%)",    "net_profit_margin_pct", "pct",  None),
        ("Gross Margin (%)",  "gross_margin_pct",      "pct",  None),
        ("Op. Margin (%)",    "operating_margin_pct",  "pct",  None),
        ("LIQUIDEZ",          None,                     None,   None),
        ("Current Ratio",     "current_ratio",         "num",  "x"),
        ("Working Capital",   "working_capital",       "num",  "$"),
        ("CRECIMIENTO",       None,                     None,   None),
        ("Revenue CAGR (%)",  "revenue_cagr_pct",      "pct",  None),
        ("NI CAGR (%)",       "net_income_cagr_pct",   "pct",  None),
        ("EPS CAGR (%)",      "eps_cagr_pct",          "pct",  None),
        ("FCF CAGR (%)",      "fcf_cagr_pct",          "pct",  None),
    ]

    # Header
    th = [html.Th("MÉTRICA", style={"textAlign": "left"})]
    for idx, tk in enumerate(tickers_list):
        th.append(html.Th(tk, style={"color": ticker_color(idx)}))

    rows = []

    # ── Sección SCORE ORION ──────────────────────────────────────────────────
    if score_map:
        rows.append(html.Tr(
            [html.Td("SCORE ORION")] + [html.Td("") for _ in tickers_list],
            className="cat-row",
        ))

        # Score Total
        score_vals = [score_map.get(tk, {}).get("score") for tk in tickers_list]
        valid_scores = [v for v in score_vals if v is not None]
        best_score = max(valid_scores) if valid_scores else None
        tds = []
        for v in score_vals:
            if v is None:
                tds.append(html.Td("—", style={"color": C["border"]}))
            else:
                is_best = (v == best_score and len(valid_scores) > 1)
                mark = html.Sup("▲", className="best-mark") if is_best else ""
                color = C["green"] if v >= 70 else C["orange"] if v >= 50 else C["pink"]
                tds.append(html.Td(
                    [f"{v:.1f}", mark],
                    style={"color": color, "fontWeight": "700" if is_best else "600"},
                ))
        rows.append(html.Tr([html.Td("Score Total")] + tds))

        # Grade
        grade_tds = []
        for tk in tickers_list:
            g = score_map.get(tk, {}).get("grade")
            if not g:
                grade_tds.append(html.Td("—", style={"color": C["border"]}))
            else:
                grade_tds.append(html.Td(g, style={
                    "color": _grade_color.get(g, C["text"]),
                    "fontWeight": "700",
                }))
        rows.append(html.Tr([html.Td("Grade")] + grade_tds))

    # ── Resto de métricas ────────────────────────────────────────────────────
    for label, key, fmt_type, suffix in rows_def:
        if key is None:
            rows.append(html.Tr(
                [html.Td(label)] + [html.Td("") for _ in tickers_list],
                className="cat-row",
            ))
            continue

        vals = []
        for tk in tickers_list:
            v = results[tk]["metrics"].get("summary", {}).get(key)
            vals.append(v)

        valid = [v for v in vals if v is not None]
        if valid:
            best = min(valid) if key in ("pe_trailing", "pe_forward", "price_to_book") else max(valid)
        else:
            best = None

        tds = []
        for v in vals:
            if v is None:
                tds.append(html.Td("—", style={"color": C["border"]}))
                continue
            is_best = (v == best and len(valid) > 1)
            mark = html.Sup("▲", className="best-mark") if is_best else ""
            bold = {"fontWeight": "700"} if is_best else {}

            if fmt_type == "pct":
                sign  = "+" if v > 0 else ""
                color = C["green"] if v >= 0 else C["pink"]
                tds.append(html.Td(
                    [f"{sign}{v:.2f}%", mark],
                    style={"color": color, **bold},
                ))
            else:
                suf   = suffix or ""
                color = C["bright"] if is_best else C["text"]
                tds.append(html.Td(
                    [f"{v:.2f}{suf}", mark],
                    style={"color": color, **bold},
                ))

        rows.append(html.Tr([html.Td(label)] + tds))

    # CSV download
    data_export = {tk: results[tk]["metrics"].get("summary", {}) for tk in tickers_list}
    df_dl  = pd.DataFrame(data_export).T
    csv_bytes = df_dl.to_csv().encode()

    return html.Div([
        html.Div(
            html.Table([
                html.Thead(html.Tr(th)),
                html.Tbody(rows),
            ], className="fin-table"),
            style={"overflowX": "auto", "marginTop": "4px"},
        ),
        html.Div(
            "▲ mejor valor en la comparación",
            style={"fontSize": "0.65rem", "color": C["muted"], "marginTop": "8px"},
        ),
        html.Br(),
        html.A(
            "DESCARGAR CSV",
            id="download-csv",
            download=f"orion_{'_'.join(tickers_list)}_{datetime.now().strftime('%Y%m%d')}.csv",
            href="data:text/csv;charset=utf-8," + df_dl.to_csv(),
            style={
                "fontSize": "0.72rem", "color": C["dim"],
                "border": f"1px solid {C['border']}",
                "padding": "4px 10px", "borderRadius": "2px",
                "textDecoration": "none", "letterSpacing": "0.08em",
            },
        ),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Gráficos comparativos
# ─────────────────────────────────────────────────────────────────────────────
def render_charts(results, tickers_list):
    chart_items = [
        ("P/E Trailing",    "pe_trailing",           False),
        ("ROE (%)",         "roe_pct",               True),
        ("Net Margin (%)",  "net_profit_margin_pct", True),
        ("Current Ratio",   "current_ratio",         True),
        ("Rev. CAGR (%)",   "revenue_cagr_pct",      True),
        ("EPS CAGR (%)",    "eps_cagr_pct",          True),
    ]

    charts = []
    for label, key, _ in chart_items:
        vals, labs, clrs = [], [], []
        for idx, tk in enumerate(tickers_list):
            v = results[tk]["metrics"].get("summary", {}).get(key)
            if v is not None:
                vals.append(v)
                labs.append(tk)
                clrs.append(ticker_color(idx))
        if not vals:
            continue

        fig = go.Figure(go.Bar(
            x=labs, y=vals,
            marker_color=clrs,
            marker_line_width=0,
            text=[f"{v:.2f}" for v in vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono", size=13, color=C["text"]),
        ))
        fig.update_layout(
            title=dict(text=label, font=dict(
                family="JetBrains Mono", size=13, color=C["dim"])),
            height=260,
            margin=dict(t=36, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="JetBrains Mono", color=C["dim"]),
            xaxis=dict(showgrid=False, tickfont=dict(size=12)),
            yaxis=dict(showgrid=True, gridcolor=C["border"],
                       tickfont=dict(size=11), zeroline=False),
            showlegend=False,
        )
        charts.append(dcc.Graph(
            figure=fig,
            config={"displayModeBar": False},
            style={"flex": "1 1 46%", "minWidth": "280px"},
        ))

    return html.Div(charts, style={
        "display": "flex", "flexWrap": "wrap", "gap": "16px",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Precio / serie histórica
# ─────────────────────────────────────────────────────────────────────────────
HIST_OPTIONS = {
    "Precio mensual":       ("share_price_monthly",      "close",               "date"),
    "Revenue":              ("revenue_history",           "revenue",             "year"),
    "Net Income":           ("net_income_history",        "net_income",          "year"),
    "EPS":                  ("eps_history",               "eps",                 "year"),
    "Free Cash Flow":       ("free_cash_flow_history",    "free_cash_flow",      "year"),
    "EBITDA":               ("ebitda_history",            "ebitda",              "year"),
    "Gross Margin (%)":     ("gross_margin_history",      "gross_margin_pct",    "year"),
    "Operating Margin (%)": ("operating_margin_history",  "operating_margin_pct","year"),
    "Deuda Total":          ("debt_history",              "total_debt",          "year"),
    "CAPEX":                ("capex_history",             "capex",               "year"),
    "I+D":                  ("rd_history",                "rd_expense",          "year"),
}


def render_price(results, tickers_list):
    return html.Div([
        dcc.Dropdown(
            id="hist-metric-select",
            options=[{"label": k, "value": k} for k in HIST_OPTIONS],
            value="Precio mensual",
            clearable=False,
            style={
                "background": C["panel"], "color": C["bright"],
                "border": f"1px solid {C['border']}",
                "fontFamily": "JetBrains Mono",
                "fontSize": "0.82rem",
                "width": "260px", "marginBottom": "12px",
            },
        ),
        dcc.Graph(
            id="hist-chart",
            config={"displayModeBar": False},
            figure=go.Figure().update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            ),
            style={"height": "420px"},
        ),
        # Store oculto con los tickers actuales para el callback
        dcc.Store(id="hist-tickers", data=tickers_list),
    ])


@app.callback(
    Output("hist-chart", "figure"),
    Input("hist-metric-select", "value"),
    Input("hist-tickers",       "data"),   # trigger al montar
    State("store-results",      "data"),
)
def update_hist_chart(selected, tickers_list, results):
    results = _results_cache
    if not results or not selected:
        return go.Figure().update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    hist_key, val_key, x_key = HIST_OPTIONS[selected]
    fig = go.Figure()
    for idx, tk in enumerate(tickers_list or list(results.keys())):
        if tk not in results:
            continue
        series = results[tk]["raw"].get("historical_data", {}).get(hist_key, [])
        valid  = [(str(e.get(x_key, "")), e.get(val_key))
                  for e in series if e.get(val_key) is not None]
        if not valid:
            continue
        xs, ys = zip(*valid)
        col = ticker_color(idx)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", name=tk,
            line=dict(color=col, width=2),
            marker=dict(color=col, size=5),
        ))
    fig.update_layout(
        height=420, hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor=C["border"], zeroline=False),
        margin=dict(t=16, b=16, l=10, r=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de formato
# ─────────────────────────────────────────────────────────────────────────────
def _s(d, *keys, default=None):
    """Acceso seguro anidado."""
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
    return d

def _pct_color(v):
    if v is None: return C["border"]
    return C["green"] if v >= 0 else C["pink"]

def _signed(v, suffix="%", decimals=1):
    if v is None: return "—"
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{decimals}f}{suffix}"

# ─────────────────────────────────────────────────────────────────────────────
# KPI block
# ─────────────────────────────────────────────────────────────────────────────
def kpi_block(label, value, color=None):
    return html.Div([
        html.Div(label, style={
            "fontSize": "0.62rem", "color": C["muted"],
            "letterSpacing": "0.08em", "textTransform": "uppercase",
            "marginBottom": "3px",
        }),
        html.Div(value, style={
            "fontSize": "1.05rem", "fontWeight": "700",
            "color": color or C["bright"],
            "letterSpacing": "0.02em",
        }),
    ], style={
        "background": C["panel"],
        "border": f"1px solid {C['border']}",
        "borderRadius": "3px",
        "padding": "10px 14px",
        "minWidth": "110px",
    })

def section_label(text):
    return html.Div(text, style={
        "fontSize": "0.62rem", "color": C["muted"],
        "letterSpacing": "0.12em", "textTransform": "uppercase",
        "padding": "12px 0 6px 0", "borderBottom": f"1px solid {C['border']}",
        "marginBottom": "6px",
    })

def kpi_row(label, value, color=None):
    return html.Div([
        html.Span(label, style={"color": C["dim"], "fontSize": "0.78rem"}),
        html.Span(value, style={
            "color": color or C["bright"],
            "fontWeight": "600", "fontSize": "0.82rem",
        }),
    ], style={
        "display": "flex", "justifyContent": "space-between",
        "alignItems": "center", "padding": "4px 0",
        "borderBottom": f"1px solid {C['border']}22",
    })

# ─────────────────────────────────────────────────────────────────────────────
# Vista detalle completa
# ─────────────────────────────────────────────────────────────────────────────
def render_detail(results, tk):
    idx  = list(results.keys()).index(tk)
    col  = ticker_color(idx)
    data = results[tk]
    raw  = data["raw"]
    mets = data["metrics"]
    cur  = raw.get("current_data", {})
    comp = {**raw.get("company_info", {}), "ticker": tk}   # inyectar ticker para comparables
    hist = raw.get("historical_data", {})
    summ = mets.get("summary", {})
    wacc = raw.get("wacc", {})
    grw  = mets.get("growth", {})
    liq  = mets.get("liquidity", {})
    prof = mets.get("profitability", {})

    # ── Header ───────────────────────────────────────────────────────────────
    tags = [
        comp.get("sector"), comp.get("industry"),
        comp.get("country"), comp.get("exchange"), comp.get("currency"),
    ]
    tag_chips = [
        html.Span(t, style={
            "fontSize": "0.68rem", "color": C["muted"],
            "border": f"1px solid {C['border']}",
            "padding": "2px 8px", "borderRadius": "2px",
            "letterSpacing": "0.04em",
        }) for t in tags if t
    ]

    # Cap tier badge
    _mc = cur.get("market_cap")
    try:
        _cap_tier = get_cap_tier(_mc)
    except Exception:
        _cap_tier = "large_cap"
    _cap_badge_cfg = {
        "small_cap": ("SMALL CAP", C["blue"],   "rgba(70,157,246,0.15)"),
        "micro_cap": ("MICRO CAP", C["purple"], "rgba(186,39,230,0.15)"),
    }
    _cap_badge_el = html.Span()
    if _cap_tier in _cap_badge_cfg:
        _badge_label, _badge_color, _badge_bg = _cap_badge_cfg[_cap_tier]
        _cap_badge_el = html.Span(_badge_label, style={
            "fontSize": "0.58rem", "fontWeight": "700",
            "letterSpacing": "0.12em", "color": _badge_color,
            "background": _badge_bg, "border": f"1px solid {_badge_color}",
            "borderRadius": "3px", "padding": "2px 7px",
            "marginLeft": "12px", "alignSelf": "center",
            "verticalAlign": "middle",
        })

    header = html.Div([
        html.Div([
            html.Span(tk, style={
                "fontSize": "2.8rem", "fontWeight": "700",
                "color": C["bright"], "letterSpacing": "0.04em",
                "lineHeight": "1",
            }),
            html.Span(comp.get("name", ""), style={
                "fontSize": "1rem", "color": C["dim"],
                "fontWeight": "400", "marginLeft": "16px",
            }),
            _cap_badge_el,
            # ── Estrella watchlist ──────────────────────────────────────────
            html.Span(
                "★",
                id={"type": "wl-star-detail", "ticker": tk},
                n_clicks=0,
                title="Agregar a Watchlist",
                style={
                    "fontSize": "2.8rem", "marginLeft": "14px",
                    "cursor": "pointer", "lineHeight": "1",
                    "color": C["blue"] if tk in _dm.watchlist_tickers() else C["muted"],
                    "opacity": "1" if tk in _dm.watchlist_tickers() else "0.35",
                    "alignSelf": "center",
                },
            ),
            # ── Botón descargar resumen ─────────────────────────────────────
            html.Button(
                "⬇ CSV",
                id={"type": "detail-download-btn", "ticker": tk},
                n_clicks=0,
                title="Descargar resumen CSV",
                style={
                    "cursor": "pointer", "borderRadius": "4px",
                    "background": f"rgba(84,184,139,0.12)",
                    "border": f"1px solid {C['green']}44",
                    "color": C["green"], "fontFamily": "'JetBrains Mono',monospace",
                    "fontSize": "0.62rem", "fontWeight": "700",
                    "padding": "4px 12px", "letterSpacing": "0.08em",
                    "marginLeft": "16px", "alignSelf": "center",
                    "whiteSpace": "nowrap",
                },
            ),
        ], style={"display": "flex", "alignItems": "baseline", "marginBottom": "10px"}),
        html.Div(tag_chips, style={"display": "flex", "gap": "6px", "flexWrap": "wrap"}),
    ], style={"marginBottom": "20px", "marginTop": "8px"})

    # ── KPIs rápidos ─────────────────────────────────────────────────────────
    roe   = summ.get("roe_pct")
    rcagr = summ.get("revenue_cagr_pct")
    kpis  = html.Div([
        kpi_block("Precio",     fmt(cur.get("share_price"), prefix="$")),
        kpi_block("Market Cap", fmt(cur.get("market_cap"))),
        kpi_block("P/E",        fmt(summ.get("pe_trailing"), suffix="x")),
        kpi_block("ROE",        fmt(roe, suffix="%"),
                  color=C["green"] if roe and roe > 0 else C["pink"] if roe else None),
        kpi_block("Rev. CAGR",  fmt(rcagr, suffix="%"),
                  color=C["green"] if rcagr and rcagr > 0 else C["pink"] if rcagr else None),
        kpi_block("WACC",       fmt(wacc.get("wacc"), suffix="%")),
    ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "20px"})

    # ── Score ORION ───────────────────────────────────────────────────────────
    _score_row = {}
    try:
        _sr = _dm.get_scores(tk)
        if _sr:
            _score_row = _sr[0]
    except Exception as e:
        print(f"[render_detail] get_scores({tk}) error: {e}")

    _grade_color_map = {
        "A+": C["green"], "A": C["green"], "A-": C["green"],
        "B+": C["blue"],  "B": C["blue"],  "B-": C["blue"],
        "C+": C["orange"],"C": C["orange"],"C-": C["orange"],
        "D":  C["pink"],  "F": C["pink"],
    }

    def _pillar_chip(label, val):
        if val is None:
            return html.Div()
        col = C["green"] if val >= 70 else C["orange"] if val >= 50 else C["pink"]
        bar_w = f"{val:.0f}%"
        return html.Div([
            html.Div(label, style={
                "fontSize": "0.58rem", "color": C["dim"],
                "letterSpacing": "0.08em", "marginBottom": "3px",
                "whiteSpace": "nowrap",
            }),
            html.Div([
                html.Div(style={
                    "width": bar_w, "height": "3px",
                    "background": col, "borderRadius": "2px",
                    "transition": "width 0.3s",
                }),
            ], style={
                "width": "80px", "height": "3px",
                "background": f"{C['border']}", "borderRadius": "2px",
                "marginBottom": "3px",
            }),
            html.Div(f"{val:.1f}", style={
                "fontSize": "0.75rem", "fontWeight": "600", "color": col,
            }),
        ], style={"display": "flex", "flexDirection": "column", "alignItems": "flex-start"})

    score_block = html.Div()
    if _score_row:
        _sc_val   = _score_row.get("score")
        _grade    = _score_row.get("grade", "")
        _gc       = _grade_color_map.get(_grade, C["text"])
        _sc_color = C["green"] if _sc_val and _sc_val >= 70 else C["orange"] if _sc_val and _sc_val >= 50 else C["pink"]
        _pillars_data = [
            ("RENTAB.",    _score_row.get("pillar_profitability")),
            ("CREC.",      _score_row.get("pillar_growth")),
            ("BALANCE",    _score_row.get("pillar_balance")),
            ("VALUACIÓN",  _score_row.get("pillar_valuation")),
            ("CONSIST.",   _score_row.get("pillar_consistency")),
            ("MOMENTUM",   _score_row.get("pillar_momentum")),
        ]
        score_block = html.Div([
            # Score total + grade
            html.Div([
                html.Div([
                    html.Span(f"{_sc_val:.1f}" if _sc_val is not None else "—", style={
                        "fontSize": "2.2rem", "fontWeight": "700",
                        "color": _sc_color, "lineHeight": "1",
                    }),
                    html.Span("/100", style={
                        "fontSize": "0.75rem", "color": C["muted"],
                        "marginLeft": "4px", "alignSelf": "flex-end",
                    }),
                ], style={"display": "flex", "alignItems": "baseline"}),
                html.Span(_grade, style={
                    "fontSize": "1.1rem", "fontWeight": "700",
                    "color": _gc,
                    "background": f"{_gc}15",
                    "border": f"1px solid {_gc}55",
                    "borderRadius": "4px", "padding": "2px 10px",
                    "marginLeft": "12px", "alignSelf": "center",
                }),
                html.Span("SCORE ORION", style={
                    "fontSize": "0.58rem", "color": C["muted"],
                    "letterSpacing": "0.12em", "marginLeft": "16px",
                    "alignSelf": "center",
                }),
            ], style={"display": "flex", "alignItems": "center", "marginRight": "32px"}),
            # Pilares
            html.Div([
                _pillar_chip(lbl, val) for lbl, val in _pillars_data
            ], style={
                "display": "flex", "gap": "20px", "alignItems": "flex-start",
            }),
        ], style={
            "display": "flex", "alignItems": "center", "flexWrap": "wrap",
            "gap": "16px", "marginBottom": "20px",
            "padding": "12px 16px",
            "background": C["panel"],
            "border": f"1px solid {C['border']}",
            "borderRadius": "6px",
        })

    # ── Descripción ──────────────────────────────────────────────────────────
    desc = comp.get("description")
    desc_block = html.Details([
        html.Summary("Descripción del negocio", style={
            "fontSize": "0.75rem", "color": C["dim"],
            "cursor": "pointer", "letterSpacing": "0.06em",
            "padding": "4px 0", "marginBottom": "4px",
        }),
        html.Div(desc, style={
            "fontSize": "0.75rem", "color": C["dim"],
            "lineHeight": "1.8", "marginTop": "6px",
            "maxHeight": "140px", "overflowY": "auto",
        }),
    ], style={"marginBottom": "16px"}) if desc else html.Div()

    # ── Tab bar ───────────────────────────────────────────────────────────────
    tab_names = ["MÉTRICAS", "ENTRADA", "SERIES HIST.", "CRECIMIENTO YoY", "DCF", "WACC", "Z-SCORE", "MONTE CARLO", "TÉCNICO", "CALIDAD", "MOMENTUM"]
    tab_ids   = ["metricas", "entrada", "series", "yoy", "dcf", "wacc_tab", "zscore", "montecarlo", "tecnico", "calidad", "momentum"]

    tab_bar = html.Div([
        html.Button(name,
            id={"type": "detail-tab-btn", "tab": tid},
            className="tab-btn" + (" active" if i == 0 else ""),
            n_clicks=0,
        )
        for i, (name, tid) in enumerate(zip(tab_names, tab_ids))
    ], className="tab-bar")

    tab_content = html.Div(
        render_tab_metricas(cur, summ, comp),
        id="detail-tab-content",
    )

    # Store para saber qué ticker está activo en el detalle
    return html.Div([
        header, kpis, score_block, desc_block,
        tab_bar, tab_content,
    ])


@app.callback(
    Output("detail-tab-content", "children"),
    Output({"type": "detail-tab-btn", "tab": ALL}, "className"),
    Output("detail-active-tab", "data"),
    Input({"type": "detail-tab-btn", "tab": ALL}, "n_clicks"),
    State("store-results",    "data"),
    State("detail-tk",        "data"),
    State("detail-active-tab","data"),
    prevent_initial_call=True,
)
def switch_detail_tab(n_clicks_list, results, tk, current_tab):
    results = _results_cache
    ctx = callback_context
    if not ctx.triggered or not results or not tk:
        return no_update, no_update, no_update

    triggered_id = ctx.triggered[0]["prop_id"]
    try:
        active_tab = json.loads(triggered_id.split(".")[0])["tab"]
    except Exception:
        return no_update, no_update, no_update

    tab_ids = ["metricas", "entrada", "series", "yoy", "dcf", "wacc_tab", "zscore", "montecarlo", "tecnico", "calidad", "momentum"]
    classes = [
        "tab-btn active" if tid == active_tab else "tab-btn"
        for tid in tab_ids
    ]

    data  = results[tk]
    raw   = data["raw"]
    mets  = data["metrics"]
    cur   = raw.get("current_data", {})
    comp  = {**raw.get("company_info", {}), "ticker": tk}   # ticker para comparables
    hist  = raw.get("historical_data", {})
    summ  = mets.get("summary", {})
    wacc  = raw.get("wacc", {})
    grw   = mets.get("growth", {})
    liq   = mets.get("liquidity", {})
    prof  = mets.get("profitability", {})
    idx   = list(results.keys()).index(tk)
    col   = ticker_color(idx)

    if active_tab == "metricas":
        content = render_tab_metricas(cur, summ, comp)
    elif active_tab == "entrada":
        score_rows = _dm.get_scores(tk)
        score_row_data = score_rows[0] if score_rows else {}
        content = render_tab_entrada(tk, cur, summ, mets, raw, score_row_data)
    elif active_tab == "series":
        content = render_tab_series(hist, mets, raw, col, comp)
    elif active_tab == "yoy":
        content = render_tab_yoy(grw, prof, liq, col)
    elif active_tab == "dcf":
        content = render_tab_dcf(raw, mets, cur, summ)
    elif active_tab == "wacc_tab":
        content = render_tab_wacc(raw, mets, comp)
    elif active_tab == "zscore":
        content = render_tab_zscore(mets)
    elif active_tab == "montecarlo":
        content = render_tab_montecarlo(tk, raw, mets)
    elif active_tab == "tecnico":
        content = render_tab_tecnico(tk)
    elif active_tab == "calidad":
        content = render_tab_calidad(raw, mets, tk)
    elif active_tab == "momentum":
        content = render_tab_momentum(raw)
    else:
        content = html.Div()

    return content, classes, active_tab


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Métricas actuales
# ─────────────────────────────────────────────────────────────────────────────
def render_tab_metricas(cur, summ, comp):
    ticker  = comp.get("ticker") or comp.get("symbol", "")
    sector  = comp.get("sector", "")

    # ── Percentiles sectoriales ───────────────────────────────────────────────
    comp_data  = {}
    sector_tag = None
    sector_n   = 0
    if _sc and ticker:
        try:
            comp_result = _sc.get_percentiles(ticker)
            if comp_result.get("has_data"):
                comp_data  = comp_result.get("metrics", {})
                sector_tag = comp_result.get("sector")
                sector_n   = comp_result.get("sector_n", 0)
        except Exception as e:
            print(f"[render_tab_metricas] get_percentiles({ticker}) error: {e}")

    def _pct_badge(key):
        """Retorna un badge de percentil si hay datos para esa métrica."""
        m = comp_data.get(key)
        if not m or not m.get("has_data") or m.get("percentile") is None:
            return html.Span()
        pct = m["percentile"]
        col = {
            "green":  C["green"],
            "orange": C["orange"],
            "red":    C["pink"],
        }.get(m["color"], C["dim"])
        # Descripción tooltip
        med = m.get("sector_median")
        med_str = f"  mediana={med:.1f}" if med is not None else ""
        arrow = "↑" if m["higher_is_better"] else "↓"
        return html.Span(
            f"P{pct:.0f}{arrow}",
            title=f"Percentil {pct:.0f} en {sector_tag} (n={m['sector_n']}){med_str}",
            style={
                "fontSize":     "0.58rem",
                "fontWeight":   "600",
                "color":        col,
                "background":   f"{col}18",
                "border":       f"1px solid {col}55",
                "borderRadius": "3px",
                "padding":      "0px 4px",
                "marginLeft":   "5px",
                "letterSpacing":"0.04em",
                "cursor":       "default",
                "userSelect":   "none",
            },
        )

    col_style = {
        "flex": "1", "minWidth": "180px",
        "display": "flex", "flexDirection": "column", "gap": "2px",
    }

    def col_block(title, rows):
        return html.Div([section_label(title), *rows], style=col_style)

    def kpi_row_p(label, value_str, key=None, color=None):
        """kpi_row con badge de percentil opcional."""
        badge = _pct_badge(key) if key else html.Span()
        return html.Div([
            html.Span(label, style={"color": C["dim"], "fontSize": "0.75rem",
                                    "flex": "1"}),
            html.Span(value_str,
                      style={"color": color or C["text"],
                             "fontWeight": "600", "fontSize": "0.80rem"}),
            badge,
        ], style={"display": "flex", "alignItems": "center",
                  "padding": "4px 0",
                  "borderBottom": f"1px solid {C['border']}22",
                  "gap": "4px"})

    # ── Cabecera de sector (solo si hay comparables) ──────────────────────────
    sector_header = html.Div()
    if sector_tag and sector_n:
        sector_header = html.Div([
            html.Span("COMPARABLES SECTORIALES  ·  ", style={
                "color": C["blue"], "fontWeight": "700",
                "fontSize": "0.62rem", "letterSpacing": "0.10em",
            }),
            html.Span(f"{sector_tag}  ·  n={sector_n} tickers  ·  "
                      f"badges: P= percentil  ↑ = mayor es mejor  ↓ = menor es mejor",
                style={"color": C["dim"], "fontSize": "0.62rem"}),
        ], style={
            "background":   f"{C['blue']}10",
            "border":       f"1px solid {C['blue']}33",
            "borderRadius": "3px",
            "padding":      "6px 10px",
            "marginBottom": "12px",
        })

    valuacion = col_block("Valuación", [
        kpi_row_p("Precio",       fmt(cur.get("share_price"), prefix="$")),
        kpi_row_p("EPS TTM",      fmt(summ.get("eps_ttm"), prefix="$")),
        kpi_row_p("EPS Forward",  fmt(cur.get("eps_forward"), prefix="$")),
        kpi_row_p("P/E Trailing", fmt(summ.get("pe_trailing"), suffix="x"),
                  key="pe_trailing"),
        kpi_row_p("P/E Forward",  fmt(summ.get("pe_forward"),  suffix="x"),
                  key="pe_forward"),
        kpi_row_p("P/B",          fmt(summ.get("price_to_book"), suffix="x"),
                  key="price_to_book"),
        kpi_row_p("P/S TTM",      fmt(cur.get("price_to_sales_ttm"), suffix="x"),
                  key="price_to_sales_ttm"),
    ])

    rentabilidad = col_block("Rentabilidad", [
        kpi_row_p("ROE (%)",      fmt(summ.get("roe_pct"), suffix="%"),
                  key="roe_pct",
                  color=C["green"] if summ.get("roe_pct") and summ["roe_pct"] > 0 else C["pink"]),
        kpi_row_p("ROA (%)",      fmt(summ.get("roa_pct"), suffix="%"),
                  key="roa_pct",
                  color=C["green"] if summ.get("roa_pct") and summ["roa_pct"] > 0 else C["pink"]),
        kpi_row_p("ROIC (%)",     fmt(summ.get("roic_pct"), suffix="%"),
                  key="roic_pct"),
        kpi_row_p("Net Margin",   fmt(summ.get("net_profit_margin_pct"), suffix="%"),
                  key="net_profit_margin_pct"),
        kpi_row_p("Gross Margin", fmt(summ.get("gross_margin_pct"), suffix="%"),
                  key="gross_margin_pct"),
        kpi_row_p("Op. Margin",   fmt(summ.get("operating_margin_pct"), suffix="%"),
                  key="operating_margin_pct"),
        kpi_row_p("EBITDA",       fmt(cur.get("ebitda"))),
        kpi_row_p("FCF TTM",      fmt(cur.get("free_cash_flow_ttm"))),
    ])

    cr = summ.get("current_ratio")
    balance = col_block("Balance & Liquidez", [
        kpi_row_p("Current Ratio", fmt(cr, suffix="x"),
                  key="current_ratio",
                  color=C["green"] if cr and cr >= 1 else C["pink"]),
        kpi_row_p("Working Cap.",  fmt(summ.get("working_capital"))),
        kpi_row_p("Deuda Total",   fmt(cur.get("total_debt"))),
        kpi_row_p("Equity",        fmt(cur.get("equity_total"))),
        kpi_row_p("Activos Circ.", fmt(cur.get("current_assets"))),
        kpi_row_p("Pasivos Circ.", fmt(cur.get("current_liabilities"))),
        kpi_row_p("Empleados",     fmt(comp.get("full_time_employees"), decimals=0)),
    ])

    crecimiento = col_block("Crecimiento", [
        kpi_row_p("Rev. CAGR",  fmt(summ.get("revenue_cagr_pct"), suffix="%"),
                  key="revenue_cagr_pct",
                  color=C["green"] if summ.get("revenue_cagr_pct") and summ["revenue_cagr_pct"] > 0 else C["pink"]),
        kpi_row_p("NI CAGR",    fmt(summ.get("net_income_cagr_pct"), suffix="%"),
                  color=C["green"] if summ.get("net_income_cagr_pct") and summ["net_income_cagr_pct"] > 0 else C["pink"]),
        kpi_row_p("EPS CAGR",   fmt(summ.get("eps_cagr_pct"), suffix="%"),
                  key="eps_cagr_pct",
                  color=C["green"] if summ.get("eps_cagr_pct") and summ["eps_cagr_pct"] > 0 else C["pink"]),
        kpi_row_p("FCF CAGR",   fmt(summ.get("fcf_cagr_pct"), suffix="%"),
                  key="fcf_cagr_pct",
                  color=C["green"] if summ.get("fcf_cagr_pct") and summ["fcf_cagr_pct"] > 0 else C["pink"]),
        section_label("Dividendos"),
        kpi_row_p("Div./Acción", fmt(cur.get("dividend_per_share"), prefix="$")),
        kpi_row_p("Yield",       fmt(_div_yield(cur), suffix="%")),
        kpi_row_p("Total Div.",  fmt(cur.get("annual_dividends_total"))),
    ])

    return html.Div([
        sector_header,
        html.Div([valuacion, rentabilidad, balance, crecimiento],
                 style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Series históricas
# ─────────────────────────────────────────────────────────────────────────────
def render_tab_series(hist, mets, raw, col, comp=None):
    comp = comp or {}
    sector   = comp.get("sector", "")
    industry = comp.get("industry", "")
    _FINANCIAL_SECTORS    = {"Financial Services", "Financials"}
    _FINANCIAL_INDUSTRIES = {
        "Banks - Regional", "Banks - Diversified", "Credit Services",
        "Insurance - Life", "Insurance - Property & Casualty",
        "Insurance - Diversified", "Insurance - Specialty", "Insurance Brokers",
        "Asset Management", "Capital Markets", "Mortgage Finance",
    }
    is_financial = sector in _FINANCIAL_SECTORS or industry in _FINANCIAL_INDUSTRIES
    # ── Nota de moneda ──────────────────────────────────────────────────────
    fx_info  = raw.get("fx_info", {})
    currency = fx_info.get("currency", "USD")
    fx_rate  = fx_info.get("fx_to_usd")
    fx_orig  = fx_info.get("currency_original")
    if currency == "USD":
        note = "Cifras en USD"
    elif fx_rate:
        note = (f"Cifras en {currency}"
                + (f" — yfinance reportó originalmente '{fx_orig}'" if fx_orig else "")
                + f"  ·  1 {currency} = {fx_rate:.4f} USD")
    else:
        note = f"Cifras en {currency}"

    currency_note = html.Div(note, style={
        "fontSize": "0.72rem", "color": C["muted"],
        "borderLeft": f"2px solid {C['border']}",
        "padding": "4px 10px", "marginBottom": "14px",
    })

    # ── Construir datos calculados ──────────────────────────────────────────
    hist = dict(hist)
    roic_hist = mets.get("roic", {}).get("roic_history", [])
    hist["roic_history_flat"] = roic_hist

    # ROE histórico (ya calculado en profitability)
    roe_hist = mets.get("profitability", {}).get("roe_history", [])
    hist["roe_history_flat"] = roe_hist

    # Indexar revenue y capex y FCF por año para cálculos derivados
    rev_by_yr  = {str(e["year"]): e["revenue"]
                  for e in hist.get("revenue_history", []) if e.get("revenue")}
    fcf_by_yr  = {str(e["year"]): e["free_cash_flow"]
                  for e in hist.get("free_cash_flow_history", []) if e.get("free_cash_flow") is not None}
    capex_by_yr = {str(e["year"]): e["capex"]
                   for e in hist.get("capex_history", []) if e.get("capex") is not None}
    rd_by_yr   = {str(e["year"]): e["rd_expense"]
                  for e in hist.get("rd_history", []) if e.get("rd_expense") is not None}
    ca_by_yr   = {str(e["year"]): e["current_assets"]
                  for e in hist.get("current_assets_history", []) if e.get("current_assets") is not None}
    cl_by_yr   = {str(e["year"]): e["current_liabilities"]
                  for e in hist.get("current_liabilities_history", []) if e.get("current_liabilities") is not None}

    # OCF ≈ FCF + CAPEX
    all_years_set = set(fcf_by_yr) | set(capex_by_yr)
    ocf_by_yr = {}
    for y in all_years_set:
        fcf = fcf_by_yr.get(y)
        cpx = capex_by_yr.get(y)
        if fcf is not None and cpx is not None:
            ocf_by_yr[y] = fcf + abs(cpx)

    # Listas sintéticas para métricas calculadas
    def make_derived_hist(by_yr, key):
        return [{"year": int(y), key: v} for y, v in sorted(by_yr.items())]

    fcf_margin_by_yr = {y: (fcf_by_yr[y] / rev_by_yr[y] * 100)
                        for y in fcf_by_yr if y in rev_by_yr and rev_by_yr[y]}
    capex_int_by_yr  = {y: (abs(capex_by_yr[y]) / rev_by_yr[y] * 100)
                        for y in capex_by_yr if y in rev_by_yr and rev_by_yr[y]}
    rd_int_by_yr     = {y: (rd_by_yr[y] / rev_by_yr[y] * 100)
                        for y in rd_by_yr if y in rev_by_yr and rev_by_yr[y]}
    reinv_by_yr      = {y: (abs(capex_by_yr[y]) / ocf_by_yr[y] * 100)
                        for y in capex_by_yr if y in ocf_by_yr and ocf_by_yr[y]}
    current_ratio_by_yr = {y: (ca_by_yr[y] / cl_by_yr[y])
                            for y in ca_by_yr if y in cl_by_yr and cl_by_yr[y]}

    hist["fcf_margin_hist"]     = make_derived_hist(fcf_margin_by_yr,  "fcf_margin_pct")
    hist["capex_int_hist"]      = make_derived_hist(capex_int_by_yr,   "capex_intensity_pct")
    hist["rd_int_hist"]         = make_derived_hist(rd_int_by_yr,      "rd_intensity_pct")
    hist["reinv_hist"]          = make_derived_hist(reinv_by_yr,       "reinvestment_rate_pct")
    hist["current_ratio_hist"]  = make_derived_hist(current_ratio_by_yr, "current_ratio")

    # ── Definición de secciones ─────────────────────────────────────────────
    # (label, hist_key, value_key, unit, anomaly_direction, anomaly_threshold)
    # anomaly_direction: "up_bad" | "down_bad" | None
    # anomaly_threshold: % change that triggers highlight
    sections = [
        ("CRECIMIENTO", [
            ("Revenue",         "revenue_history",         "revenue",              "$",  "down_bad", 10),
            ("Net Income",      "net_income_history",      "net_income",           "$",  "down_bad", 15),
            ("EPS",             "eps_history",             "eps",                  "$",  "down_bad", 15),
            ("Free Cash Flow",  "free_cash_flow_history",  "free_cash_flow",       "$",  "down_bad", 10),
            ("EBITDA",          "ebitda_history",          "ebitda",               "$",  "down_bad", 10),
            ("EBIT",            "ebit_history",            "ebit",                 "$",  "down_bad", 10),
        ]),
        ("RENTABILIDAD & MÁRGENES", [
            ("Gross Margin",    "gross_margin_history",    "gross_margin_pct",     "%",  "down_bad",  3),
            ("Op. Margin",      "operating_margin_history","operating_margin_pct", "%",  "down_bad",  3),
            ("FCF Margin",      "fcf_margin_hist",         "fcf_margin_pct",       "%",  "down_bad",  5),
            ("ROIC",            "roic_history_flat",       "roic_pct",             "%",  "down_bad",  3),
        ] if not is_financial else [
            ("Op. Margin",      "operating_margin_history","operating_margin_pct", "%",  "down_bad",  3),
            ("ROE",             "roe_history_flat",        "roe_pct",              "%",  "down_bad",  5),
            # ROIC no aplica para bancos: el cash son depósitos de clientes
        ]),
        ("GENERACIÓN DE EFECTIVO", [
            ("Free Cash Flow",  "free_cash_flow_history",  "free_cash_flow",       "$",  "down_bad", 10),
            ("CAPEX",           "capex_history",           "capex",                "$",  "up_bad",   30),
            ("I+D",             "rd_history",              "rd_expense",           "$",  None,        0),
        ]),
        ("CAPITAL ALLOCATION", [
            ("CAPEX Intensity", "capex_int_hist",          "capex_intensity_pct",  "%",  "up_bad",   30),
            ("I+D Intensity",   "rd_int_hist",             "rd_intensity_pct",     "%",  None,        0),
            ("Reinvestment Rate","reinv_hist",             "reinvestment_rate_pct","%",  "up_bad",   20),
        ]),
        ("BALANCE & LIQUIDEZ", [
            ("Deuda Total",     "debt_history",            "total_debt",           "$",  "up_bad",   20),
            ("Equity",          "equity_history",          "equity",               "$",  "down_bad", 10),
            ("Current Ratio",   "current_ratio_hist",      "current_ratio",        "x",  "down_bad", 10),
            ("Activos Circ.",   "current_assets_history",  "current_assets",       "$",  None,        0),
            ("Pasivos Circ.",   "current_liabilities_history","current_liabilities","$", "up_bad",   15),
        ]),
    ]

    # ── Reunir todos los años ────────────────────────────────────────────────
    all_years = set()
    for _, rows in sections:
        for _, hk, vk, _, _, _ in rows:
            for e in hist.get(hk, []):
                if e.get(vk) is not None:
                    all_years.add(str(e.get("year", "")))
    years = sorted(all_years)

    if not years:
        return html.Div("Sin datos históricos.", style={"color": C["dim"], "padding": "20px"})

    n_years = len(years)

    # ── Helper: CAGR ─────────────────────────────────────────────────────────
    def calc_cagr(vals):
        non_null = [v for v in vals if v is not None]
        if len(non_null) < 2:
            return None
        v0, vN = non_null[0], non_null[-1]
        n = len(non_null) - 1
        if v0 <= 0 or vN <= 0:
            return None
        return ((vN / v0) ** (1 / n) - 1) * 100

    # ── Helper: sparkline ────────────────────────────────────────────────────
    def make_sparkline(vals, unit):
        non_null = [(i, v) for i, v in enumerate(vals) if v is not None]
        if len(non_null) < 2:
            return html.Td("", style={"width": "80px"})
        xs = [p[0] for p in non_null]
        ys = [p[1] for p in non_null]
        spark_col = col
        if unit in ("$", "x"):
            trend = ys[-1] - ys[0]
        else:
            trend = ys[-1] - ys[0]
        spark_col = C["green"] if trend >= 0 else C["pink"]
        # Convertir hex a rgba para fillcolor (Plotly no acepta hex+alpha)
        def hex_to_rgba(h, a=0.10):
            h = h.lstrip("#")
            r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
            return f"rgba({r},{g},{b},{a})"
        fill_col = hex_to_rgba(spark_col)
        fig = go.Figure(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=spark_col, width=1.5),
            fill="tozeroy",
            fillcolor=fill_col,
        ))
        fig.update_layout(
            margin=dict(t=2, b=2, l=2, r=2),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            showlegend=False, height=36, width=90,
        )
        return html.Td(
            dcc.Graph(figure=fig, config={"displayModeBar": False, "staticPlot": True},
                      style={"height": "36px", "width": "90px"}),
            style={"padding": "0 4px", "verticalAlign": "middle"},
        )

    # ── Helper: celda de delta con anomalía ──────────────────────────────────
    def delta_cell(pct, direction, threshold):
        if pct is None:
            return html.Td("—", style={"color": C["border"], "fontSize": "0.65rem"})
        arr   = "↑" if pct >= 0 else "↓"
        is_anomaly = False
        bg_color   = "transparent"
        if direction == "down_bad" and pct <= -threshold:
            is_anomaly = True
            bg_color   = f"{C['pink']}26"   # ~15% opacity
        elif direction == "up_bad" and pct >= threshold:
            is_anomaly = True
            bg_color   = f"{C['pink']}26"
        elif direction == "down_bad" and pct >= threshold:
            bg_color   = f"{C['green']}26"
        elif direction == "up_bad" and pct <= -threshold:
            bg_color   = f"{C['green']}26"

        arrow_color = C["green"] if pct >= 0 else C["pink"]
        return html.Td(
            f"{arr}({abs(pct):.1f}%)",
            style={
                "color": arrow_color,
                "fontSize": "0.65rem",
                "whiteSpace": "nowrap",
                "background": bg_color,
                "borderRadius": "2px",
                "fontWeight": "700" if is_anomaly else "400",
            },
        )

    # ── Construir cabecera ───────────────────────────────────────────────────
    th = [html.Th("INDICADOR", style={"textAlign": "left", "minWidth": "130px"})]
    for i, y in enumerate(years):
        th.append(html.Th(y, style={"textAlign": "right"}))
        if i < n_years - 1:
            th.append(html.Th("Δ", style={"color": C["muted"], "fontSize": "0.60rem",
                                           "textAlign": "center", "padding": "0 2px"}))
    th.append(html.Th("CAGR", style={"color": C["muted"], "textAlign": "right"}))
    th.append(html.Th("", style={"width": "90px"}))  # sparkline header

    # ── Construir filas por sección ──────────────────────────────────────────
    all_rows = []
    for sec_idx, (section_name, metrics) in enumerate(sections):
        colspan = 1 + n_years + (n_years - 1) + 2  # label + años + deltas + cagr + spark
        # Fila espaciadora vacía antes de cada sección (excepto la primera)
        if sec_idx > 0:
            all_rows.append(html.Tr([
                html.Td("", colSpan=colspan, className="cat-spacer"),
            ]))
        # Separador de sección
        all_rows.append(html.Tr([
            html.Td(section_name, colSpan=colspan, className="cat-row"),
        ]))

        for label, hk, vk, unit, direction, threshold in metrics:
            row_data = {str(e["year"]): e.get(vk)
                        for e in hist.get(hk, []) if e.get(vk) is not None}
            vals = [row_data.get(y) for y in years]
            tds  = [html.Td(label, style={
                "color": C["text"], "whiteSpace": "nowrap",
                "paddingLeft": "22px",
            })]

            for i, y in enumerate(years):
                v = row_data.get(y)
                if v is None:
                    tds.append(html.Td("—", style={"color": C["border"], "textAlign": "right"}))
                elif unit == "%":
                    tds.append(html.Td(f"{v:.2f}%", style={"textAlign": "right"}))
                elif unit == "x":
                    tds.append(html.Td(f"{v:.2f}x", style={"textAlign": "right"}))
                else:
                    tds.append(html.Td(fmt(v), style={"textAlign": "right"}))

                if i < n_years - 1:
                    v_next = row_data.get(years[i + 1])
                    if v is not None and v_next is not None and v != 0:
                        pct = ((v_next - v) / abs(v)) * 100
                    else:
                        pct = None
                    tds.append(delta_cell(pct, direction, threshold))

            # CAGR
            cagr = calc_cagr(vals)
            if cagr is not None:
                cagr_color = C["green"] if cagr >= 0 else C["pink"]
                tds.append(html.Td(
                    f"{'+'  if cagr >= 0 else ''}{cagr:.1f}%",
                    style={"color": cagr_color, "fontWeight": "600",
                           "textAlign": "right", "whiteSpace": "nowrap"},
                ))
            else:
                tds.append(html.Td("—", style={"color": C["border"], "textAlign": "right"}))

            # Sparkline
            tds.append(make_sparkline(vals, unit))
            all_rows.append(html.Tr(tds))

    table = html.Div(
        html.Table([
            html.Thead(html.Tr(th)),
            html.Tbody(all_rows),
        ], className="fin-table"),
        style={"overflowX": "auto"},
    )

    # ── Dropdown + gráfico interactivo ───────────────────────────────────────
    flat_series = []
    for _, metrics in sections:
        for label, hk, vk, unit, _, _ in metrics:
            flat_series.append((label, hk, vk, unit))

    chart_area = html.Div([
        html.Div(style={"height": "14px"}),
        dcc.Dropdown(
            id="series-hist-select",
            options=[{"label": s[0], "value": s[0]} for s in flat_series],
            value=flat_series[0][0],
            clearable=False,
            style={
                "background": C["panel"], "color": C["bright"],
                "border": f"1px solid {C['border']}",
                "fontFamily": "JetBrains Mono", "fontSize": "0.8rem",
                "width": "260px", "marginBottom": "8px",
            },
        ),
        dcc.Graph(id="series-hist-chart", config={"displayModeBar": False},
                  figure=go.Figure().update_layout(
                      paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                  ),
                  style={"height": "280px"}),
        dcc.Store(id="series-hist-data", data={
            "fin_series": [[s[0], s[1], s[2], s[3]] for s in flat_series],
            "hist": {k: v for k, v in hist.items()
                     if isinstance(v, list) and len(v) < 500},
            "col": col,
        }),
    ])

    return html.Div([currency_note, table, chart_area])




@app.callback(
    Output("series-hist-chart", "figure"),
    Input("series-hist-select", "value"),
    Input("series-hist-data",   "data"),   # trigger al montar
)
def update_series_chart(selected, store):
    if not selected or not store:
        return go.Figure().update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fin_series = store["fin_series"]
    hist       = store["hist"]
    col        = store["col"]
    entry = next((s for s in fin_series if s[0] == selected), None)
    if not entry:
        return go.Figure()
    _, hk, vk, unit = entry
    series = hist.get(hk, [])
    valid  = [(str(e.get("year", "")), e.get(vk))
              for e in series if e.get(vk) is not None]
    if not valid:
        return go.Figure()
    xs, ys = zip(*valid)
    fig = go.Figure(go.Bar(
        x=xs, y=list(ys), marker_color=col, marker_line_width=0, name=selected,
    ))
    fig.update_layout(
        height=280, margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=12),
        xaxis=dict(showgrid=False), showlegend=False,
        yaxis=dict(showgrid=True, gridcolor=C["border"], zeroline=True,
                   zerolinecolor=C["border"]),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Crecimiento YoY
# ─────────────────────────────────────────────────────────────────────────────
def render_tab_yoy(grw, prof, liq, col):
    yoy_series = [
        ("Revenue YoY",    grw.get("revenue_yoy_growth",    []), "revenue_growth_pct"),
        ("Net Income YoY", grw.get("net_income_yoy_growth", []), "net_income_growth_pct"),
        ("EPS YoY",        grw.get("eps_yoy_growth",        []), "eps_growth_pct"),
        ("FCF YoY",        grw.get("fcf_yoy_growth",        []), "fcf_growth_pct"),
    ]
    yoy_margin = [
        ("Gross Margin",   prof.get("gross_margin_history",      []), "gross_margin_pct"),
        ("Op. Margin",     prof.get("operating_margin_history",  []), "operating_margin_pct"),
        ("Net Margin",     prof.get("net_profit_margin_history", []), "net_profit_margin_pct"),
        ("Current Ratio",  liq.get("current_ratio_history",     []), "current_ratio"),
    ]

    all_years = set()
    for _, series, key in yoy_series + yoy_margin:
        for e in series:
            if e.get(key) is not None:
                all_years.add(str(e.get("year", "")))
    years = sorted(all_years)

    if not years:
        return html.Div("Sin datos de crecimiento", style={"color": C["dim"], "padding": "20px"})

    th = [html.Th("INDICADOR", style={"textAlign": "left"})] + [html.Th(y) for y in years]

    def make_rows(series_list, is_pct=True):
        rows = []
        for label, series, key in series_list:
            by_year = {str(e["year"]): e.get(key) for e in series}
            tds = [html.Td(label)]
            for y in years:
                v = by_year.get(y)
                if v is None:
                    tds.append(html.Td("—", style={"color": C["border"]}))
                elif is_pct:
                    sign  = "+" if v > 0 else ""
                    color = C["green"] if v >= 0 else C["pink"]
                    tds.append(html.Td(f"{sign}{v:.1f}%", style={"color": color}))
                else:
                    suffix = "%" if "margin" in key.lower() else "x"
                    tds.append(html.Td(f"{v:.2f}{suffix}"))
            rows.append(html.Tr(tds))
        return rows

    cat_row_style = {"fontSize": "0.62rem", "color": C["muted"],
                     "letterSpacing": "0.1em", "paddingTop": "12px"}

    all_rows = (
        [html.Tr([html.Td("CRECIMIENTO YoY", style=cat_row_style)]
                 + [html.Td("") for _ in years], className="cat-row")]
        + make_rows(yoy_series, is_pct=True)
        + [html.Tr([html.Td("MÁRGENES Y LIQUIDEZ", style=cat_row_style)]
                   + [html.Td("") for _ in years], className="cat-row")]
        + make_rows(yoy_margin, is_pct=False)
    )

    table = html.Div(
        html.Table([html.Thead(html.Tr(th)), html.Tbody(all_rows)],
                   className="fin-table"),
        style={"overflowX": "auto"},
    )

    # Gráfico YoY
    chart_area = html.Div([
        html.Div(style={"height": "14px"}),
        dcc.Dropdown(
            id="yoy-select",
            options=[{"label": s[0], "value": s[0]} for s in yoy_series],
            value=yoy_series[0][0],
            clearable=False,
            style={
                "background": C["panel"], "color": C["bright"],
                "border": f"1px solid {C['border']}",
                "fontFamily": "JetBrains Mono", "fontSize": "0.8rem",
                "width": "240px", "marginBottom": "8px",
            },
        ),
        dcc.Graph(id="yoy-chart", config={"displayModeBar": False},
                  figure=go.Figure().update_layout(
                      paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                  ),
                  style={"height": "280px"}),
        dcc.Store(id="yoy-data", data={
            "yoy_series": [[s[0], s[1], s[2]] for s in yoy_series],
        }),
    ])

    return html.Div([table, chart_area])


@app.callback(
    Output("yoy-chart", "figure"),
    Input("yoy-select", "value"),
    Input("yoy-data",   "data"),   # trigger al montar
)
def update_yoy_chart(selected, store):
    if not selected or not store:
        return go.Figure().update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    yoy_series = store["yoy_series"]
    entry = next((s for s in yoy_series if s[0] == selected), None)
    if not entry:
        return go.Figure()
    _, series, key = entry
    valid = [(str(e.get("year", "")), e.get(key)) for e in series if e.get(key) is not None]
    if not valid:
        return go.Figure()
    xs, ys = zip(*valid)
    ys = list(ys)
    colors = [C["green"] if v >= 0 else C["pink"] for v in ys]
    fig = go.Figure(go.Bar(
        x=xs, y=ys, marker_color=colors, marker_line_width=0,
        text=[f"+{v:.1f}%" if v >= 0 else f"{v:.1f}%" for v in ys],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=12, color=C["text"]),
    ))
    fig.update_layout(
        height=280, margin=dict(t=10, b=30, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=12),
        xaxis=dict(showgrid=False), showlegend=False,
        yaxis=dict(showgrid=True, gridcolor=C["border"], zeroline=True,
                   zerolinecolor=C["muted"]),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de tarjeta (reutilizables en DCF y WACC)
# ─────────────────────────────────────────────────────────────────────────────
def metric_card(title, value, subtitle=None, color=None, border_color=None):
    bc = border_color or color or C["border"]
    return html.Div([
        html.Div(title, style={
            "fontSize": "0.68rem", "color": C["muted"],
            "letterSpacing": "0.1em", "textTransform": "uppercase", "marginBottom": "8px",
        }),
        html.Div(value, style={
            "fontSize": "1.9rem", "fontWeight": "700",
            "color": color or C["bright"], "lineHeight": "1",
        }),
        html.Div(subtitle, style={
            "fontSize": "0.75rem", "color": C["dim"], "marginTop": "6px",
        }) if subtitle else html.Div(),
    ], style={
        "border": f"1px solid {bc}33",
        "borderTop": f"3px solid {bc}",
        "padding": "16px 18px",
        "borderRadius": "3px",
        "background": f"{bc}06",
        "flex": "1", "minWidth": "160px",
    })


def section_hdr_div(text):
    return html.Div(text, style={
        "fontSize": "0.68rem", "color": C["muted"],
        "letterSpacing": "0.12em", "textTransform": "uppercase",
        "padding": "14px 0 8px 0",
        "borderBottom": f"1px solid {C['border']}",
        "marginBottom": "12px",
    })


def info_note(text, color=None):
    col = color or C["dim"]
    return html.Div(text, style={
        "fontSize": "0.80rem", "color": col,
        "borderLeft": f"3px solid {col}",
        "padding": "10px 14px",
        "background": f"{col}0D",
        "marginBottom": "14px",
        "lineHeight": "1.6",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Tab: DCF
# ─────────────────────────────────────────────────────────────────────────────
def render_tab_dcf(raw, mets, cur, summ):
    # ── Detectar estrategia preliminar ────────────────────────────────────
    def _safe(v):
        return v if isinstance(v, (int, float)) else None

    fcf_ttm  = _safe(cur.get("free_cash_flow_ttm"))
    rev_ttm  = _safe(cur.get("revenue_ttm"))
    fcf_m    = (fcf_ttm / rev_ttm * 100) if fcf_ttm and rev_ttm else None
    fcf_cagr = _safe(summ.get("fcf_cagr_pct"))
    rev_cagr = _safe(summ.get("revenue_cagr_pct"))
    strat_pre = ("recovery" if fcf_m and fcf_m < 0
                 else ("hypergrowth"
                       if max((fcf_cagr or 0), (rev_cagr or 0)) > 30
                       else "mature"))

    wacc_default = float(round(_safe(raw.get("wacc", {}).get("wacc")) or 10.0, 1))

    roic_default = 25.0
    if strat_pre == "hypergrowth":
        try:
            roic_default = float(round(_crn(raw.get("historical_data", {})) or 25.0, 1))
        except Exception as e:
            print(f"[render_tab_dcf] _calc_roic_norm error: {e}")

    def slider_wrap(label_text, slider_el, val):
        return html.Div([
            html.Div([
                html.Span(label_text, style={
                    "fontSize": "0.65rem", "color": C["muted"], "letterSpacing": "0.08em",
                }),
                html.Span(f"{val}", style={
                    "fontSize": "0.75rem", "color": C["blue"],
                    "fontWeight": "600", "marginLeft": "10px",
                }),
            ], style={"marginBottom": "6px"}),
            slider_el,
        ], style={"flex": "1", "minWidth": "180px"})

    return html.Div([
        # Sliders
        html.Div([
            slider_wrap("WACC base (%)",
                dcc.Slider(id="dcf-wacc", min=4.0, max=20.0, step=0.5,
                           value=wacc_default,
                           marks={v: {"label": f"{v:.0f}", "style": {"color": C["muted"], "fontSize": "0.60rem"}}
                                  for v in [4, 8, 12, 16, 20]},
                           tooltip=None),
                wacc_default),
            slider_wrap("Terminal Growth (%)",
                dcc.Slider(id="dcf-tg", min=0.5, max=5.0, step=0.25,
                           value=2.0,
                           marks={v: {"label": f"{v:.1f}", "style": {"color": C["muted"], "fontSize": "0.60rem"}}
                                  for v in [0.5, 1.5, 2.5, 3.5, 5.0]},
                           tooltip=None),
                2.0),
            slider_wrap("Años de proyección",
                dcc.Slider(id="dcf-years", min=5, max=15, step=1,
                           value=10,
                           marks={v: {"label": str(v), "style": {"color": C["muted"], "fontSize": "0.60rem"}}
                                  for v in [5, 7, 10, 12, 15]},
                           tooltip=None),
                10),
        ] + ([
            slider_wrap(f"ROIC norm. (%) · med: {roic_default:.1f}%",
                dcc.Slider(id="dcf-roic", min=5.0, max=100.0, step=1.0,
                           value=roic_default,
                           marks={v: {"label": str(v), "style": {"color": C["muted"], "fontSize": "0.60rem"}}
                                  for v in [5, 25, 50, 75, 100]},
                           tooltip=None),
                roic_default),
        ] if strat_pre == "hypergrowth" else [
            dcc.Input(id="dcf-roic", type="hidden", value=None),
        ]), style={
            "display": "flex", "gap": "24px", "flexWrap": "wrap",
            "marginBottom": "24px",
            "background": C["panel"],
            "border": f"1px solid {C['border']}",
            "borderRadius": "3px",
            "padding": "16px 20px",
        }),

        # Store con datos necesarios para el callback
        dcc.Store(id="dcf-raw-data", data={
            "strat_pre": strat_pre,
        }),

        # Resultado DCF — se llena via callback
        html.Div(id="dcf-result"),
    ])






@app.callback(
    Output("dcf-result", "children"),
    Input("dcf-wacc",        "value"),
    Input("dcf-tg",          "value"),
    Input("dcf-years",       "value"),
    Input("dcf-roic",        "value"),
    Input("dcf-raw-data",    "data"),
    State("store-results",   "data"),
    State("detail-tk",       "data"),
)
def update_dcf(wacc_input, terminal_g, proj_years, roic_input, _trigger, results, tk):
    results = _results_cache
    if not results or not tk or tk not in results:
        return html.Div()

    raw  = results[tk]["raw"]
    mets = results[tk]["metrics"]
    cur  = raw.get("current_data", {})

    try:
        dcf = run_dcf(raw, mets,
                      years=proj_years or 10,
                      terminal_g_pct=terminal_g or 2.0,
                      wacc_override=wacc_input,
                      roic_override=roic_input)
    except Exception as e:
        return html.Div(f"Error DCF: {e}", style={"color": C["pink"], "padding": "20px"})

    inp      = dcf["inputs"]
    strategy = dcf["strategy"]
    scens    = dcf["scenarios"]
    sens     = dcf["sensitivity"]
    impl_g   = dcf.get("implied_growth_pct")
    mos      = dcf.get("margin_of_safety_pct")
    price_now = inp.get("price")
    country_risk_note = dcf.get("country_risk_note")
    pfcf_sanity       = dcf.get("pfcf_sanity", {})

    strat_labels = {
        "mature":      ("MODELO DE MADUREZ",                           C["blue"]),
        "hypergrowth": ("MODELO DE HIPERCRECIMIENTO  (3 fases · ROIC × RR)", C["purple"]),
        "recovery":    ("MODELO DE RECUPERACIÓN",                      C["orange"]),
    }
    s_label, s_color = strat_labels.get(strategy, (strategy, C["dim"]))
    s_reason = dcf.get("strategy_reason", "")

    # ── FX note ────────────────────────────────────────────────────────────
    fx_data      = dcf.get("fx", {})
    fx_currency  = fx_data.get("currency", "USD")
    fx_rate      = fx_data.get("fx_rate")
    fx_supported = fx_data.get("fx_supported", True)
    cw           = dcf.get("currency_warning")

    fx_note = html.Div()
    if fx_currency != "USD" and fx_supported and fx_rate:
        fx_note = info_note(
            f"// Estados financieros en {fx_currency}  ·  "
            f"1 {fx_currency} = {fx_rate:.5f} USD  ·  FCF y Revenue normalizados en USD",
            color=C["muted"],
        )
    elif cw:
        fx_note = info_note(f"⚠ DIVISA NO SOPORTADA  ·  {cw}", color=C["orange"])

    if cw and not fx_supported:
        return html.Div([
            html.Div([
                html.Span(s_label, style={"color": s_color, "fontWeight": "700",
                                          "fontSize": "0.85rem", "letterSpacing": "0.08em"}),
                html.Span(f"  //  {s_reason}", style={"color": f"{s_color}99", "fontSize": "0.78rem"}),
            ], style={"borderLeft": f"3px solid {s_color}", "paddingLeft": "12px", "marginBottom": "14px"}),
            fx_note,
            html.Div("El DCF no está disponible para este ticker.",
                     style={"color": C["muted"], "padding": "40px", "textAlign": "center"}),
        ])

    # ── Tarjetas de escenarios ──────────────────────────────────────────────
    scenario_defs = [
        ("bear", "BEAR", C["pink"],  "WACC +2%"),
        ("base", "BASE", C["green"], "WACC base"),
        ("bull", "BULL", C["blue"],  "WACC -1%"),
    ]

    scenario_cards = []
    for key, label, color, wacc_note in scenario_defs:
        s = scens.get(key, {})
        val = s.get("equity_value_per_share")
        updown = ((val - price_now) / price_now * 100
                  if val and price_now and price_now > 0 else None)
        sign     = "+" if (updown or 0) >= 0 else ""
        ud_color = C["green"] if (updown or 0) >= 0 else C["pink"]
        ud_str   = f"{sign}{updown:.1f}%" if updown is not None else "—"

        # Detalles según estrategia
        if strategy == "hypergrowth" and s.get("growth_rates"):
            rates_all = s["growth_rates"]
            detail_rows = [
                ("ROIC norm.",    fmt(s.get("roic_norm_pct"), suffix="%")),
                ("Reinv. Rate",   fmt(s.get("reinvestment_rate"), suffix="%")),
                ("g fase 1",      f"{rates_all[0]:.1f}%"),
                ("g terminal",    f"{rates_all[-1]:.1f}%"),
            ]
        else:
            detail_rows = [
                ("Crecimiento", fmt(s.get("growth_rate_pct"), suffix="%")),
            ]
        detail_rows += [
            ("WACC usado",  fmt(s.get("wacc_pct"), suffix="%")),
            ("EV total",    fmt(s.get("enterprise_value"))),
            ("PV FCFs",     fmt(s.get("total_pv_fcf"))),
            ("PV Terminal", fmt(s.get("pv_terminal"))),
        ]

        scenario_cards.append(html.Div([
            html.Div(f"{label} — {wacc_note}", style={
                "fontSize": "0.80rem", "color": color,
                "letterSpacing": "0.12em", "fontWeight": "700", "marginBottom": "10px",
            }),
            html.Div(fmt(val, prefix="$"), style={
                "fontSize": "2.2rem", "fontWeight": "700",
                "color": C["bright"], "lineHeight": "1",
            }),
            html.Div(f"vs. precio actual {ud_str}", style={
                "fontSize": "0.88rem", "color": ud_color,
                "fontWeight": "600", "marginTop": "6px",
            }),
            html.Div([
                html.Div([
                    html.Span(k + ":  ", style={"color": C["dim"]}),
                    html.Span(v, style={"color": C["text"]}),
                ], style={"fontSize": "0.78rem", "lineHeight": "1.9"})
                for k, v in detail_rows
            ], style={"marginTop": "14px"}),
        ], style={
            "border": f"1px solid {color}33",
            "borderTop": f"3px solid {color}",
            "padding": "16px 18px",
            "borderRadius": "3px",
            "background": f"{color}06",
            "flex": "1", "minWidth": "200px",
        }))

    # Precio actual + MoS
    if price_now:
        mos_color = C["green"] if (mos or 0) > 0 else C["pink"]
        mos_str   = (f"  ·  Margen de seguridad (base): "
                     f"{'+'  if (mos or 0) > 0 else ''}{mos:.1f}%"
                     if mos is not None else "")
        # P/FCF implícito vs mercado
        pfcf_mkt  = pfcf_sanity.get("pfcf_market")
        pfcf_dcf  = pfcf_sanity.get("pfcf_dcf_implied")
        pfcf_str  = (f"  ·  P/FCF mercado: {pfcf_mkt:.0f}x  →  DCF implica: {pfcf_dcf:.0f}x"
                     if pfcf_mkt and pfcf_dcf else "")
        price_line = html.Div([
            html.Div(
                f"Precio actual: ${price_now:.2f}{mos_str}",
                style={"fontSize": "0.82rem", "color": C["muted"],
                       "margin": "6px 0 4px 2px"},
            ),
            html.Div(pfcf_str,
                style={"fontSize": "0.78rem", "color": C["dim"],
                       "margin": "0 0 20px 2px"},
            ) if pfcf_str else html.Div(style={"marginBottom": "20px"}),
        ])
    else:
        price_line = html.Div()

    # ── Banners de advertencia ────────────────────────────────────────────
    # Nota de riesgo país (naranja, informativa)
    country_banner = html.Div()
    if country_risk_note:
        country_banner = html.Div([
            html.Span("⚑  PRIMA DE RIESGO PAÍS  ·  ", style={
                "color": C["orange"], "fontWeight": "700", "fontSize": "0.72rem",
            }),
            html.Span(country_risk_note, style={
                "color": C["text"], "fontSize": "0.72rem",
            }),
        ], style={
            "background": f"{C['orange']}12",
            "border":     f"1px solid {C['orange']}44",
            "borderLeft": f"3px solid {C['orange']}",
            "borderRadius": "3px",
            "padding":    "8px 12px",
            "marginBottom": "12px",
        })

    # Nota de P/FCF implícito elevado (rosa, advertencia)
    pfcf_banner = html.Div()
    pfcf_warn_msg = pfcf_sanity.get("warning")
    if pfcf_warn_msg:
        pfcf_banner = html.Div([
            html.Span("⚠  P/FCF IMPLÍCITO  ·  ", style={
                "color": C["pink"], "fontWeight": "700", "fontSize": "0.72rem",
            }),
            html.Span(pfcf_warn_msg, style={
                "color": C["text"], "fontSize": "0.72rem",
            }),
        ], style={
            "background": f"{C['pink']}10",
            "border":     f"1px solid {C['pink']}44",
            "borderLeft": f"3px solid {C['pink']}",
            "borderRadius": "3px",
            "padding":    "8px 12px",
            "marginBottom": "12px",
        })

    # ── Gráfico perfil crecimiento (solo hypergrowth) ────────────────────
    growth_chart = html.Div()
    if strategy == "hypergrowth":
        fig_g = go.Figure()
        phase_colors = {"bear": C["pink"], "base": C["green"], "bull": C["blue"]}
        for sk in ["bear", "base", "bull"]:
            rates = scens.get(sk, {}).get("growth_rates", [])
            if rates:
                fig_g.add_trace(go.Scatter(
                    x=[str(i) for i in range(1, len(rates) + 1)],
                    y=rates, mode="lines+markers", name=sk.upper(),
                    line=dict(color=phase_colors[sk], width=2,
                              dash="dot" if sk == "bear" else "solid"),
                    marker=dict(size=5),
                ))
        fig_g.add_hline(y=terminal_g or 2.0, line_dash="dash", line_color=C["muted"])
        fig_g.update_layout(
            height=220, margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="JetBrains Mono", color=C["dim"], size=11),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(showgrid=False, title="Año"),
            yaxis=dict(showgrid=True, gridcolor=C["border"],
                       zeroline=False, ticksuffix="%"),
        )
        growth_chart = html.Div([
            section_hdr_div("PERFIL DE CRECIMIENTO POR FASE"),
            dcc.Graph(figure=fig_g, config={"displayModeBar": False}),
        ])

    # ── FCF proyectado ────────────────────────────────────────────────────
    fig_fcf = go.Figure()
    proj_colors = {"bear": C["pink"], "base": C["green"], "bull": C["blue"]}
    for sk in ["bear", "base", "bull"]:
        fcfs = scens.get(sk, {}).get("projected_fcfs", [])
        if fcfs:
            fig_fcf.add_trace(go.Scatter(
                x=[str(i) for i in range(1, len(fcfs) + 1)],
                y=[v / 1e9 for v in fcfs], mode="lines+markers", name=sk.upper(),
                line=dict(color=proj_colors[sk], width=2,
                          dash="dot" if sk == "bear" else "solid"),
                marker=dict(size=5),
            ))
    fig_fcf.update_layout(
        height=260, hovermode="x unified", margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, title="Año"),
        yaxis=dict(showgrid=True, gridcolor=C["border"],
                   zeroline=True, zerolinecolor=C["muted"], title="FCF (B USD)"),
    )

    # ── Sensibilidad ─────────────────────────────────────────────────────
    w_range = sens.get("wacc_range",   [])
    g_range = sens.get("growth_range", [])
    matrix  = sens.get("matrix",       [])
    g_label = sens.get("growth_label", "Crecim. (%)")
    base_g_ref = (inp.get("roic_norm_pct") if strategy == "hypergrowth"
                  else inp.get("ref_growth_pct", 0))

    sens_rows = []
    if matrix:
        th_sens = [html.Th("WACC / " + g_label, style={"textAlign": "left"})]
        th_sens += [html.Th(f"{g:.1f}%") for g in g_range]

        for i, row in enumerate(matrix):
            w_val = w_range[i] if i < len(w_range) else 0
            is_base_w = abs(w_val - (inp.get("wacc_base_pct") or wacc_input or 10)) < 0.6
            tds = [html.Td(f"{w_val:.1f}%", style={"color": C["dim"]})]
            for j, cell_val in enumerate(row):
                ud = ((cell_val - price_now) / price_now * 100
                      if price_now and price_now > 0 else None)
                cell_color = (C["green"] if (ud or 0) > 5
                              else C["pink"] if (ud or 0) < -5
                              else C["text"])
                is_base_g  = j < len(g_range) and abs(g_range[j] - (base_g_ref or 0)) < 2.0
                bold = {"fontWeight": "700"} if (is_base_w and is_base_g) else {}
                tds.append(html.Td(f"${cell_val:.0f}",
                                   style={"color": cell_color, **bold}))
            row_bg = {"background": C["panel"]} if is_base_w else {}
            sens_rows.append(html.Tr(tds, style=row_bg))

        sens_table = html.Div([
            section_hdr_div(f"MATRIZ DE SENSIBILIDAD  ·  eje X = {g_label}"),
            html.Div(
                html.Table([
                    html.Thead(html.Tr(th_sens)),
                    html.Tbody(sens_rows),
                ], className="fin-table"),
                style={"overflowX": "auto"},
            ),
            html.Div(
                "Verde: intrínseco > actual +5%  ·  Rojo: intrínseco < actual -5%  ·  "
                "Fila resaltada = WACC base  ·  Negrita = escenario base",
                style={"fontSize": "0.68rem", "color": C["muted"], "marginTop": "8px"},
            ),
        ])
    else:
        sens_table = html.Div()

    # ── Crecimiento implícito ────────────────────────────────────────────
    impl_msg, impl_color = "", C["blue"]
    if impl_g is not None:
        ref_cagr = inp.get("rev_cagr_pct") or inp.get("fcf_cagr_pct")
        if impl_g < -5:
            impl_msg = (f"La tasa implícita de {impl_g:.1f}%/año indica que al precio actual, "
                        f"el mercado descuenta una contracción sostenida del FCF.")
            impl_color = C["pink"]
        elif strategy == "hypergrowth":
            g_base_f1 = scens.get("base", {}).get("growth_rate_pct")
            if g_base_f1:
                diff = impl_g - g_base_f1
                impl_msg = (f"El precio descuenta {impl_g:.1f}% sostenido. "
                            f"Modelo base fase 1: {g_base_f1:.1f}%. "
                            f"Brecha: {'+'  if diff > 0 else ''}{diff:.1f}pp.")
                impl_color = C["orange"] if diff > 0 else C["green"]
        elif ref_cagr:
            diff = impl_g - ref_cagr
            if diff > 5:
                impl_msg = f"Mercado descuenta {impl_g:.1f}% — {diff:.1f}pp sobre CAGR histórico. Expectativas elevadas."
                impl_color = C["orange"]
            elif diff < -5:
                impl_msg = f"Mercado descuenta {impl_g:.1f}% — {abs(diff):.1f}pp bajo CAGR histórico. Posible pesimismo."
                impl_color = C["green"]
            else:
                impl_msg = f"Crecimiento implícito ({impl_g:.1f}%) alineado con CAGR histórico ({ref_cagr:.1f}%)."
                impl_color = C["blue"]

    rates_dict = {
        "Implícita": impl_g,
        "FCF CAGR":  inp.get("fcf_cagr_pct"),
        "Rev. CAGR": inp.get("rev_cagr_pct"),
        "Terminal G": terminal_g,
    }
    rates_dict = {k: v for k, v in rates_dict.items() if v is not None}
    fig_rates = go.Figure(go.Bar(
        x=list(rates_dict.keys()), y=list(rates_dict.values()),
        marker_color=[C["orange"] if k == "Implícita" else C["green"] if k == "Terminal G"
                      else C["blue"] for k in rates_dict],
        marker_line_width=0,
        text=[f"{v:.1f}%" for v in rates_dict.values()],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=12, color=C["text"]),
    ))
    fig_rates.update_layout(
        height=220, margin=dict(t=20, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=11),
        xaxis=dict(showgrid=False), showlegend=False,
        yaxis=dict(showgrid=True, gridcolor=C["border"],
                   zeroline=True, zerolinecolor=C["muted"]),
    )

    # ── Inputs del modelo (colapsable) ───────────────────────────────────
    inp_rows1 = [
        ("FCF Normalizado",   fmt(inp.get("fcf_normalized"))),
        ("FCF Margin norm.",  fmt(inp.get("fcf_margin_norm_pct"), suffix="%")),
        ("FCF Margin TTM",    fmt(inp.get("fcf_margin_ttm_pct"),  suffix="%")),
        ("FCF neg. / 5 años", str(inp.get("fcf_neg_count", 0))),
    ]
    inp_rows2 = [
        ("Revenue TTM",       fmt(inp.get("revenue_ttm"))),
        ("WACC Base (%)",     fmt(inp.get("wacc_base_pct"), suffix="%")),
    ]
    # Mostrar prima de riesgo país si fue aplicada
    if inp.get("country_risk_premium_pct"):
        inp_rows2 += [
            ("  └ WACC s/ prima",  fmt(inp.get("wacc_before_country_risk"), suffix="%")),
            ("  └ Prima país",     fmt(inp.get("country_risk_premium_pct"), suffix="%")),
        ]
    inp_rows2 += [
        ("Terminal Growth",   fmt(inp.get("terminal_g_pct"), suffix="%")),
        ("Horizonte",         f"{inp.get('projection_years', 10)} años"),
    ]
    inp_rows3 = [
        ("FCF CAGR hist.",    fmt(inp.get("fcf_cagr_pct"), suffix="%")),
        ("Rev. CAGR hist.",   fmt(inp.get("rev_cagr_pct"), suffix="%")),
    ]
    if strategy == "hypergrowth":
        inp_rows3 += [
            ("ROIC norm. (calc.)", fmt(inp.get("roic_norm_calc_pct"), suffix="%")),
            ("ROIC usado",         fmt(inp.get("roic_norm_pct"),      suffix="%")),
            ("Sales-to-Capital",   fmt(inp.get("s2c"), suffix="x")),
        ]
    else:
        inp_rows3 += [("Crecim. ref.", fmt(inp.get("ref_growth_pct"), suffix="%"))]

    def inp_col(rows):
        return html.Div([
            html.Div([
                html.Span(k + ": ", style={"color": C["dim"], "fontSize": "0.78rem"}),
                html.Span(v, style={"color": C["bright"], "fontWeight": "600", "fontSize": "0.80rem"}),
            ], style={"padding": "3px 0", "borderBottom": f"1px solid {C['border']}22"})
            for k, v in rows
        ], style={"flex": "1", "minWidth": "200px"})

    inputs_block = html.Details([
        html.Summary("Inputs del modelo", style={
            "fontSize": "0.75rem", "color": C["dim"],
            "cursor": "pointer", "letterSpacing": "0.06em",
            "padding": "6px 0", "marginBottom": "8px",
        }),
        html.Div([inp_col(inp_rows1), inp_col(inp_rows2), inp_col(inp_rows3)],
                 style={"display": "flex", "gap": "24px", "flexWrap": "wrap",
                        "padding": "12px 0"}),
    ], style={"marginBottom": "16px"})

    return html.Div([
        # Estrategia banner
        html.Div([
            html.Span(s_label, style={"color": s_color, "fontWeight": "700",
                                      "fontSize": "0.85rem", "letterSpacing": "0.08em"}),
            html.Span(f"  //  {s_reason}",
                      style={"color": f"{s_color}99", "fontSize": "0.78rem"}),
        ], style={"borderLeft": f"3px solid {s_color}", "paddingLeft": "12px",
                  "marginBottom": "14px"}),
        fx_note,
        country_banner,
        pfcf_banner,
        inputs_block,

        # Escenarios
        section_hdr_div("ESCENARIOS DE VALUACIÓN"),
        html.Div(scenario_cards, style={"display": "flex", "gap": "14px", "flexWrap": "wrap"}),
        price_line,

        # Gráficos
        growth_chart,
        section_hdr_div("FCF PROYECTADO POR ESCENARIO"),
        dcc.Graph(figure=fig_fcf, config={"displayModeBar": False},
                  style={"height": "260px"}),

        # Sensibilidad
        sens_table,

        # Crecimiento implícito
        section_hdr_div("CRECIMIENTO IMPLÍCITO EN EL PRECIO"),
        html.Div([
            kpi_block("Tasa implícita",  fmt(impl_g, suffix="%") if impl_g is not None else "—",
                      color=C["green"] if (impl_g or 0) >= 0 else C["pink"]),
            kpi_block("FCF CAGR hist.", fmt(inp.get("fcf_cagr_pct"), suffix="%")),
            kpi_block("Rev. CAGR hist.", fmt(inp.get("rev_cagr_pct"), suffix="%")),
        ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "14px"}),
        info_note(impl_msg, color=impl_color) if impl_msg else html.Div(),
        dcc.Graph(figure=fig_rates, config={"displayModeBar": False},
                  style={"height": "220px"}),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Tab: WACC
# ─────────────────────────────────────────────────────────────────────────────
def render_tab_wacc(raw, mets, comp=None):
    comp     = comp or {}
    sector   = comp.get("sector", "")
    industry = comp.get("industry", "")
    _FINANCIAL_SECTORS    = {"Financial Services", "Financials"}
    _FINANCIAL_INDUSTRIES = {
        "Banks - Regional", "Banks - Diversified", "Credit Services",
        "Insurance - Life", "Insurance - Property & Casualty",
        "Insurance - Diversified", "Insurance - Specialty", "Insurance Brokers",
        "Asset Management", "Capital Markets", "Mortgage Finance",
    }
    is_financial = sector in _FINANCIAL_SECTORS or industry in _FINANCIAL_INDUSTRIES

    wacc     = raw.get("wacc", {})
    wcomp    = wacc.get("components", {})
    roic_d   = mets.get("roic", {})
    wacc_val = wacc.get("wacc")
    roic_val = roic_d.get("roic_pct")

    # Etiqueta dinámica según tipo de empresa
    roic_label   = "ROE aj. Imp." if is_financial else "ROIC"
    roic_subtitle = (
        f"NI×(1−tax) / Equity — IC=Equity para sector financiero"
        if is_financial else
        f"Tasa impositiva estándar: {roic_d.get('tax_rate_pct', 25):.0f}%"
    )

    # ROIC vs WACC
    if roic_val is not None and wacc_val is not None:
        spread  = roic_val - wacc_val
        creates = spread > 0
        mc      = C["green"] if creates else C["pink"]
        verdict = "CREANDO VALOR" if creates else "DESTRUYENDO VALOR"
        verdict_sub = (
            f"{roic_label} supera al WACC por {abs(spread):.2f}pp — cada peso de equity genera retorno por encima del costo de capital."
            if creates else
            f"{roic_label} por debajo del WACC en {abs(spread):.2f}pp — el negocio no genera retornos suficientes para cubrir su costo de capital."
        )
        roic_wacc = html.Div([
            section_hdr_div(f"{roic_label} vs WACC — Creación de Valor"),
            html.Div([
                metric_card("WACC",                    f"{wacc_val:.2f}%",
                            "Costo de capital ponderado", C["blue"]),
                metric_card(roic_label,                f"{roic_val:.2f}%",
                            roic_subtitle, C["green"]),
                metric_card(f"SPREAD ({roic_label} − WACC)",
                            f"{'+'  if spread > 0 else ''}{spread:.2f}pp",
                            verdict, mc),
            ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginBottom": "14px"}),
            info_note(verdict_sub, color=mc),
        ])
    else:
        roic_wacc = html.Div(
            f"{roic_label} no disponible — re-analiza el ticker para recolectar EBIT y datos de balance.",
            style={"color": C["muted"], "fontSize": "0.80rem", "marginBottom": "20px"},
        )

    # Detalle WACC y ROIC
    def wacc_row(label, value):
        return html.Div([
            html.Span(label, style={"color": C["dim"], "fontSize": "0.80rem"}),
            html.Span(value, style={"color": C["bright"], "fontWeight": "600"}),
        ], style={"display": "flex", "justifyContent": "space-between",
                  "padding": "5px 0", "borderBottom": f"1px solid {C['border']}22"})

    wacc_detail = html.Div([
        html.Div([
            html.Div([
                section_label("WACC Calculado"),
                wacc_row("WACC (%)",          fmt(wacc.get("wacc"),                  suffix="%")),
                wacc_row("Beta",              fmt(wcomp.get("beta"),                 decimals=3)),
                wacc_row("Costo Equity (%)",  fmt(wcomp.get("cost_of_equity_pct"),   suffix="%")),
                wacc_row("Costo Deuda (%)",   fmt(wcomp.get("cost_of_debt_pct"),     suffix="%")),
            ], style={"flex": "1", "minWidth": "200px"}),
            html.Div([
                section_label("Ponderaciones"),
                wacc_row("Peso Equity (%)",   fmt(wcomp.get("weight_equity_pct"),    suffix="%")),
                wacc_row("Peso Deuda (%)",    fmt(wcomp.get("weight_debt_pct"),      suffix="%")),
                wacc_row("Tasa Impositiva",   fmt(wcomp.get("tax_rate_pct"),         suffix="%")),
                wacc_row("Risk-Free Rate",    fmt(wcomp.get("risk_free_rate_pct"),   suffix="%")),
            ], style={"flex": "1", "minWidth": "200px"}),
        ], style={"display": "flex", "gap": "32px", "flexWrap": "wrap", "marginBottom": "20px"}),

        # ROIC/ROE detalle colapsable
        html.Details([
            html.Summary(f"Detalle {roic_label}", style={
                "fontSize": "0.75rem", "color": C["dim"],
                "cursor": "pointer", "padding": "4px 0",
            }),
            html.Div([
                html.Div([
                    section_label("Cálculo"),
                    wacc_row("EBIT TTM",          fmt(raw.get("current_data", {}).get("ebit_ttm"))),
                    wacc_row("NOPAT (tax 25%)",   fmt(roic_d.get("nopat"))),
                ], style={"flex": "1"}),
                html.Div([
                    section_label("Capital"),
                    wacc_row("Capital Invertido" if not is_financial else "Equity (IC banco)",
                             fmt(roic_d.get("invested_capital"))),
                    wacc_row("Balance usado",     str(roic_d.get("ic_year_used", "—"))),
                ], style={"flex": "1"}),
            ], style={"display": "flex", "gap": "32px", "padding": "12px 0"}),
            *([info_note(
                "Sector financiero: el cash son depósitos de clientes, no caja libre. "
                "IC = Equity. ROIC ≈ ROE ajustado por impuestos.",
                color=C["blue"]
            )] if is_financial else []),
            *[html.Div(f"// {n}", style={"fontSize": "0.68rem", "color": C["muted"],
                                          "marginTop": "2px"})
              for n in roic_d.get("notes", [])],
        ], style={"marginBottom": "12px"}),

        # Notas WACC
        *[html.Div(f"// {n}", style={"fontSize": "0.68rem", "color": C["muted"],
                                      "marginTop": "2px"})
          for n in wacc.get("notes", [])],
    ])

    return html.Div([roic_wacc, wacc_detail])


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Z-Score
# ─────────────────────────────────────────────────────────────────────────────
def render_tab_zscore(mets):
    zs         = mets.get("zscore", {})
    zs_latest  = zs.get("latest")
    zs_history = zs.get("history", [])
    zs_model   = zs.get("model", "original")
    zs_thresh  = zs.get("thresholds", {"safe": 2.99, "distress": 1.81})

    model_label = "Z\'\' de Altman (1977)" if zs_model == "prime" else "Z de Altman (1968)"
    model_color = C["purple"] if zs_model == "prime" else C["blue"]

    # Banner modelo
    banner = html.Div([
        html.Span(model_label, style={
            "color": model_color, "fontWeight": "700",
            "fontSize": "0.85rem", "letterSpacing": "0.08em",
        }),
        html.Span(f"  //  {str(zs.get('notes',''))[:80]}", style={
            "color": f"{model_color}99", "fontSize": "0.78rem",
        }),
    ], style={
        "borderLeft": f"3px solid {model_color}",
        "paddingLeft": "12px", "marginBottom": "14px",
    })

    if not zs_latest:
        return html.Div([
            banner,
            html.Div("Sin datos suficientes para calcular el Z-score.",
                     style={"color": C["muted"], "textAlign": "center", "padding": "48px"}),
        ])

    z_val  = zs_latest["z_score"]
    z_zone = zs_latest["zone"]
    z_col  = C.get(zs_latest["color"], C["dim"])
    x4_raw = zs_latest.get("x4_raw", 0)
    capped = zs_latest.get("x4_capped", False)

    # KPIs
    kpis = html.Div([
        html.Div([
            html.Div("Z-SCORE ACTUAL", style={
                "fontSize": "0.65rem", "color": C["dim"],
                "letterSpacing": "0.1em", "marginBottom": "6px",
            }),
            html.Div(f"{z_val:.2f}", style={
                "fontSize": "2rem", "fontWeight": "700", "color": z_col, "lineHeight": "1",
            }),
            html.Div(z_zone, style={"fontSize": "0.78rem", "color": z_col, "marginTop": "4px"}),
        ], style={
            "background": C["panel"],
            "border": f"1px solid {z_col}44",
            "borderLeft": f"3px solid {z_col}",
            "borderRadius": "4px", "padding": "16px 20px",
            "minWidth": "130px",
        }),
        kpi_block("Zona segura (>)",   str(zs_thresh["safe"])),
        kpi_block("Zona distress (<)", str(zs_thresh["distress"])),
        kpi_block("X4 (Mkt/Deuda)",
                  f"{x4_raw:.1f}x{'  → cap 10x' if capped else ''}",
                  color=C["dim"] if capped else C["green"]),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "20px"})

    # Gráfico tendencia
    trend_chart = html.Div()
    if len(zs_history) > 1:
        years_z = [e["year"]    for e in zs_history]
        vals_z  = [e["z_score"] for e in zs_history]
        cols_z  = [C.get(e["color"], C["dim"]) for e in zs_history]

        y_max = max(vals_z) * 1.15
        y_min = min(min(vals_z) * 1.15, 0)

        fig_z = go.Figure()
        fig_z.add_hrect(y0=zs_thresh["safe"],     y1=y_max,
                        fillcolor="rgba(84,184,139,0.09)",  line_width=0)
        fig_z.add_hrect(y0=zs_thresh["distress"], y1=zs_thresh["safe"],
                        fillcolor="rgba(237,121,47,0.09)",  line_width=0)
        fig_z.add_hrect(y0=y_min,                 y1=zs_thresh["distress"],
                        fillcolor="rgba(200,43,140,0.09)",  line_width=0)
        fig_z.add_hline(y=zs_thresh["safe"],
                        line_dash="dot", line_color="rgba(84,184,139,0.5)", line_width=1)
        fig_z.add_hline(y=zs_thresh["distress"],
                        line_dash="dot", line_color="rgba(200,43,140,0.5)", line_width=1)
        fig_z.add_trace(go.Scatter(
            x=years_z, y=vals_z,
            mode="lines+markers+text",
            line=dict(color=model_color, width=2),
            marker=dict(color=cols_z, size=10, line=dict(width=2, color=C["bg"])),
            text=[f"{v:.2f}" for v in vals_z],
            textposition="top center",
            textfont=dict(color=C["bright"], size=11),
            name="Z-Score",
        ))
        fig_z.update_layout(
            height=300,
            plot_bgcolor=C["panel"], paper_bgcolor=C["panel"],
            font=dict(color=C["dim"], size=11),
            margin=dict(l=40, r=20, t=20, b=40),
            xaxis=dict(showgrid=False, tickfont=dict(color=C["dim"])),
            yaxis=dict(showgrid=False, tickfont=dict(color=C["dim"])),
            showlegend=False,
        )
        trend_chart = html.Div([
            section_hdr_div("TENDENCIA Z-SCORE"),
            dcc.Graph(figure=fig_z, config={"displayModeBar": False}),
        ])

    # Tabla de componentes
    has_x5 = (zs_model == "original")
    th = [
        html.Th("AÑO"), html.Th("Z-SCORE"), html.Th("ZONA"),
        html.Th([html.Div("X1"), html.Div("WC/TA",   style={"fontWeight": "400", "fontSize": "0.68rem"})]),
        html.Th([html.Div("X2"), html.Div("RE/TA",   style={"fontWeight": "400", "fontSize": "0.68rem"})]),
        html.Th([html.Div("X3"), html.Div("EBIT/TA", style={"fontWeight": "400", "fontSize": "0.68rem"})]),
        html.Th([html.Div("X4"), html.Div("Mkt/Dbt", style={"fontWeight": "400", "fontSize": "0.68rem"})]),
    ]
    if has_x5:
        th.append(html.Th([html.Div("X5"), html.Div("Rev/TA", style={"fontWeight": "400", "fontSize": "0.68rem"})]))

    rows = []
    for e in reversed(zs_history):
        comp  = e["components"]
        ec    = C.get(e["color"], C["dim"])
        x4str = f"{comp['x4']:.3f}{'*' if e.get('x4_capped') else ''}"
        tds   = [
            html.Td(e["year"]),
            html.Td(f"{e['z_score']:.2f}", style={"color": ec, "fontWeight": "600"}),
            html.Td(e["zone"],             style={"color": ec}),
            html.Td(f"{comp['x1']:.3f}"),
            html.Td(f"{comp['x2']:.3f}"),
            html.Td(f"{comp['x3']:.3f}"),
            html.Td(x4str),
        ]
        if has_x5:
            tds.append(html.Td(f"{comp['x5']:.3f}"))
        rows.append(html.Tr(tds))

    comp_table = html.Div([
        section_hdr_div("COMPONENTES POR AÑO"),
        html.Div(
            html.Table([html.Thead(html.Tr(th)), html.Tbody(rows)],
                       className="fin-table"),
            style={"overflowX": "auto"},
        ),
        html.Div(
            f"* X4 acotado a {zs.get('x4_cap', 10)}x (valor real: {x4_raw:.1f}x)",
            style={"fontSize": "0.68rem", "color": C["muted"], "marginTop": "6px"},
        ) if capped else html.Div(),
    ])

    # Interpretación
    if z_zone == "SANO":
        interp = (f"Z-score de {z_val:.2f} — por encima del umbral de seguridad "
                  f"({zs_thresh['safe']}). Baja probabilidad de insolvencia a 2 años.")
    elif z_zone == "ZONA GRIS":
        interp = (f"Z-score de {z_val:.2f} en zona gris "
                  f"({zs_thresh['distress']}–{zs_thresh['safe']}). "
                  f"Señal ambigua — monitorear la tendencia.")
    else:
        interp = (f"Z-score de {z_val:.2f} — por debajo del umbral de distress "
                  f"({zs_thresh['distress']}). Señal de alerta financiera.")

    interpretation = html.Div(interp, style={
        "fontSize": "0.85rem", "color": z_col,
        "borderLeft": f"2px solid {z_col}",
        "padding": "10px 14px", "marginTop": "16px",
    })

    return html.Div([banner, kpis, trend_chart, comp_table, interpretation])



# ─────────────────────────────────────────────────────────────────────────────
# Vista SCREENER
# ─────────────────────────────────────────────────────────────────────────────
# Tab: MONTE CARLO
# ─────────────────────────────────────────────────────────────────────────────

def render_tab_montecarlo(tk: str, raw: dict, mets: dict):
    """
    Pestaña Monte Carlo — panel de parámetros + botón CORRER + resultado.
    La simulación se lanza via callback al presionar el botón.
    """
    cur  = raw.get("current_data", {})
    comp = raw.get("company_info", {})

    # Correr DCF base para obtener los inputs de la simulación
    try:
        dcf = _get_dcf_cached(tk, raw, mets)
    except Exception:
        dcf = {}

    dcf_inp  = dcf.get("inputs", {})
    strategy = dcf.get("strategy", "mature")
    scens    = dcf.get("scenarios", {})
    beta     = cur.get("beta")
    sector   = comp.get("sector", "")

    wacc_base   = dcf_inp.get("wacc_base_pct",   10.0) or 10.0
    g1_base     = (scens.get("base", {}).get("growth_rate_pct")
                   or dcf_inp.get("ref_growth_pct", 8.0) or 8.0)
    margin_base = dcf_inp.get("fcf_margin_norm_pct", 10.0) or 10.0
    g_term      = dcf_inp.get("terminal_g_pct", 2.0) or 2.0

    # Sigmas auto-calibradas (para mostrar como defaults en sliders)
    from monte_carlo import _estimate_wacc_sigma, _estimate_margin_sigma
    hist        = raw.get("historical_data", {})
    sigma_wacc  = _estimate_wacc_sigma(beta, sector)
    sigma_mg    = _estimate_margin_sigma(
        hist.get("free_cash_flow_history", []),
        hist.get("revenue_history", []),
    )
    sigma_g     = max(1.0, (
        (scens.get("bull", {}).get("growth_rate_pct", g1_base * 1.2) or g1_base * 1.2)
        - (scens.get("bear", {}).get("growth_rate_pct", g1_base * 0.7) or g1_base * 0.7)
    ) / 4)

    strat_label = {
        "mature":      "MADUREZ",
        "hypergrowth": "HIPERCRECIMIENTO",
        "recovery":    "RECUPERACIÓN",
    }.get(strategy, strategy.upper())

    def _slider(sid, label, val, lo, hi, step, suffix=""):
        return html.Div([
            html.Div([
                html.Span(label, style={
                    "fontSize": "0.68rem", "color": C["muted"],
                    "letterSpacing": "0.08em",
                }),
                html.Span(id=f"mc-val-{sid}",
                    children=f"{val:.1f}{suffix}",
                    style={"fontSize": "0.72rem", "color": C["bright"],
                           "fontWeight": "600", "marginLeft": "8px"},
                ),
            ], style={"display": "flex", "alignItems": "center",
                      "marginBottom": "4px"}),
            dcc.Slider(
                id=f"mc-{sid}",
                min=lo, max=hi, step=step, value=val,
                marks=None,
                tooltip={"always_visible": False},
                updatemode="drag",
            ),
        ], style={"marginBottom": "14px"})

    params_panel = html.Div([
        html.Div("PARÁMETROS DE SIMULACIÓN", style={
            "fontSize": "0.60rem", "color": C["muted"],
            "letterSpacing": "0.12em", "marginBottom": "14px",
        }),

        html.Div([
            # Columna 1: WACC
            html.Div([
                html.Div("WACC", style={"fontSize": "0.62rem", "color": C["dim"],
                                         "marginBottom": "10px", "letterSpacing": "0.1em"}),
                _slider("wacc-base",    "WACC base (%)",      wacc_base,  4.0,  20.0, 0.5,  "%"),
                _slider("sigma-wacc",   "σ WACC (pp)",        sigma_wacc, 0.5,   5.0, 0.25, "pp"),
            ], style={"flex": "1", "minWidth": "200px"}),

            # Columna 2: Crecimiento
            html.Div([
                html.Div("CRECIMIENTO", style={"fontSize": "0.62rem", "color": C["dim"],
                                                "marginBottom": "10px", "letterSpacing": "0.1em"}),
                _slider("g1-base",      "g fase 1 base (%)",  g1_base,   0.0,  50.0, 0.5,  "%"),
                _slider("sigma-g",      "σ crecimiento (pp)", sigma_g,   0.5,  10.0, 0.5,  "pp"),
                _slider("g-term",       "g terminal (%)",     g_term,    0.5,   4.0, 0.25, "%"),
            ], style={"flex": "1", "minWidth": "200px"}),

            # Columna 3: FCF Margin
            html.Div([
                html.Div("FCF MARGIN", style={"fontSize": "0.62rem", "color": C["dim"],
                                               "marginBottom": "10px", "letterSpacing": "0.1em"}),
                _slider("margin-base",  "FCF margin base (%)", margin_base, 0.5, 40.0, 0.5, "%"),
                _slider("sigma-margin", "σ margin (pp)",       sigma_mg,   0.5,  10.0, 0.5, "pp"),
            ], style={"flex": "1", "minWidth": "200px"}),
        ], style={"display": "flex", "gap": "28px", "flexWrap": "wrap"}),

        # Número de simulaciones
        html.Div([
            html.Span("Simulaciones: ", style={"fontSize": "0.68rem", "color": C["muted"]}),
            dcc.Dropdown(
                id="mc-n-sims",
                options=[
                    {"label": "5,000  (rápido)", "value": 5_000},
                    {"label": "10,000",           "value": 10_000},
                    {"label": "50,000  (preciso)","value": 50_000},
                ],
                value=50_000,
                clearable=False,
                style={"width": "180px", "display": "inline-block"},
                className="orion-dropdown",
            ),
        ], style={"display": "flex", "alignItems": "center", "gap": "10px",
                  "marginTop": "8px", "marginBottom": "16px"}),

        # Botón CORRER
        html.Button([
            html.Span("◉ ", style={"color": C["purple"], "fontSize": "0.65rem"}),
            "CORRER SIMULACIÓN",
        ],
            id="mc-run-btn",
            n_clicks=0,
            style={
                "display": "flex", "alignItems": "center", "cursor": "pointer",
                "background": f"rgba(186,39,230,0.18)",
                "border":     f"1px solid {C['purple']}",
                "borderRadius": "6px", "color": C["bright"],
                "fontFamily": "'JetBrains Mono', monospace",
                "fontSize": "0.72rem", "fontWeight": "700",
                "letterSpacing": "0.10em", "padding": "8px 22px",
            },
        ),
    ], style={
        "background":   C["panel"],
        "border":       f"1px solid {C['border']}",
        "borderRadius": "6px",
        "padding":      "18px 20px",
        "marginBottom": "20px",
    })

    return html.Div([
        # Banner de estrategia
        html.Div([
            html.Span("MONTE CARLO  //  ", style={
                "color": C["purple"], "fontWeight": "700",
                "fontSize": "0.78rem", "letterSpacing": "0.10em",
            }),
            html.Span(f"modelo {strat_label}  ·  {sector or '—'}  ·  β={beta:.2f}" if beta else
                      f"modelo {strat_label}  ·  {sector or '—'}",
                style={"color": C["dim"], "fontSize": "0.72rem"}),
        ], style={"borderLeft": f"3px solid {C['purple']}", "paddingLeft": "12px",
                  "marginBottom": "16px"}),

        params_panel,

        # Store para guardar datos del ticker activo (para el callback)
        dcc.Store(id="mc-ticker-data", data={
            "tk":   tk,
            "raw":  raw,
            "mets": mets,
            "dcf":  dcf,
        }),

        # Resultado (se llena via callback)
        html.Div(
            html.Div("Ajusta los parámetros y presiona CORRER SIMULACIÓN.",
                style={"color": C["muted"], "fontSize": "0.78rem",
                       "textAlign": "center", "padding": "40px 0"}),
            id="mc-result",
        ),
    ])


@app.callback(
    Output("mc-val-wacc-base",    "children"),
    Output("mc-val-sigma-wacc",   "children"),
    Output("mc-val-g1-base",      "children"),
    Output("mc-val-sigma-g",      "children"),
    Output("mc-val-g-term",       "children"),
    Output("mc-val-margin-base",  "children"),
    Output("mc-val-sigma-margin", "children"),
    Input("mc-wacc-base",    "value"),
    Input("mc-sigma-wacc",   "value"),
    Input("mc-g1-base",      "value"),
    Input("mc-sigma-g",      "value"),
    Input("mc-g-term",       "value"),
    Input("mc-margin-base",  "value"),
    Input("mc-sigma-margin", "value"),
    prevent_initial_call=True,
)
def update_mc_slider_labels(wacc_b, sig_w, g1_b, sig_g, g_t, mg_b, sig_mg):
    """Actualiza los labels de valor en tiempo real al mover sliders."""
    def _f(v, suf): return f"{v:.1f}{suf}" if v is not None else "—"
    return (
        _f(wacc_b, "%"), _f(sig_w, "pp"), _f(g1_b, "%"),
        _f(sig_g, "pp"), _f(g_t, "%"), _f(mg_b, "%"), _f(sig_mg, "pp"),
    )


@app.callback(
    Output("mc-result", "children"),
    Input("mc-run-btn",      "n_clicks"),
    State("mc-ticker-data",  "data"),
    State("mc-wacc-base",    "value"),
    State("mc-sigma-wacc",   "value"),
    State("mc-g1-base",      "value"),
    State("mc-sigma-g",      "value"),
    State("mc-g-term",       "value"),
    State("mc-margin-base",  "value"),
    State("mc-sigma-margin", "value"),
    State("mc-n-sims",       "value"),
    prevent_initial_call=True,
)
def run_mc_simulation(n_clicks, ticker_data, wacc_b, sig_w,
                      g1_b, sig_g, g_t, mg_b, sig_mg, n_sims):
    if not n_clicks or not ticker_data:
        return no_update

    tk   = ticker_data.get("tk", "")
    raw  = ticker_data.get("raw", {})
    mets = ticker_data.get("mets", {})
    dcf  = ticker_data.get("dcf", {})

    # Si el DCF no tiene datos válidos, recalcular
    if not dcf.get("inputs"):
        try:
            dcf = _get_dcf_cached(tk, raw, mets)
        except Exception as e:
            return html.Div(f"Error al calcular DCF base: {e}",
                            style={"color": C["pink"], "padding": "20px"})

    # Inyectar parámetros del slider en el DCF base
    if dcf.get("inputs"):
        dcf["inputs"]["wacc_base_pct"]      = wacc_b  or dcf["inputs"].get("wacc_base_pct", 10.0)
        dcf["inputs"]["ref_growth_pct"]     = g1_b    or dcf["inputs"].get("ref_growth_pct", 8.0)
        dcf["inputs"]["fcf_margin_norm_pct"]= mg_b    or dcf["inputs"].get("fcf_margin_norm_pct", 10.0)
        dcf["inputs"]["terminal_g_pct"]     = g_t     or dcf["inputs"].get("terminal_g_pct", 2.0)
        if dcf.get("scenarios", {}).get("base"):
            dcf["scenarios"]["base"]["growth_rate_pct"] = g1_b or 8.0

    try:
        from monte_carlo import run_monte_carlo
        result = run_monte_carlo(
            raw_data     = raw,
            metrics      = mets,
            dcf_result   = dcf,
            n_sims       = int(n_sims or 50_000),
            sigma_wacc   = sig_w,
            sigma_growth = sig_g,
            sigma_margin = sig_mg,
            seed         = None,   # aleatorio en cada run
        )
    except Exception as e:
        return html.Div(f"Error en simulación: {e}",
                        style={"color": C["pink"], "padding": "20px"})

    if result.get("error"):
        return html.Div(result["error"],
                        style={"color": C["orange"], "padding": "20px"})

    return _render_mc_result(result)


def _render_mc_result(result: dict):
    """Renderiza los resultados de la simulación Monte Carlo."""
    stats  = result["stats"]
    var    = result["var"]
    price  = result.get("price_actual")
    prob_u = result.get("prob_upside")
    prob_d = result.get("prob_downside")
    n_sims = result.get("n_sims", 0)
    hist   = result.get("histogram", {})
    inp    = result.get("inputs_used", {})

    # ── KPIs principales ─────────────────────────────────────────────────────
    def _kpi(label, val, color=None):
        col = color or C["bright"]
        return html.Div([
            html.Div(label, style={"fontSize": "0.62rem", "color": C["muted"],
                                   "letterSpacing": "0.08em", "marginBottom": "4px"}),
            html.Div(val,   style={"fontSize": "1.4rem", "fontWeight": "700",
                                   "color": col, "lineHeight": "1"}),
        ], style={
            "background": C["panel"], "border": f"1px solid {C['border']}",
            "borderRadius": "4px", "padding": "12px 16px",
            "minWidth": "110px", "flex": "1",
        })

    prob_color = C["green"] if (prob_u or 0) >= 50 else C["pink"]

    kpis = html.Div([
        _kpi("MEDIANA DCF",  f"${stats['p50']:,.0f}"),
        _kpi("MEDIA DCF",    f"${stats['mean']:,.0f}"),
        _kpi("STD DEV",      f"${stats['std']:,.0f}", C["dim"]),
        _kpi("P(SUBVALORADO)", f"{prob_u:.0f}%" if prob_u is not None else "—",
             prob_color),
        _kpi("VaR 5%",       f"${var['var_5_pct']:,.0f}", C["orange"]),
        _kpi("CVaR 5%",      f"${var['cvar_5_pct']:,.0f}", C["pink"]),
    ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap",
              "marginBottom": "20px"})

    # ── Histograma ────────────────────────────────────────────────────────────
    xs     = hist.get("x", [])
    counts = hist.get("counts", [])

    if xs and counts:
        # Colorear barras: verde si > precio actual, rojo si no
        bar_colors = []
        for x in xs:
            if price and x >= price:
                bar_colors.append(f"rgba(84,184,139,0.75)")
            else:
                bar_colors.append(f"rgba(200,43,140,0.60)")

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=xs, y=counts,
            marker_color=bar_colors,
            marker_line_width=0,
            hovertemplate="Precio: $%{x:,.0f}<br>Frecuencia: %{y:,}<extra></extra>",
        ))

        # Líneas verticales: precio actual + percentiles clave
        vlines = [
            (stats["p5"],  f"P5 ${stats['p5']:,.0f}",   C["pink"],   1, "dot"),
            (stats["p50"], f"P50 ${stats['p50']:,.0f}", C["green"],  1, "dot"),
            (stats["p95"], f"P95 ${stats['p95']:,.0f}", C["purple"], 1, "dot"),
        ]
        if price:
            vlines.append((price, f"Precio actual ${price:,.0f}", C["blue"], 2, "dash"))

        # Etiquetas sobre el gráfico en filas escalonadas: si dos líneas están
        # cerca, la segunda etiqueta sube una fila en vez de encimarse.
        x_span  = (max(xs) - min(xs)) if len(xs) > 1 else 1.0
        min_gap = 0.16 * x_span
        placed: list[tuple[float, int]] = []
        max_level = 0
        for x, label, color, width, dash in sorted(vlines, key=lambda v: v[0]):
            fig.add_vline(x=x, line_width=width, line_dash=dash, line_color=color)
            level = 0
            while any(lv == level and abs(x - px) < min_gap for px, lv in placed):
                level += 1
            placed.append((x, level))
            max_level = max(max_level, level)
            fig.add_annotation(
                x=x, y=1.0, xref="x", yref="paper",
                yshift=4 + level * 16, yanchor="bottom",
                text=label, showarrow=False,
                font=dict(color=color, size=11 if width == 2 else 10),
            )

        fig.update_layout(
            height=300 + max_level * 16,
            margin=dict(t=34 + max_level * 16, b=30, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="JetBrains Mono", color=C["dim"], size=11),
            xaxis=dict(showgrid=False, tickprefix="$",
                       tickformat=",", title="Precio intrínseco estimado"),
            yaxis=dict(showgrid=True, gridcolor=C["border"],
                       zeroline=False, title="Frecuencia"),
            showlegend=False,
            bargap=0.02,
        )
        histogram_div = html.Div([
            section_hdr_div(f"DISTRIBUCIÓN DE PRECIOS INTRÍNSECOS  ·  {n_sims:,} simulaciones"),
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
            html.Div(
                "Verde: precio intrínseco > precio actual  ·  "
                "Azul: precio actual  ·  Líneas punteadas: P5 / P50 / P95",
                style={"fontSize": "0.65rem", "color": C["muted"], "marginTop": "6px"},
            ),
        ])
    else:
        histogram_div = html.Div()

    # ── Tabla de percentiles ──────────────────────────────────────────────────
    pct_rows = []
    pct_defs = [
        ("P1  — Peor 1%",    "p1",  C["pink"]),
        ("P5  — VaR 5%",     "p5",  C["pink"]),
        ("P10",              "p10", C["orange"]),
        ("P25",              "p25", C["dim"]),
        ("P50 — Mediana",    "p50", C["bright"]),
        ("P75",              "p75", C["dim"]),
        ("P90",              "p90", C["green"]),
        ("P95",              "p95", C["green"]),
        ("P99 — Mejor 1%",   "p99", C["purple"]),
    ]
    for label, key, col in pct_defs:
        val = stats.get(key)
        if val is None:
            continue
        ud = ((val - price) / price * 100) if price and price > 0 else None
        ud_str = (f"{'+'if ud>=0 else ''}{ud:.1f}%" if ud is not None else "—")
        ud_col = C["green"] if (ud or 0) >= 0 else C["pink"]
        pct_rows.append(html.Tr([
            html.Td(label, style={"color": C["dim"], "fontSize": "0.75rem"}),
            html.Td(f"${val:,.0f}", style={"color": col, "fontWeight": "600",
                                            "textAlign": "right", "fontSize": "0.82rem"}),
            html.Td(ud_str, style={"color": ud_col, "textAlign": "right",
                                   "fontSize": "0.72rem"}),
        ]))

    pct_table = html.Div([
        section_hdr_div("PERCENTILES  ·  vs precio actual"),
        html.Div(
            html.Table([
                html.Thead(html.Tr([
                    html.Th("Percentil", style={"textAlign": "left"}),
                    html.Th("Precio DCF"),
                    html.Th("Δ vs actual"),
                ])),
                html.Tbody(pct_rows),
            ], className="fin-table"),
            style={"maxWidth": "420px"},
        ),
    ], style={"marginTop": "20px"})

    # ── VaR / CVaR ────────────────────────────────────────────────────────────
    var_block = html.Div([
        section_hdr_div("VALUE AT RISK"),
        html.Div([
            kpi_block("VaR 5%",  f"${var['var_5_pct']:,.0f}",  C["orange"]),
            kpi_block("VaR 1%",  f"${var['var_1_pct']:,.0f}",  C["pink"]),
            kpi_block("CVaR 5%", f"${var['cvar_5_pct']:,.0f}", C["pink"]),
        ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap",
                  "marginBottom": "8px"}),
        html.Div(
            "VaR 5%: el 5% de las simulaciones produce un precio intrínseco ≤ este valor.  "
            "CVaR 5%: promedio del peor 5% de escenarios.",
            style={"fontSize": "0.68rem", "color": C["muted"]},
        ),
    ], style={"marginTop": "20px"})

    # ── Inputs usados ─────────────────────────────────────────────────────────
    inp_summary = html.Details([
        html.Summary("Parámetros usados en la simulación", style={
            "fontSize": "0.72rem", "color": C["dim"],
            "cursor": "pointer", "padding": "6px 0",
        }),
        html.Div([
            html.Div([
                html.Span(f"{k}: ", style={"color": C["dim"], "fontSize": "0.72rem"}),
                html.Span(str(round(v, 3) if isinstance(v, float) else v),
                          style={"color": C["text"], "fontSize": "0.72rem"}),
            ], style={"padding": "2px 0"})
            for k, v in inp.items() if v is not None
        ], style={"padding": "10px 0", "columns": "2"}),
    ], style={"marginTop": "20px", "color": C["dim"]})

    return html.Div([kpis, histogram_div, pct_table, var_block, inp_summary])


# ─────────────────────────────────────────────────────────────────────────────
# Tab: TÉCNICO
# ─────────────────────────────────────────────────────────────────────────────

def render_tab_tecnico(ticker: str):
    """
    Pestaña de análisis técnico.
    Los datos se descargan y calculan cuando el usuario presiona ANALIZAR.
    """
    return html.Div([
        # Banner
        html.Div([
            html.Span("ANÁLISIS TÉCNICO", style={
                "color": C["blue"], "fontWeight": "700",
                "fontSize": "0.78rem", "letterSpacing": "0.10em",
            }),
            html.Span("  //  RSI · MACD · Bollinger · Volumen  ·  datos diarios 2 años",
                style={"color": C["dim"], "fontSize": "0.72rem"}),
        ], style={"borderLeft": f"3px solid {C['blue']}", "paddingLeft": "12px",
                  "marginBottom": "18px"}),

        # Botón analizar
        html.Button([
            html.Span("◎ ", style={"color": C["blue"], "fontSize": "0.65rem"}),
            "ANALIZAR",
        ],
            id="ta-run-btn",
            n_clicks=0,
            style={
                "display": "flex", "alignItems": "center", "cursor": "pointer",
                "background": f"rgba(70,157,246,0.15)",
                "border":     f"1px solid {C['blue']}",
                "borderRadius": "6px", "color": C["bright"],
                "fontFamily": "'JetBrains Mono', monospace",
                "fontSize": "0.72rem", "fontWeight": "700",
                "letterSpacing": "0.10em", "padding": "8px 22px",
                "marginBottom": "20px",
            },
        ),

        # Store con el ticker activo
        dcc.Store(id="ta-ticker-store", data=ticker),

        # Resultado
        html.Div(
            html.Div("Presiona ANALIZAR para descargar datos y calcular indicadores.",
                style={"color": C["muted"], "fontSize": "0.78rem",
                       "textAlign": "center", "padding": "40px 0"}),
            id="ta-result",
        ),
    ])


@app.callback(
    Output("ta-result", "children"),
    Input("ta-run-btn",    "n_clicks"),
    State("ta-ticker-store", "data"),
    prevent_initial_call=True,
)
def run_ta(n_clicks, ticker):
    if not n_clicks or not ticker:
        return no_update

    # Mostrar estado de carga
    try:
        from technical_indicators import run_technical_analysis
        result = run_technical_analysis(ticker, period="2y")
    except Exception as e:
        return html.Div(f"Error: {e}",
                        style={"color": C["pink"], "padding": "20px"})

    if result.get("error"):
        return html.Div(result["error"],
                        style={"color": C["orange"], "padding": "20px",
                               "fontSize": "0.82rem"})

    return _render_ta_result(result)


def _render_ta_result(result: dict):
    """Renderiza los resultados del análisis técnico."""
    dates   = result["dates"]
    closes  = result["closes"]
    highs   = result["highs"]
    lows    = result["lows"]
    volumes = result["volumes"]
    rsi     = result["rsi"]
    macd    = result["macd"]
    bb      = result["bollinger"]
    vol_r   = result["volume_ratio"]
    signal  = result["signal"]
    last    = result["last"]
    n_days  = result["n_days"]

    # ── Semáforo consolidado ─────────────────────────────────────────────────
    overall = signal["overall"]
    score   = signal["score"]
    sig_col = {
        "COMPRA":  C["green"],
        "NEUTRAL": C["dim"],
        "VENTA":   C["pink"],
    }.get(overall, C["dim"])

    sigs = signal["signals"]

    def _sig_pill(label, sig_dict):
        col = {"COMPRA": C["green"], "NEUTRAL": C["muted"],
               "VENTA": C["pink"]}.get(sig_dict["signal"], C["dim"])
        return html.Div([
            html.Div(label, style={"fontSize": "0.60rem", "color": C["muted"],
                                   "letterSpacing": "0.08em", "marginBottom": "4px"}),
            html.Div(sig_dict["signal"], style={
                "fontSize": "0.82rem", "fontWeight": "700", "color": col,
                "marginBottom": "4px",
            }),
            html.Div(sig_dict["detail"], style={
                "fontSize": "0.65rem", "color": C["dim"], "lineHeight": "1.3",
            }),
        ], style={
            "background": C["panel"], "border": f"1px solid {col}44",
            "borderTop":  f"3px solid {col}",
            "borderRadius": "3px", "padding": "10px 14px",
            "flex": "1", "minWidth": "160px",
        })

    semaforo = html.Div([
        # Señal principal
        html.Div([
            html.Div(overall, style={
                "fontSize": "2rem", "fontWeight": "700",
                "color": sig_col, "letterSpacing": "0.12em",
            }),
            html.Div(f"Score: {score:+.2f}  ·  {n_days} días analizados", style={
                "fontSize": "0.72rem", "color": C["dim"], "marginTop": "4px",
            }),
        ], style={
            "background": C["panel"],
            "border":     f"2px solid {sig_col}",
            "borderRadius": "6px", "padding": "16px 24px",
            "marginRight": "16px", "minWidth": "160px",
            "display": "flex", "flexDirection": "column", "justifyContent": "center",
        }),
        # Señales individuales
        html.Div([
            _sig_pill("RSI",       sigs["rsi"]),
            _sig_pill("MACD",      sigs["macd"]),
            _sig_pill("BOLLINGER", sigs["bollinger"]),
            _sig_pill("VOLUMEN",   sigs["volume"]),
        ], style={"display": "flex", "gap": "10px", "flex": "1", "flexWrap": "wrap"}),
    ], style={"display": "flex", "alignItems": "stretch",
              "marginBottom": "24px", "flexWrap": "wrap", "gap": "10px"})

    # ── Valores actuales ─────────────────────────────────────────────────────
    def _kv(label, val, color=C["text"]):
        return html.Div([
            html.Span(label + ":  ", style={"color": C["dim"], "fontSize": "0.72rem"}),
            html.Span(str(val), style={"color": color, "fontWeight": "600",
                                       "fontSize": "0.78rem"}),
        ], style={"padding": "3px 0"})

    rsi_color = (C["green"] if (last["rsi"] or 50) < 40
                 else C["pink"] if (last["rsi"] or 50) > 60 else C["text"])
    hist_color = (C["green"] if (last["macd_hist"] or 0) > 0 else C["pink"])
    vol_color  = (C["green"] if (last["vol_ratio"] or 1) > 1.5 else C["text"])

    current_vals = html.Div([
        html.Div([
            _kv("Precio",        f"${last['close']:,.2f}" if last["close"] else "—"),
            _kv("Cambio hoy",    f"{last['price_chg_pct']:+.2f}%" if last["price_chg_pct"] else "—",
                C["green"] if (last["price_chg_pct"] or 0) > 0 else C["pink"]),
            _kv("RSI (14)",      f"{last['rsi']:.1f}" if last["rsi"] else "—", rsi_color),
        ], style={"flex": "1", "minWidth": "180px"}),
        html.Div([
            _kv("MACD line",     f"{last['macd']:+.4f}" if last["macd"] else "—"),
            _kv("MACD signal",   f"{last['macd_signal']:+.4f}" if last["macd_signal"] else "—"),
            _kv("MACD hist.",    f"{last['macd_hist']:+.4f}" if last["macd_hist"] else "—",
                hist_color),
        ], style={"flex": "1", "minWidth": "180px"}),
        html.Div([
            _kv("BB superior",   f"${last['bb_upper']:,.2f}" if last["bb_upper"] else "—"),
            _kv("BB media",      f"${last['bb_mid']:,.2f}"   if last["bb_mid"]   else "—"),
            _kv("BB inferior",   f"${last['bb_lower']:,.2f}" if last["bb_lower"] else "—"),
            _kv("BB %b",         f"{last['bb_pct_b']:.1%}"   if last["bb_pct_b"] is not None else "—"),
        ], style={"flex": "1", "minWidth": "180px"}),
        html.Div([
            _kv("Vol. ratio",    f"{last['vol_ratio']:.2f}x" if last["vol_ratio"] else "—",
                vol_color),
        ], style={"flex": "1", "minWidth": "180px"}),
    ], style={
        "display": "flex", "gap": "24px", "flexWrap": "wrap",
        "background": C["panel"], "border": f"1px solid {C['border']}",
        "borderRadius": "4px", "padding": "14px 18px", "marginBottom": "20px",
    })

    # ── Gráfico 1: Precio + Bandas de Bollinger ──────────────────────────────
    fig_price = go.Figure()

    # Velas (OHLC simplificado como línea + área)
    fig_price.add_trace(go.Scatter(
        x=dates, y=closes, mode="lines", name="Precio",
        line=dict(color=C["blue"], width=1.5),
    ))
    # Bandas de Bollinger
    upper_vals = [v for v in bb["upper"]]
    lower_vals = [v for v in bb["lower"]]
    mid_vals   = [v for v in bb["mid"]]

    fig_price.add_trace(go.Scatter(
        x=dates, y=upper_vals, mode="lines", name="BB Superior",
        line=dict(color=C["muted"], width=1, dash="dot"),
    ))
    fig_price.add_trace(go.Scatter(
        x=dates, y=lower_vals, mode="lines", name="BB Inferior",
        fill="tonexty", fillcolor=f"rgba(70,157,246,0.06)",
        line=dict(color=C["muted"], width=1, dash="dot"),
    ))
    fig_price.add_trace(go.Scatter(
        x=dates, y=mid_vals, mode="lines", name="BB Media (SMA20)",
        line=dict(color=C["muted"], width=1),
    ))

    fig_price.update_layout(
        height=300, hovermode="x unified",
        margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                    yanchor="bottom", y=1.0),
        xaxis=dict(showgrid=False, rangeslider_visible=False),
        yaxis=dict(showgrid=True, gridcolor=C["border"],
                   zeroline=False, tickprefix="$"),
    )

    # ── Gráfico 2: Volumen ────────────────────────────────────────────────────
    vol_colors = []
    for i, (v, vr) in enumerate(zip(volumes, vol_r)):
        if vr and vr >= 1.5:
            vol_colors.append(C["orange"])
        elif i > 0 and closes[i] >= closes[i-1]:
            vol_colors.append(f"rgba(70,157,246,0.60)")
        else:
            vol_colors.append(f"rgba(200,43,140,0.50)")

    fig_vol = go.Figure(go.Bar(
        x=dates, y=[v/1e6 if v else 0 for v in volumes],
        marker_color=vol_colors, marker_line_width=0,
        name="Volumen (M)",
        hovertemplate="%{x}<br>Vol: %{y:.1f}M<extra></extra>",
    ))
    fig_vol.update_layout(
        height=120,
        margin=dict(t=4, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=10),
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=True, gridcolor=C["border"],
                   zeroline=False, ticksuffix="M"),
        showlegend=False, bargap=0.1,
    )

    # ── Gráfico 3: RSI ────────────────────────────────────────────────────────
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(
        x=dates, y=rsi, mode="lines", name="RSI(14)",
        line=dict(color=C["orange"], width=1.5),
    ))
    fig_rsi.add_hrect(y0=70, y1=100, fillcolor=f"rgba(200,43,140,0.08)", line_width=0)
    fig_rsi.add_hrect(y0=0,  y1=30,  fillcolor=f"rgba(84,184,139,0.08)",  line_width=0)
    fig_rsi.add_hline(y=70, line_dash="dot", line_color=C["pink"],  line_width=1)
    fig_rsi.add_hline(y=30, line_dash="dot", line_color=C["green"], line_width=1)
    fig_rsi.add_hline(y=50, line_dash="dot", line_color=C["border"],line_width=0.5)
    fig_rsi.update_layout(
        height=160,
        margin=dict(t=4, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=10),
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, range=[0, 100],
                   tickvals=[30, 50, 70], ticktext=["30", "50", "70"]),
        showlegend=False,
        annotations=[dict(x=dates[-1], y=70, xanchor="right",
                          text=" sobrecomprado", font=dict(color=C["pink"], size=9),
                          showarrow=False),
                     dict(x=dates[-1], y=30, xanchor="right",
                          text=" sobrevendido", font=dict(color=C["green"], size=9),
                          showarrow=False)],
    )

    # ── Gráfico 4: MACD ───────────────────────────────────────────────────────
    fig_macd = go.Figure()

    # Histograma coloreado
    hist_colors = [C["green"] if (v or 0) > 0 else C["pink"]
                   for v in macd["histogram"]]
    fig_macd.add_trace(go.Bar(
        x=dates, y=macd["histogram"],
        marker_color=hist_colors, marker_line_width=0,
        name="Histograma", opacity=0.7,
    ))
    fig_macd.add_trace(go.Scatter(
        x=dates, y=macd["macd_line"], mode="lines", name="MACD",
        line=dict(color=C["blue"], width=1.5),
    ))
    fig_macd.add_trace(go.Scatter(
        x=dates, y=macd["signal_line"], mode="lines", name="Señal",
        line=dict(color=C["orange"], width=1.5, dash="dot"),
    ))
    fig_macd.add_hline(y=0, line_color=C["border"], line_width=0.5)
    fig_macd.update_layout(
        height=180,
        margin=dict(t=4, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono", color=C["dim"], size=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                    yanchor="bottom", y=1.0, font=dict(size=10)),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor=C["border"], zeroline=False),
        bargap=0.1,
    )

    cfg = {"displayModeBar": False}
    return html.Div([
        semaforo,
        current_vals,
        section_hdr_div("PRECIO  +  BANDAS DE BOLLINGER  (SMA 20, ±2σ)"),
        dcc.Graph(figure=fig_price, config=cfg, style={"height": "300px"}),
        section_hdr_div("VOLUMEN  ·  Naranja = vol > 1.5× promedio"),
        dcc.Graph(figure=fig_vol,   config=cfg, style={"height": "120px"}),
        section_hdr_div("RSI (14 períodos)"),
        dcc.Graph(figure=fig_rsi,   config=cfg, style={"height": "160px"}),
        section_hdr_div("MACD  (12 / 26 / 9)"),
        dcc.Graph(figure=fig_macd,  config=cfg, style={"height": "180px"}),
        html.Div(
            f"Datos: {dates[0]}  →  {dates[-1]}  ·  {n_days} sesiones",
            style={"fontSize": "0.65rem", "color": C["muted"],
                   "marginTop": "12px", "textAlign": "right"},
        ),
    ])



# ─────────────────────────────────────────────────────────────────────────────
# Tab: CALIDAD DE EARNINGS
# ─────────────────────────────────────────────────────────────────────────────

def _render_insider_block(tk: str):
    """Sección de insider transactions usando yfinance (gratis)."""
    import pandas as _pd

    header = section_hdr_div("INSIDER TRANSACTIONS  (yfinance · últimos 12 meses)")

    if not tk:
        return html.Div([header,
            html.Div("Ticker no disponible.", style={"color": C["muted"], "fontSize": "0.72rem"})])

    try:
        import yfinance as _yf
        yobj = _yf.Ticker(yf_symbol(tk))
        df   = yobj.insider_transactions
    except Exception as exc:
        return html.Div([header,
            html.Div(f"Error obteniendo datos: {exc}",
                     style={"color": C["pink"], "fontSize": "0.72rem"})])

    if df is None or df.empty:
        return html.Div([header,
            html.Div("Sin datos de insiders disponibles para este ticker.",
                     style={"color": C["muted"], "fontSize": "0.72rem"})])

    # Normalizar columnas (yfinance puede variar levemente entre versiones)
    df.columns = [c.strip() for c in df.columns]

    # Identificar columna de fecha
    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col:
        df[date_col] = _pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col, ascending=False)

    # Columnas de interés
    col_map = {
        "date":        next((c for c in df.columns if "date"     in c.lower()), None),
        "insider":     next((c for c in df.columns if "insider"  in c.lower()), None),
        "position":    next((c for c in df.columns if "position" in c.lower()), None),
        "transaction": next((c for c in df.columns if "transact" in c.lower()), None),
        "text":        next((c for c in df.columns if c.lower() == "text"), None),
        "shares":      next((c for c in df.columns if "shares"   in c.lower()), None),
        "value":       next((c for c in df.columns if "value"    in c.lower()), None),
    }

    def _txn_type(row):
        """Determina tipo de transacción desde Transaction o Text."""
        txn  = str(row.get(col_map["transaction"] or "", "") or "").lower()
        text = str(row.get(col_map["text"]        or "", "") or "").lower()
        combined = txn + " " + text
        if "sale" in combined or "sell" in combined:   return "sale"
        if "purchase" in combined or "acqui" in combined: return "buy"
        return "other"

    # ── Summary cards (compras vs ventas) ──────────────────────────────────
    buys  = 0
    sells = 0
    if col_map["shares"]:
        for _, row in df.iterrows():
            kind   = _txn_type(row)
            shares = row.get(col_map["shares"], 0) or 0
            if kind == "sale":   sells += abs(shares)
            elif kind == "buy":  buys  += abs(shares)

    def _fmt_shares(n):
        if n >= 1_000_000: return f"{n/1_000_000:.1f}M"
        if n >= 1_000:     return f"{n/1_000:.0f}K"
        return str(int(n))

    net    = buys - sells
    net_col = C["green"] if net > 0 else C["pink"] if net < 0 else C["dim"]
    net_lbl = "NETO COMPRADOR" if net > 0 else "NETO VENDEDOR" if net < 0 else "NEUTRAL"

    summary_cards = html.Div([
        html.Div([
            html.Div("COMPRAS (acciones)", style={"fontSize": "0.60rem", "color": C["muted"],
                                                   "letterSpacing": "0.10em", "marginBottom": "4px"}),
            html.Div(_fmt_shares(buys), style={"fontSize": "1.4rem", "fontWeight": "700",
                                                "color": C["green"]}),
        ], style={"background": C["panel"], "border": f"1px solid {C['green']}44",
                  "borderTop": f"3px solid {C['green']}", "borderRadius": "3px",
                  "padding": "12px 16px", "minWidth": "130px"}),

        html.Div([
            html.Div("VENTAS (acciones)", style={"fontSize": "0.60rem", "color": C["muted"],
                                                  "letterSpacing": "0.10em", "marginBottom": "4px"}),
            html.Div(_fmt_shares(sells), style={"fontSize": "1.4rem", "fontWeight": "700",
                                                 "color": C["pink"]}),
        ], style={"background": C["panel"], "border": f"1px solid {C['pink']}44",
                  "borderTop": f"3px solid {C['pink']}", "borderRadius": "3px",
                  "padding": "12px 16px", "minWidth": "130px"}),

        html.Div([
            html.Div("BALANCE NETO", style={"fontSize": "0.60rem", "color": C["muted"],
                                             "letterSpacing": "0.10em", "marginBottom": "4px"}),
            html.Div(net_lbl, style={"fontSize": "1.0rem", "fontWeight": "700",
                                     "color": net_col}),
        ], style={"background": C["panel"], "border": f"1px solid {net_col}44",
                  "borderTop": f"3px solid {net_col}", "borderRadius": "3px",
                  "padding": "12px 16px", "minWidth": "130px"}),
    ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "16px"})

    # ── Tabla de transacciones recientes ───────────────────────────────────
    def _txn_color(row):
        kind = _txn_type(row)
        if kind == "sale": return C["pink"]
        if kind == "buy":  return C["green"]
        return C["dim"]

    def _txn_label(row):
        kind = _txn_type(row)
        text = str(row.get(col_map["text"] or "", "") or "")
        if text:   return text[:60] + ("…" if len(text) > 60 else "")
        if kind == "sale": return "Sale"
        if kind == "buy":  return "Purchase"
        return "—"

    th_style = {"color": C["muted"], "fontSize": "0.62rem", "letterSpacing": "0.10em",
                "padding": "6px 8px", "fontWeight": "600", "textAlign": "left",
                "borderBottom": f"1px solid {C['border']}"}
    td_style = {"fontSize": "0.73rem", "padding": "5px 8px",
                "borderBottom": f"1px solid {C['border']}22"}

    thead_cells = []
    for lbl in ["Fecha", "Insider", "Cargo", "Transacción", "Acciones", "Valor (USD)"]:
        thead_cells.append(html.Th(lbl, style=th_style))

    rows_html = []
    for _, row in df.head(20).iterrows():
        date_v = row.get(col_map["date"]) if col_map["date"] else None
        date_s = date_v.strftime("%Y-%m-%d") if hasattr(date_v, "strftime") else str(date_v)[:10]

        shares_v = row.get(col_map["shares"]) if col_map["shares"] else None
        value_v  = row.get(col_map["value"])  if col_map["value"]  else None

        shares_s = _fmt_shares(abs(shares_v)) if shares_v else "—"
        value_s  = (f"${value_v/1e6:.2f}M" if value_v and abs(value_v) >= 1e6
                    else f"${value_v/1e3:.0f}K" if value_v and abs(value_v) >= 1e3
                    else f"${value_v:.0f}" if value_v else "—")

        tc      = _txn_color(row)
        txn_lbl = _txn_label(row)
        rows_html.append(html.Tr([
            html.Td(date_s, style=td_style),
            html.Td(str(row.get(col_map["insider"], "—"))  if col_map["insider"]  else "—", style=td_style),
            html.Td(str(row.get(col_map["position"], "—")) if col_map["position"] else "—",
                    style={**td_style, "color": C["dim"]}),
            html.Td(txn_lbl, style={**td_style, "color": tc, "fontWeight": "600"}),
            html.Td(shares_s, style={**td_style, "textAlign": "right"}),
            html.Td(value_s,  style={**td_style, "textAlign": "right"}),
        ], style={"borderBottom": f"1px solid {C['border']}22"}))

    table = html.Div(html.Table([
        html.Thead(html.Tr(thead_cells)),
        html.Tbody(rows_html),
    ], className="fin-table"), style={"overflowX": "auto"})

    note = html.Div(
        "Fuente: yfinance · Form 4 SEC · Últimas 20 transacciones mostradas.",
        style={"fontSize": "0.63rem", "color": C["muted"], "marginTop": "8px"})

    return html.Div([header, summary_cards, table, note], style={"marginBottom": "24px"})


def render_tab_calidad(raw: dict, mets: dict, tk: str = ""):
    """Pestaña de calidad de earnings: Accruals, Piotroski F-Score, Beneish M-Score + Insiders."""
    try:
        from earnings_quality import run_earnings_quality
        result = run_earnings_quality(raw, mets)
    except Exception as e:
        return html.Div(f"Error calculando métricas de calidad: {e}",
                        style={"color": C["pink"], "padding": "20px"})

    overall     = result["overall"]
    overall_msg = result["overall_msg"]
    accruals    = result["accruals"]
    piotroski   = result["piotroski"]
    beneish     = result["beneish"]

    overall_color = {
        "SÓLIDO":     C["green"],
        "NEUTRAL":    C["dim"],
        "PRECAUCIÓN": C["orange"],
        "ALERTA":     C["pink"],
    }.get(overall, C["dim"])

    banner = html.Div([
        html.Span("CALIDAD DE EARNINGS  //  ", style={
            "color": overall_color, "fontWeight": "700",
            "fontSize": "0.78rem", "letterSpacing": "0.10em",
        }),
        html.Span(overall_msg, style={"color": C["dim"], "fontSize": "0.72rem"}),
    ], style={"borderLeft": f"3px solid {overall_color}", "paddingLeft": "12px",
              "marginBottom": "20px"})

    def _model_card(title, score_str, signal, description, color):
        sig_col = {
            "POSITIVO": C["green"], "FUERTE COMPRA": C["green"],
            "LIMPIO":   C["green"], "SÓLIDO": C["green"],
            "NEUTRAL":  C["dim"],
            "PRECAUCIÓN": C["orange"],
            "ALERTA":   C["pink"],
        }.get(signal, C["dim"])
        return html.Div([
            html.Div(title, style={"fontSize": "0.60rem", "color": C["muted"],
                                   "letterSpacing": "0.10em", "marginBottom": "6px"}),
            html.Div(score_str, style={"fontSize": "1.6rem", "fontWeight": "700",
                                        "color": C["bright"], "lineHeight": "1",
                                        "marginBottom": "6px"}),
            html.Div(signal, style={"fontSize": "0.75rem", "fontWeight": "700",
                                    "color": sig_col, "marginBottom": "8px",
                                    "letterSpacing": "0.08em"}),
            html.Div(description, style={"fontSize": "0.68rem", "color": C["dim"],
                                          "lineHeight": "1.4"}),
        ], style={
            "background": C["panel"],
            "border":     f"1px solid {sig_col}44",
            "borderTop":  f"3px solid {sig_col}",
            "borderRadius": "3px", "padding": "14px 16px",
            "flex": "1", "minWidth": "200px",
        })

    a_ratio = accruals.get("ratio")
    p_score = piotroski.get("score")
    m_score = beneish.get("m_score")

    cards = html.Div([
        _model_card("ACCRUALS RATIO  (Sloan 1996)",
            f"{a_ratio:+.3f}" if a_ratio is not None else "—",
            accruals.get("signal", "NEUTRAL"),
            accruals.get("quality", "Sin datos"), overall_color),
        _model_card("PIOTROSKI F-SCORE  (2000)",
            f"{p_score}/9" if p_score is not None else "—",
            piotroski.get("signal_overall", "NEUTRAL"),
            piotroski.get("interpretation", "Sin datos"), overall_color),
        _model_card("BENEISH M-SCORE  (1999)",
            f"{m_score:.2f}" if m_score is not None else "—",
            beneish.get("signal", "NEUTRAL"),
            beneish.get("risk_level", "Sin datos"), overall_color),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
              "marginBottom": "24px"})

    # ── Piotroski detalle ─────────────────────────────────────────────────────
    p_signals = piotroski.get("signals", {})
    groups = [
        ("RENTABILIDAD", ["F1_roa_positive","F2_cfo_positive","F3_roa_improving","F4_accrual_quality"]),
        ("APALANCAMIENTO / LIQUIDEZ", ["F5_leverage_falling","F6_liquidity_improving","F7_no_dilution"]),
        ("EFICIENCIA OPERATIVA", ["F8_margin_improving","F9_asset_turnover"]),
    ]
    p_rows = []
    for group_label, keys in groups:
        p_rows.append(html.Tr([html.Td(group_label, colSpan=3,
            style={"color": C["muted"], "fontSize": "0.62rem",
                   "letterSpacing": "0.10em", "paddingTop": "12px",
                   "paddingBottom": "4px", "fontWeight": "600"})]))
        for k in keys:
            sig    = p_signals.get(k, {})
            passed = sig.get("pass", False)
            col    = C["green"] if passed else C["pink"]
            p_rows.append(html.Tr([
                html.Td("✓" if passed else "✗",
                        style={"color": col, "fontWeight": "700",
                               "fontSize": "0.85rem", "width": "28px"}),
                html.Td(sig.get("label", k),
                        style={"color": C["text"], "fontSize": "0.75rem"}),
                html.Td(sig.get("detail", "—"),
                        style={"color": C["dim"], "fontSize": "0.72rem",
                               "textAlign": "right"}),
            ], style={"borderBottom": f"1px solid {C['border']}22"}))

    piotroski_block = html.Div([
        section_hdr_div(f"PIOTROSKI F-SCORE  —  {p_score or '?'}/9"),
        html.Div(html.Table(html.Tbody(p_rows), className="fin-table"),
                 style={"maxWidth": "560px"}),
        html.Div(piotroski.get("note",""), style={
            "fontSize":"0.65rem","color":C["muted"],"marginTop":"8px","maxWidth":"560px"}),
    ], style={"marginBottom":"24px"})

    # ── Beneish detalle ───────────────────────────────────────────────────────
    b_comps = beneish.get("components", {})
    b_rows  = []
    for var_name, comp in b_comps.items():
        flagged = comp.get("flag", False)
        val_str = f"{comp['value']:.4f}" if comp.get("value") is not None else "—"
        flag_col = C["orange"] if flagged else C["dim"]
        b_rows.append(html.Tr([
            html.Td(html.Span("⚑" if flagged else "", style={"color":flag_col,"fontSize":"0.85rem"}),
                    style={"width":"24px"}),
            html.Td(var_name, style={"color":C["text"],"fontSize":"0.75rem","fontWeight":"600","width":"80px"}),
            html.Td(comp.get("label",""), style={"color":C["dim"],"fontSize":"0.72rem"}),
            html.Td(val_str, style={"color":flag_col if flagged else C["text"],
                                    "fontSize":"0.75rem","textAlign":"right",
                                    "fontWeight":"600" if flagged else "400"}),
            html.Td(comp.get("note",""), style={"color":C["muted"],"fontSize":"0.65rem","paddingLeft":"12px"}),
        ], style={"borderBottom": f"1px solid {C['border']}22"}))

    m_color = (C["pink"]   if (m_score and m_score > -1.78) else
               C["orange"] if (m_score and m_score > -2.22) else C["green"])

    beneish_block = html.Div([
        section_hdr_div(f"BENEISH M-SCORE  —  {m_score:.2f}" if m_score else "BENEISH M-SCORE"),
        html.Div([
            html.Span("M-Score: ", style={"color":C["dim"],"fontSize":"0.78rem"}),
            html.Span(f"{m_score:.4f}" if m_score else "—",
                      style={"color":m_color,"fontWeight":"700","fontSize":"0.85rem","marginRight":"16px"}),
            html.Span("Umbral: -1.78  ", style={"color":C["muted"],"fontSize":"0.72rem"}),
            html.Span("SOBRE UMBRAL — revisar" if (m_score and m_score > -1.78) else "BAJO UMBRAL",
                      style={"color":m_color,"fontSize":"0.72rem","fontWeight":"600"}),
        ], style={"marginBottom":"12px"}),
        html.Div(html.Table([
            html.Thead(html.Tr([
                html.Th("",style={"width":"24px"}), html.Th("Var."),
                html.Th("Descripción"),
                html.Th("Valor",style={"textAlign":"right"}), html.Th("Interpretación"),
            ])),
            html.Tbody(b_rows),
        ], className="fin-table"), style={"overflowX":"auto"}),
        html.Div(beneish.get("note",""), style={"fontSize":"0.65rem","color":C["muted"],"marginTop":"8px"}),
    ], style={"marginBottom":"24px"})

    # ── Accruals detalle ──────────────────────────────────────────────────────
    accruals_block = html.Div([
        section_hdr_div("ACCRUALS RATIO  (NI - CFO) / Activos promedio"),
        html.Div([
            kpi_block("NI TTM",        fmt(accruals.get("ni_ttm"))),
            kpi_block("CFO (aprox.)",  fmt(accruals.get("cfo"))),
            kpi_block("FCF TTM",       fmt(accruals.get("fcf_ttm"))),
            kpi_block("Activos prom.", fmt(accruals.get("avg_total_assets"))),
            kpi_block("Ratio",
                f"{a_ratio:+.4f}" if a_ratio is not None else "—",
                color=C["green"]  if (a_ratio or 0) < 0    else
                      C["orange"] if (a_ratio or 0) < 0.25 else C["pink"]),
        ], style={"display":"flex","gap":"10px","flexWrap":"wrap","marginBottom":"8px"}),
        html.Div(accruals.get("note",""),
                 style={"fontSize":"0.65rem","color":C["muted"]}),
    ], style={"marginBottom":"24px"})

    insiders_block = _render_insider_block(tk)

    return html.Div([banner, cards, piotroski_block, beneish_block, accruals_block, insiders_block])


# ─────────────────────────────────────────────────────────────────────────────
# Tab: ENTRADA — Precio de entrada sugerido
# ─────────────────────────────────────────────────────────────────────────────

def render_tab_entrada(tk: str, cur: dict, summ: dict, mets: dict, raw: dict, score_row: dict):
    """
    Análisis de precio de entrada: 4 señales independientes con semáforo
    (VERDE / NARANJA / ROJO) y rangos de precio objetivo.
    """
    cur_price = cur.get("share_price") or cur.get("price") or cur.get("last_price") or 0.0
    try:
        cur_price = float(cur_price)
    except Exception:
        cur_price = 0.0

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _signal_dot(color):
        colors_map = {
            "VERDE":   C["green"],
            "NARANJA": C["orange"],
            "ROJO":    C["pink"],
            "GRIS":    C["muted"],
        }
        c = colors_map.get(color, C["muted"])
        return html.Span(style={
            "display": "inline-block",
            "width": "9px", "height": "9px",
            "borderRadius": "50%",
            "background": c,
            "marginRight": "8px",
            "verticalAlign": "middle",
            "flexShrink": "0",
        })

    def _signal_badge(color, label):
        colors_map = {
            "VERDE":   (C["green"],  "#0A1A10"),
            "NARANJA": (C["orange"], "#1A0E05"),
            "ROJO":    (C["pink"],   "#1A0510"),
            "GRIS":    (C["muted"],  "#090D1A"),
        }
        bg, fg = colors_map.get(color, (C["muted"], "#090D1A"))
        return html.Span(label, style={
            "background": bg, "color": fg,
            "borderRadius": "3px", "padding": "2px 8px",
            "fontSize": "0.65rem", "fontWeight": "700",
            "letterSpacing": "0.08em",
        })

    def _signal_card(title, signal_color, headline, details, price_targets=None):
        sig_colors_map = {
            "VERDE":   C["green"],
            "NARANJA": C["orange"],
            "ROJO":    C["pink"],
            "GRIS":    C["muted"],
        }
        border_col = sig_colors_map.get(signal_color, C["muted"])
        children = [
            html.Div([
                _signal_dot(signal_color),
                html.Span(title, style={"fontSize": "0.62rem", "color": C["muted"],
                                        "letterSpacing": "0.10em", "fontWeight": "600"}),
                html.Span("  ", style={"flex": "1"}),
                _signal_badge(signal_color, signal_color),
            ], style={"display": "flex", "alignItems": "center",
                      "marginBottom": "8px"}),
            html.Div(headline, style={"fontSize": "0.82rem", "fontWeight": "600",
                                      "color": C["text"] if "text" in C else "#E8F0FF",
                                      "marginBottom": "6px"}),
            html.Div(details, style={"fontSize": "0.70rem", "color": C["dim"],
                                     "lineHeight": "1.7"}),
        ]
        if price_targets:
            children.append(price_targets)
        return html.Div(children, style={
            "background": C["panel"],
            "border": f"1px solid {border_col}44",
            "borderLeft": f"3px solid {border_col}",
            "borderRadius": "4px",
            "padding": "14px 16px",
            "flex": "1",
            "minWidth": "260px",
        })

    # ── Señal 1: DCF ──────────────────────────────────────────────────────────
    # El IV base está en scenarios["base"]["equity_value_per_share"] del run_dcf.
    # mets no contiene dcf pre-calculado — hay que correr run_dcf directamente.
    dcf_iv = None
    dcf_error_msg = None
    try:
        dcf_result = _get_dcf_cached(tk, raw, mets)
        dcf_iv = dcf_result.get("scenarios", {}).get("base", {}).get("equity_value_per_share")
        if dcf_iv is not None:
            dcf_iv = float(dcf_iv) or None
    except Exception as _dcf_err:
        dcf_error_msg = str(_dcf_err)

    if dcf_iv and dcf_iv > 0 and cur_price > 0:
        discount = (dcf_iv - cur_price) / dcf_iv * 100
        conservative = round(dcf_iv * 0.70, 2)   # 30% margen
        moderate     = round(dcf_iv * 0.80, 2)   # 20% margen
        aggressive   = round(dcf_iv * 0.90, 2)   # 10% margen

        if cur_price <= conservative:
            dcf_signal = "VERDE"
            dcf_headline = f"Precio actual ${cur_price:,.2f} — descuento del {discount:.1f}% vs valor intrínseco"
        elif cur_price <= moderate:
            dcf_signal = "VERDE"
            dcf_headline = f"Precio actual ${cur_price:,.2f} — dentro del rango de entrada moderado"
        elif cur_price <= aggressive:
            dcf_signal = "NARANJA"
            dcf_headline = f"Precio actual ${cur_price:,.2f} — margen de seguridad ajustado ({discount:.1f}%)"
        elif cur_price <= dcf_iv:
            dcf_signal = "NARANJA"
            dcf_headline = f"Precio actual ${cur_price:,.2f} — por debajo del IV pero sin margen de seguridad"
        else:
            dcf_signal = "ROJO"
            dcf_headline = f"Precio actual ${cur_price:,.2f} — por encima del valor intrínseco ({abs(discount):.1f}% prima)"

        targets_div = html.Div([
            html.Div("RANGOS DE ENTRADA (DCF)", style={
                "fontSize": "0.60rem", "color": C["muted"],
                "letterSpacing": "0.10em", "marginTop": "12px", "marginBottom": "6px",
            }),
            html.Div([
                html.Div([
                    html.Span("Conservador (−30%)", style={"fontSize": "0.65rem", "color": C["dim"], "flex": "1"}),
                    html.Span(f"≤ ${conservative:,.2f}", style={
                        "fontSize": "0.72rem", "fontWeight": "700",
                        "color": C["green"] if cur_price <= conservative else C["muted"],
                    }),
                ], style={"display": "flex", "justifyContent": "space-between",
                          "marginBottom": "4px"}),
                html.Div([
                    html.Span("Moderado (−20%)", style={"fontSize": "0.65rem", "color": C["dim"], "flex": "1"}),
                    html.Span(f"≤ ${moderate:,.2f}", style={
                        "fontSize": "0.72rem", "fontWeight": "700",
                        "color": C["green"] if cur_price <= moderate else C["muted"],
                    }),
                ], style={"display": "flex", "justifyContent": "space-between",
                          "marginBottom": "4px"}),
                html.Div([
                    html.Span("Agresivo (−10%)", style={"fontSize": "0.65rem", "color": C["dim"], "flex": "1"}),
                    html.Span(f"≤ ${aggressive:,.2f}", style={
                        "fontSize": "0.72rem", "fontWeight": "700",
                        "color": C["green"] if cur_price <= aggressive else C["muted"],
                    }),
                ], style={"display": "flex", "justifyContent": "space-between",
                          "marginBottom": "4px"}),
                html.Div([
                    html.Span("Valor intrínseco", style={"fontSize": "0.65rem", "color": C["dim"], "flex": "1"}),
                    html.Span(f"${dcf_iv:,.2f}", style={
                        "fontSize": "0.72rem", "fontWeight": "700", "color": C["blue"],
                    }),
                ], style={"display": "flex", "justifyContent": "space-between"}),
            ], style={
                "background": "#090D1A", "borderRadius": "3px",
                "padding": "8px 10px",
            }),
        ])
        dcf_details = f"IV calculado por DCF: ${dcf_iv:,.2f}  ·  Precio actual: ${cur_price:,.2f}"
    else:
        dcf_signal   = "GRIS"
        dcf_headline = "Valor intrínseco DCF no disponible"
        if dcf_error_msg:
            dcf_details = f"Error al calcular DCF: {dcf_error_msg}"
        else:
            dcf_details = "No hay suficientes datos de FCF para calcular el valor intrínseco."
        targets_div  = None

    card_dcf = _signal_card(
        "FUNDAMENTAL  //  DCF",
        dcf_signal, dcf_headline, dcf_details, targets_div,
    )

    # ── Señal 2: Valoración sectorial ─────────────────────────────────────────
    sec_signal   = "GRIS"
    sec_headline = "Datos de comparables sectoriales no disponibles"
    sec_details  = "Los comparables se construyen en background al iniciar. Intenta en unos segundos."
    sec_extra    = []

    if _sc:
        try:
            comp_result = _sc.get_percentiles(tk)
            if comp_result.get("has_data"):
                comp_metrics = comp_result.get("metrics", {})
                pe_pct  = comp_metrics.get("pe_ratio",   {}).get("percentile")
                pb_pct  = comp_metrics.get("pb_ratio",   {}).get("percentile")
                ev_pct  = comp_metrics.get("ev_ebitda",  {}).get("percentile")
                sector  = comp_result.get("sector", "")
                n_peers = comp_result.get("n_peers", 0)

                cheap_signals = sum(1 for p in [pe_pct, pb_pct, ev_pct]
                                    if p is not None and p <= 35)
                expensive_signals = sum(1 for p in [pe_pct, pb_pct, ev_pct]
                                        if p is not None and p >= 70)

                if cheap_signals >= 2:
                    sec_signal   = "VERDE"
                    sec_headline = f"Valoración atractiva vs sector — {cheap_signals}/3 múltiplos en cuartil inferior"
                elif expensive_signals >= 2:
                    sec_signal   = "ROJO"
                    sec_headline = f"Valoración elevada vs sector — {expensive_signals}/3 múltiplos en cuartil superior"
                else:
                    sec_signal   = "NARANJA"
                    sec_headline = "Valoración en línea con el sector — sin descuento claro"

                sec_details = f"Sector: {sector}  ·  {n_peers} peers comparables"

                def _pct_row(label, pct):
                    if pct is None:
                        return html.Div()
                    col = (C["green"] if pct <= 35 else
                           C["pink"]  if pct >= 70 else C["orange"])
                    bar_w = min(pct, 100)
                    return html.Div([
                        html.Div([
                            html.Span(label, style={"fontSize": "0.65rem",
                                                    "color": C["dim"], "flex": "1"}),
                            html.Span(f"P{pct:.0f}", style={"fontSize": "0.70rem",
                                                             "fontWeight": "700",
                                                             "color": col}),
                        ], style={"display": "flex", "justifyContent": "space-between",
                                  "marginBottom": "3px"}),
                        html.Div(style={"height": "4px", "background": C["border"],
                                        "borderRadius": "2px", "overflow": "hidden",
                                        "marginBottom": "6px"},
                                 children=html.Div(style={
                                     "width": f"{bar_w}%", "height": "100%",
                                     "background": col, "borderRadius": "2px",
                                 })),
                    ])

                sec_extra = [
                    html.Div("PERCENTIL EN EL SECTOR (menor = más barato)", style={
                        "fontSize": "0.60rem", "color": C["muted"],
                        "letterSpacing": "0.10em", "marginTop": "12px",
                        "marginBottom": "6px",
                    }),
                    html.Div([
                        _pct_row("P/E  (precio/ganancias)", pe_pct),
                        _pct_row("P/B  (precio/book)",      pb_pct),
                        _pct_row("EV/EBITDA",               ev_pct),
                    ], style={"background": "#090D1A", "borderRadius": "3px",
                              "padding": "8px 10px"}),
                ]
        except Exception as e:
            print(f"[render_tab_entrada] sector percentile rows error: {e}")

    sec_price_targets = html.Div(sec_extra) if sec_extra else None
    card_sector = _signal_card(
        "VALORACIÓN  //  SECTOR",
        sec_signal, sec_headline, sec_details, sec_price_targets,
    )

    # ── Señal 3: Técnico (RSI + SMA + 52w) ───────────────────────────────────
    tec_signal   = "GRIS"
    tec_headline = "Datos de precio histórico insuficientes"
    tec_details  = "Se necesitan al menos 14 meses de precios mensuales."
    tec_extra    = []

    try:
        from price_momentum import calc_momentum
        mom_result = calc_momentum(raw)
        if not mom_result.get("error"):
            lvls     = mom_result["price_levels"]
            rets     = mom_result["returns"]
            high_52w = lvls.get("high_52w")
            low_52w  = lvls.get("low_52w")
            pct_high = lvls.get("pct_from_high")
            ret_12_1 = rets.get("ret_12_1_pct")

            # RSI sobre precios mensuales
            spm = raw.get("historical_data", {}).get("share_price_monthly", [])
            spm_sorted = sorted(spm, key=lambda x: x.get("date", ""))
            prices_m = [float(e["close"]) for e in spm_sorted
                        if e.get("close") is not None]
            rsi_val = None
            if len(prices_m) >= 16:
                import pandas as pd
                s_prices = pd.Series(prices_m)
                rsi_val = _calc_rsi(s_prices, period=14)

            # SMA12 (proxy de tendencia)
            sma12 = None
            if len(prices_m) >= 12:
                sma12 = sum(prices_m[-12:]) / 12

            # Evaluación
            bullish = 0
            bearish = 0

            rsi_note = "RSI no disponible"
            if rsi_val is not None:
                if rsi_val <= 35:
                    rsi_note = f"RSI {rsi_val:.0f} — zona de sobreventa (oportunidad técnica)"
                    bullish += 1
                elif rsi_val >= 70:
                    rsi_note = f"RSI {rsi_val:.0f} — zona de sobrecompra (esperar corrección)"
                    bearish += 1
                else:
                    rsi_note = f"RSI {rsi_val:.0f} — zona neutral"

            sma_note = "SMA12 no disponible"
            if sma12 and cur_price > 0:
                dist_sma = (cur_price - sma12) / sma12 * 100
                if cur_price >= sma12:
                    sma_note = f"Precio sobre SMA12 (${sma12:,.2f}) — tendencia alcista (+{dist_sma:.1f}%)"
                    bullish += 1
                else:
                    sma_note = f"Precio bajo SMA12 (${sma12:,.2f}) — tendencia bajista ({dist_sma:.1f}%)"
                    bearish += 1

            range_note = "52w no disponible"
            if high_52w and low_52w and pct_high is not None:
                pos_in_range = (cur_price - low_52w) / (high_52w - low_52w) * 100 if high_52w != low_52w else 50
                range_note = f"Precio en {pos_in_range:.0f}% del rango 52w  ·  {pct_high:+.1f}% vs máximo"
                if pct_high <= -25:
                    bullish += 1
                elif pct_high >= -5:
                    bearish += 1

            if bullish >= 2:
                tec_signal   = "VERDE"
                tec_headline = f"Señales técnicas favorables — {bullish}/3 indicadores positivos"
            elif bearish >= 2:
                tec_signal   = "ROJO"
                tec_headline = f"Señales técnicas negativas — {bearish}/3 indicadores negativos"
            else:
                tec_signal   = "NARANJA"
                tec_headline = "Señales técnicas mixtas — sin dirección clara"

            tec_details = f"Precio actual: ${cur_price:,.2f}  ·  Ret. 12-1m: {ret_12_1:+.1f}%" if ret_12_1 else f"Precio actual: ${cur_price:,.2f}"

            def _tec_row(icon, note, positive=None):
                col = (C["green"] if positive is True else
                       C["pink"]  if positive is False else C["dim"])
                return html.Div([
                    html.Span(icon + "  ", style={"color": col, "fontWeight": "700"}),
                    html.Span(note, style={"fontSize": "0.68rem", "color": C["dim"]}),
                ], style={"marginBottom": "5px"})

            tec_extra = [
                html.Div("INDICADORES", style={
                    "fontSize": "0.60rem", "color": C["muted"],
                    "letterSpacing": "0.10em", "marginTop": "12px",
                    "marginBottom": "6px",
                }),
                html.Div([
                    _tec_row("▶", rsi_note,
                             True if (rsi_val or 50) <= 35 else (False if (rsi_val or 50) >= 70 else None)),
                    _tec_row("▶", sma_note,
                             True if (sma12 and cur_price >= sma12) else (False if sma12 else None)),
                    _tec_row("▶", range_note,
                             True if (pct_high is not None and pct_high <= -25) else
                             (False if (pct_high is not None and pct_high >= -5) else None)),
                ], style={"background": "#090D1A", "borderRadius": "3px",
                          "padding": "8px 10px"}),
            ]
    except Exception as _e:
        tec_details = f"Error calculando técnico: {_e}"

    tec_price_targets = html.Div(tec_extra) if tec_extra else None
    card_tec = _signal_card(
        "TÉCNICO  //  RSI + SMA + 52W",
        tec_signal, tec_headline, tec_details, tec_price_targets,
    )

    # ── Señal 4: Calidad ORION Score ──────────────────────────────────────────
    orion_score = score_row.get("score")
    orion_grade = score_row.get("grade", "?")

    if orion_score is not None:
        try:
            orion_score = float(orion_score)
        except Exception:
            orion_score = None

    if orion_score is None:
        qual_signal   = "GRIS"
        qual_headline = "Score ORION no calculado aún"
        qual_details  = "Busca el ticker para calcular el score automáticamente."
        qual_extra    = []
    elif orion_score >= 70:
        qual_signal   = "VERDE"
        qual_headline = f"Score ORION {orion_score:.1f} [{orion_grade}] — empresa de alta calidad"
        qual_details  = "Los fundamentales soportan la tesis de inversión."
        qual_extra    = []
    elif orion_score >= 50:
        qual_signal   = "NARANJA"
        qual_headline = f"Score ORION {orion_score:.1f} [{orion_grade}] — calidad moderada"
        qual_details  = "Revisar los pilares con puntuación más baja antes de entrar."
        qual_extra    = []
    else:
        qual_signal   = "ROJO"
        qual_headline = f"Score ORION {orion_score:.1f} [{orion_grade}] — calidad por debajo del umbral"
        qual_details  = "Los fundamentales son débiles — mayor riesgo de deterioro."
        qual_extra    = []

    if orion_score is not None:
        pillars = score_row.get("pillars", {})
        if isinstance(pillars, str):
            try:
                pillars = json.loads(pillars)
            except Exception:
                pillars = {}
        if pillars:
            pillar_labels = {
                "profitability": "Rentabilidad",
                "growth":        "Crecimiento",
                "balance":       "Balance",
                "valuation":     "Valoración",
                "consistency":   "Consistencia",
                "momentum":      "Momentum",
            }
            qual_extra = [
                html.Div("PILARES ORION", style={
                    "fontSize": "0.60rem", "color": C["muted"],
                    "letterSpacing": "0.10em", "marginTop": "12px",
                    "marginBottom": "6px",
                }),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Span(pillar_labels.get(k, k),
                                      style={"fontSize": "0.65rem", "color": C["dim"],
                                             "flex": "1"}),
                            html.Span(f"{v:.0f}",
                                      style={
                                          "fontSize": "0.70rem", "fontWeight": "700",
                                          "color": (C["green"] if v >= 60 else
                                                    C["orange"] if v >= 40 else C["pink"]),
                                      }),
                        ], style={"display": "flex", "justifyContent": "space-between",
                                  "marginBottom": "3px"}),
                        html.Div(style={"height": "4px", "background": C["border"],
                                        "borderRadius": "2px", "overflow": "hidden",
                                        "marginBottom": "6px"},
                                 children=html.Div(style={
                                     "width": f"{min(v, 100):.0f}%", "height": "100%",
                                     "background": (C["green"] if v >= 60 else
                                                    C["orange"] if v >= 40 else C["pink"]),
                                     "borderRadius": "2px",
                                 })),
                    ])
                    for k, v in pillars.items()
                    if isinstance(v, (int, float))
                ], style={"background": "#090D1A", "borderRadius": "3px",
                          "padding": "8px 10px"}),
            ]

    qual_price_targets = html.Div(qual_extra) if qual_extra else None
    card_qual = _signal_card(
        "CALIDAD  //  ORION SCORE",
        qual_signal, qual_headline, qual_details, qual_price_targets,
    )

    # ── Convicción global ─────────────────────────────────────────────────────
    signal_colors = [dcf_signal, sec_signal, tec_signal, qual_signal]
    greens  = sum(1 for s in signal_colors if s == "VERDE")
    reds    = sum(1 for s in signal_colors if s == "ROJO")
    grays   = sum(1 for s in signal_colors if s == "GRIS")
    actives = 4 - grays

    if actives == 0:
        conviction       = "Sin datos"
        conviction_col   = C["muted"]
        conviction_desc  = "No hay suficientes datos para evaluar el precio de entrada."
    elif greens >= 3:
        conviction       = "ALTA"
        conviction_col   = C["green"]
        conviction_desc  = f"{greens}/4 señales en verde — convergencia de señales: zona de entrada favorable."
    elif greens >= 2 and reds == 0:
        conviction       = "MODERADA"
        conviction_col   = C["green"]
        conviction_desc  = f"{greens}/4 señales en verde — entrada razonable con gestión de posición."
    elif reds >= 3:
        conviction       = "MUY BAJA"
        conviction_col   = C["pink"]
        conviction_desc  = f"{reds}/4 señales en rojo — precio probablemente elevado o empresa débil."
    elif reds >= 2:
        conviction       = "BAJA"
        conviction_col   = C["pink"]
        conviction_desc  = f"{reds}/4 señales negativas — esperar mejor punto de entrada."
    else:
        conviction       = "MIXTA"
        conviction_col   = C["orange"]
        conviction_desc  = "Señales contradictorias — no hay consenso claro. Evaluar caso a caso."

    conviction_banner = html.Div([
        html.Div([
            html.Div("CONVICCIÓN DE ENTRADA", style={
                "fontSize": "0.60rem", "color": C["muted"],
                "letterSpacing": "0.12em", "marginBottom": "6px",
            }),
            html.Div([
                html.Span(conviction, style={
                    "fontSize": "1.6rem", "fontWeight": "700",
                    "color": conviction_col, "marginRight": "16px",
                }),
                html.Span(conviction_desc, style={
                    "fontSize": "0.72rem", "color": C["dim"],
                    "alignSelf": "center",
                }),
            ], style={"display": "flex", "alignItems": "baseline"}),
        ], style={"flex": "1"}),
        html.Div([
            html.Div([
                html.Span(f"{greens}", style={"color": C["green"], "fontWeight": "700",
                                              "fontSize": "1.1rem"}),
                html.Span(" verde", style={"color": C["dim"], "fontSize": "0.68rem"}),
            ], style={"textAlign": "center"}),
            html.Div([
                html.Span(f"{reds}", style={"color": C["pink"], "fontWeight": "700",
                                            "fontSize": "1.1rem"}),
                html.Span(" rojo", style={"color": C["dim"], "fontSize": "0.68rem"}),
            ], style={"textAlign": "center"}),
        ], style={"display": "flex", "gap": "20px", "alignItems": "center"}),
    ], style={
        "display": "flex", "alignItems": "center",
        "justifyContent": "space-between",
        "background": C["panel"],
        "border": f"1px solid {conviction_col}44",
        "borderLeft": f"3px solid {conviction_col}",
        "borderRadius": "4px",
        "padding": "14px 20px",
        "marginBottom": "20px",
    })

    # ── Nota metodológica ─────────────────────────────────────────────────────
    nota = html.Div([
        html.Div("METODOLOGÍA", style={"fontSize": "0.60rem", "color": C["muted"],
                                        "letterSpacing": "0.10em", "marginBottom": "8px"}),
        html.Div([
            html.Div("Las 4 señales son independientes y complementarias. "
                     "Una sola señal no es suficiente para decidir — busca convergencia.",
                     style={"fontSize": "0.70rem", "color": C["dim"], "marginBottom": "5px"}),
            html.Div("La señal técnica es un indicador de timing, no de valor. "
                     "La señal de calidad es el filtro más importante: "
                     "no entrar en empresas con Score < 50 salvo tesis muy específica.",
                     style={"fontSize": "0.70rem", "color": C["dim"]}),
        ]),
    ], style={
        "background": C["panel"], "border": f"1px solid {C['border']}",
        "borderRadius": "4px", "padding": "14px 16px",
        "marginTop": "4px",
    })

    insiders_block = _render_insider_block(tk)

    return html.Div([
        conviction_banner,
        html.Div([card_dcf, card_sector], style={
            "display": "flex", "gap": "14px", "flexWrap": "wrap",
            "marginBottom": "14px",
        }),
        html.Div([card_tec, card_qual], style={
            "display": "flex", "gap": "14px", "flexWrap": "wrap",
            "marginBottom": "20px",
        }),
        nota,
        insiders_block,
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Tab: MOMENTUM
# ─────────────────────────────────────────────────────────────────────────────

def render_tab_momentum(raw: dict):
    """Pestaña de momentum de precio ajustado por riesgo."""
    try:
        from price_momentum import calc_momentum
        result = calc_momentum(raw)
    except Exception as e:
        return html.Div(f"Error calculando momentum: {e}",
                        style={"color": C["pink"], "padding": "20px"})

    if result.get("error"):
        return html.Div(result["error"],
                        style={"color": C["orange"], "padding": "20px",
                               "fontSize": "0.82rem"})

    signal  = result["signal"]
    trend   = result["trend"]
    score   = result["momentum_score"]
    desc    = result["description"]
    rets    = result["returns"]
    risk    = result["risk"]
    lvls    = result["price_levels"]
    subs    = result["sub_scores"]
    data    = result["data"]

    sig_col = {"POSITIVO": C["green"], "NEUTRAL": C["dim"],
               "NEGATIVO": C["pink"]}.get(signal, C["dim"])

    # ── Banner ────────────────────────────────────────────────────────────────
    banner = html.Div([
        html.Span("MOMENTUM  //  ", style={"color": sig_col, "fontWeight": "700",
                                            "fontSize": "0.78rem", "letterSpacing": "0.10em"}),
        html.Span(f"{trend}  ·  {desc}",
                  style={"color": C["dim"], "fontSize": "0.72rem"}),
    ], style={"borderLeft": f"3px solid {sig_col}", "paddingLeft": "12px",
              "marginBottom": "20px"})

    # ── Score + KPIs ──────────────────────────────────────────────────────────
    score_card = html.Div([
        html.Div("MOMENTUM SCORE", style={"fontSize": "0.60rem", "color": C["muted"],
                                           "letterSpacing": "0.10em", "marginBottom": "6px"}),
        html.Div(f"{score:.0f}", style={"fontSize": "2.8rem", "fontWeight": "700",
                                         "color": sig_col, "lineHeight": "1"}),
        html.Div("/ 100", style={"fontSize": "0.82rem", "color": C["dim"],
                                  "marginTop": "2px"}),
        # Barra de score
        html.Div(style={
            "height": "6px", "background": C["border"],
            "borderRadius": "3px", "marginTop": "10px",
            "overflow": "hidden",
        }, children=html.Div(style={
            "width": f"{score:.0f}%", "height": "100%",
            "background": sig_col, "borderRadius": "3px",
            "transition": "width 0.3s",
        })),
    ], style={
        "background": C["panel"], "border": f"2px solid {sig_col}",
        "borderRadius": "6px", "padding": "16px 20px",
        "minWidth": "160px", "flex": "0 0 auto",
    })

    def _ret_kpi(label, val, note=""):
        if val is None:
            return kpi_block(label, "—")
        col = C["green"] if val > 0 else C["pink"] if val < 0 else C["dim"]
        return html.Div([
            html.Div(label, style={"fontSize": "0.60rem", "color": C["muted"],
                                   "letterSpacing": "0.08em", "marginBottom": "4px"}),
            html.Div(f"{val:+.1f}%", style={"fontSize": "1.3rem", "fontWeight": "700",
                                              "color": col, "lineHeight": "1"}),
            html.Div(note, style={"fontSize": "0.62rem", "color": C["muted"],
                                   "marginTop": "3px"}),
        ], style={
            "background": C["panel"], "border": f"1px solid {C['border']}",
            "borderRadius": "4px", "padding": "10px 14px", "flex": "1", "minWidth": "100px",
        })

    ret_row = html.Div([
        score_card,
        html.Div([
            _ret_kpi("RET. 12-1M",  rets.get("ret_12_1_pct"), "señal principal"),
            _ret_kpi("RET. 6-1M",   rets.get("ret_6_1_pct"),  "señal media"),
            _ret_kpi("RET. 1M",     rets.get("ret_1m_pct"),   "reversión (inverso)"),
            _ret_kpi("RET. YTD",    rets.get("ret_ytd_pct"),  "año en curso"),
        ], style={"display": "flex", "gap": "10px", "flex": "1", "flexWrap": "wrap"}),
    ], style={"display": "flex", "gap": "14px", "marginBottom": "20px",
              "flexWrap": "wrap", "alignItems": "stretch"})

    # ── Riesgo ────────────────────────────────────────────────────────────────
    sharpe  = risk.get("sharpe_mom")
    vol_12m = risk.get("vol_12m_ann_pct")
    sh_col  = (C["green"] if (sharpe or 0) > 0.5
               else C["pink"] if (sharpe or 0) < -0.3 else C["dim"])

    risk_row = html.Div([
        kpi_block("VOL. 12M (ANUAL.)",
            f"{vol_12m:.1f}%" if vol_12m else "—", C["dim"]),
        kpi_block("SHARPE MOMENTUM",
            f"{sharpe:+.2f}" if sharpe is not None else "—", sh_col),
        kpi_block("52W HIGH",
            f"${lvls['high_52w']:,.2f}" if lvls.get("high_52w") else "—"),
        kpi_block("52W LOW",
            f"${lvls['low_52w']:,.2f}" if lvls.get("low_52w") else "—"),
        kpi_block("VS 52W HIGH",
            f"{lvls['pct_from_high']:+.1f}%" if lvls.get("pct_from_high") is not None else "—",
            C["pink"] if (lvls.get("pct_from_high") or 0) < -20 else C["dim"]),
    ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap",
              "marginBottom": "20px"})

    # ── Sub-scores ────────────────────────────────────────────────────────────
    def _sub_bar(label, val, note=""):
        if val is None:
            return html.Div()
        col = (C["green"] if val >= 60 else C["orange"] if val >= 40 else C["pink"])
        return html.Div([
            html.Div([
                html.Span(label, style={"fontSize": "0.68rem", "color": C["dim"],
                                        "flex": "1"}),
                html.Span(f"{val:.0f}/100", style={"fontSize": "0.72rem",
                                                    "color": col, "fontWeight": "600"}),
            ], style={"display": "flex", "justifyContent": "space-between",
                      "marginBottom": "4px"}),
            html.Div(style={
                "height": "5px", "background": C["border"],
                "borderRadius": "3px", "overflow": "hidden",
            }, children=html.Div(style={
                "width": f"{val:.0f}%", "height": "100%",
                "background": col, "borderRadius": "3px",
            })),
            html.Div(note, style={"fontSize": "0.60rem", "color": C["muted"],
                                   "marginTop": "3px"}),
        ], style={"marginBottom": "10px"})

    sub_scores_block = html.Div([
        section_hdr_div("COMPONENTES DEL SCORE"),
        html.Div([
            html.Div([
                _sub_bar("Ret. 12-1m (45%)", subs.get("sc_12_1"),
                         "señal principal de momentum"),
                _sub_bar("Ret. 6-1m (30%)",  subs.get("sc_6_1"),
                         "confirmación de horizonte medio"),
            ], style={"flex": "1", "minWidth": "220px"}),
            html.Div([
                _sub_bar("Reversión 1m (10%)", subs.get("sc_1m_inv"),
                         "alto = sin sobrecompra reciente"),
                _sub_bar("Sharpe mom. (15%)",  subs.get("sc_sharpe"),
                         "calidad ajustada por riesgo"),
            ], style={"flex": "1", "minWidth": "220px"}),
        ], style={"display": "flex", "gap": "24px", "flexWrap": "wrap"}),
    ], style={"marginBottom": "24px"})

    # ── Gráfico de precio 12 meses ────────────────────────────────────────────
    prices_12m = data.get("prices_12m", [])
    dates_12m  = data.get("dates_12m",  [])

    chart_div = html.Div()
    if len(prices_12m) >= 2:
        p_start = prices_12m[0]
        colors  = [C["green"] if p >= p_start else C["pink"] for p in prices_12m]

        fig = go.Figure()
        # Área de fondo
        fill_col = "rgba(84,184,139,0.08)" if prices_12m[-1] >= p_start                    else "rgba(200,43,140,0.08)"
        fig.add_trace(go.Scatter(
            x=dates_12m, y=prices_12m,
            mode="lines",
            fill="tozeroy",
            fillcolor=fill_col,
            line=dict(color=sig_col, width=2),
            name="Precio",
            hovertemplate="%{x}<br>$%{y:,.2f}<extra></extra>",
        ))
        # Línea de precio inicial (referencia)
        fig.add_hline(y=p_start, line_dash="dot",
                      line_color=C["muted"], line_width=1,
                      annotation_text=f"  hace 12m ${p_start:,.0f}",
                      annotation_font_color=C["muted"],
                      annotation_font_size=10)
        fig.update_layout(
            height=240,
            margin=dict(t=16, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="JetBrains Mono", color=C["dim"], size=11),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor=C["border"],
                       zeroline=False, tickprefix="$"),
            showlegend=False,
        )
        chart_div = html.Div([
            section_hdr_div(f"PRECIO 12 MESES  ·  {data.get('date_range', '')}"),
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
        ], style={"marginBottom": "20px"})

    # ── Nota interpretativa ───────────────────────────────────────────────────
    note = html.Div([
        html.Div("CÓMO INTERPRETAR", style={"fontSize": "0.60rem", "color": C["muted"],
                                             "letterSpacing": "0.10em",
                                             "marginBottom": "8px"}),
        html.Div([
            html.Div("El momentum de 12-1 meses excluye el último mes deliberadamente — "
                     "en el muy corto plazo hay reversión, no momentum.",
                     style={"fontSize": "0.70rem", "color": C["dim"],
                            "marginBottom": "6px"}),
            html.Div("Un score alto confirma que el mercado está reconociendo valor de forma "
                     "sostenida. Combínalo con el score fundamental de ORION: "
                     "empresa A+ con momentum positivo > empresa A+ con momentum negativo.",
                     style={"fontSize": "0.70rem", "color": C["dim"],
                            "marginBottom": "6px"}),
            html.Div("Momentum negativo no significa vender — significa que el mercado "
                     "todavía no confirmó la tesis. Puede ser una oportunidad o una señal "
                     "de que algo cambió en los fundamentales.",
                     style={"fontSize": "0.70rem", "color": C["dim"]}),
        ]),
    ], style={
        "background": C["panel"], "border": f"1px solid {C['border']}",
        "borderRadius": "4px", "padding": "14px 16px",
        "marginTop": "4px",
    })

    return html.Div([banner, ret_row, risk_row, sub_scores_block, chart_div, note])

_PILLAR_LABELS = {
    "profitability": "Rentabilidad",
    "growth":        "Crecimiento",
    "balance":       "Balance",
    "valuation":     "Valoración",
    "consistency":   "Consistencia",
}
_PILLAR_KEYS = list(_PILLAR_LABELS.keys())

_GRADE_COLORS = {
    "A+": ("#54B88B", "#0A1A10"),
    "A":  ("#54B88B", "#0A1A10"),
    "B":  ("#469DF6", "#091520"),
    "C":  ("#ED792F", "#1A0E05"),
    "D":  ("#C82B8C", "#1A0510"),
}

def _grade_badge(grade):
    bg, fg = _GRADE_COLORS.get(grade or "D", ("#3A4A6B", "#C8D8F0"))
    return html.Span(grade or "?", style={
        "background": bg, "color": fg,
        "borderRadius": "4px", "padding": "1px 7px",
        "fontSize": "0.72rem", "fontWeight": "700",
        "letterSpacing": "0.06em", "display": "inline-block",
    })

def _pilar_bar(val, key):
    colors = {
        "profitability": C["green"],
        "growth":        C["blue"],
        "balance":       C["purple"],
        "valuation":     C["orange"],
        "consistency":   "#54A8B8",
    }
    color = colors.get(key, C["dim"])
    pct   = float(val) if val is not None else 0.0
    return html.Div([
        html.Div(style={
            "height": "4px", "background": C["border"],
            "borderRadius": "2px", "overflow": "hidden", "flex": "1",
        }, children=html.Div(style={
            "width": f"{pct:.0f}%", "height": "100%",
            "background": color, "borderRadius": "2px",
        })),
        html.Span(
            f"{pct:.0f}" if val is not None else "—",
            style={"fontSize": "0.68rem", "color": color if val else C["muted"],
                   "minWidth": "28px", "textAlign": "right", "marginLeft": "6px"},
        ),
    ], style={"display": "flex", "alignItems": "center"})

def _delta_span(delta):
    if delta is None or delta == 0:
        return html.Span("—", style={"color": C["muted"], "fontSize": "0.72rem"})
    color = C["green"] if delta > 0 else C["pink"]
    return html.Span(f"{'+'if delta>0 else ''}{delta:.1f}", style={
        "color": color, "fontSize": "0.72rem", "fontWeight": "600"
    })

def _fmt_mktcap(v):
    if v is None: return "—"
    if v >= 1e12: return f"${v/1e12:.1f}T"
    if v >= 1e9:  return f"${v/1e9:.0f}B"
    if v >= 1e6:  return f"${v/1e6:.0f}M"
    return f"${v:,.0f}"


def _compare_btn(ticker, already_loaded, btn_type):
    """Botón ⇄ para agregar ticker al análisis comparativo."""
    color   = C["green"] if already_loaded else C["blue"]
    opacity = "0.5"      if already_loaded else "1"
    title   = "Ya está en el análisis" if already_loaded else "Agregar al análisis"
    # SVG: flecha izquierda + flecha derecha centradas
    svg = (
        "data:image/svg+xml;charset=utf-8,"
        "%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='12' viewBox='0 0 16 12'%3E"
        f"%3Cg stroke='{color.replace('#','%23')}' stroke-width='1.5' fill='none' "
        "stroke-linecap='round' stroke-linejoin='round'%3E"
        # flecha derecha (arriba)
        "%3Cline x1='1' y1='3' x2='12' y2='3'/%3E"
        "%3Cpolyline points='9,1 12,3 9,5'/%3E"
        # flecha izquierda (abajo)
        "%3Cline x1='15' y1='9' x2='4' y2='9'/%3E"
        "%3Cpolyline points='7,7 4,9 7,11'/%3E"
        "%3C/g%3E%3C/svg%3E"
    )
    return html.Div(
        html.Img(src=svg, style={"width":"16px","height":"12px",
                                  "display":"block","pointerEvents":"none"}),
        id={"type": btn_type, "ticker": ticker},
        n_clicks=0,
        title=title,
        style={
            "width": "28px", "height": "28px",
            "display": "flex", "alignItems": "center", "justifyContent": "center",
            "cursor": "pointer" if not already_loaded else "default",
            "opacity": opacity,
            "borderRadius": "4px",
            "flexShrink": "0",
        },
    )

def _screener_row(row, expanded, rank, wl_set=None, loaded_set=None):
    tk      = row.get("ticker", "")
    score   = row.get("score")
    grade   = row.get("grade", "D")
    sector  = row.get("sector") or "—"
    company = row.get("name") or row.get("company") or tk
    price   = row.get("price")
    mktcap  = row.get("market_cap")
    delta   = row.get("score_delta")
    pillar  = row.get("pillar") or {}
    mom     = row.get("momentum") or {}
    is_exp  = tk in expanded
    in_wl   = tk in (wl_set or set())
    loaded  = tk in (loaded_set or set())

    # Momentum display
    mom_score = mom.get("momentum_score")
    mom_signal = mom.get("signal", "NEUTRAL")
    mom_ret   = (mom.get("returns") or {}).get("ret_12_1_pct")
    mom_pct   = (mom.get("percentiles") or {}).get("momentum_score")
    mom_col   = {"POSITIVO": C["green"], "NEGATIVO": C["pink"],
                 "NEUTRAL":  C["muted"]}.get(mom_signal, C["muted"])
    if mom_score is not None:
        mom_str  = f"{mom_score:.0f}"
        mom_detail = f"P{mom_pct:.0f}" if mom_pct is not None else ""
    else:
        mom_str, mom_detail = "—", ""

    main_row = html.Div([
        html.Div(str(rank), style={
            "width": "28px", "minWidth": "28px", "color": C["muted"],
            "fontSize": "0.68rem", "textAlign": "right", "paddingRight": "8px",
        }),
        html.Div([
            html.Span(tk, className="scr-tk", style={
                "color": C["bright"], "fontWeight": "700",
                "fontSize": "0.85rem", "letterSpacing": "0.06em",
            }),
            html.Span(f"  {company[:22]}", className="scr-name", style={
                "color": C["dim"], "fontSize": "0.68rem",
            }),
        ] + ([html.Span("DESLISTADO", title="Yahoo dejó de reportar precio para este ticker", style={
                "marginLeft": "6px", "fontSize": "0.55rem", "fontWeight": "700",
                "letterSpacing": "0.06em", "color": C["orange"],
                "border": f"1px solid {C['orange']}", "borderRadius": "3px",
                "padding": "0 4px", "verticalAlign": "middle",
            })] if row.get("status") == "delisted" else []),
           id={"type": "screener-ticker-link", "ticker": tk},
           n_clicks=0,
           title=f"Ver análisis de {tk}",
           className="screener-ticker-link",
           style={"flex": "1.2", "minWidth": "0", "overflow": "hidden",
                  "whiteSpace": "nowrap", "textOverflow": "ellipsis"}),
        html.Div(sector[:18], style={
            "flex": "0.7", "minWidth": "0", "color": C["dim"], "fontSize": "0.68rem",
            "overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap",
        }),
        html.Div(
            f"{score:.1f}" if score is not None else "—",
            style={"width": "48px", "textAlign": "right",
                   "color": C["bright"], "fontWeight": "600", "fontSize": "0.85rem"},
        ),
        html.Div(_grade_badge(grade), style={"width": "40px", "textAlign": "center"}),
        html.Div(_delta_span(delta),  style={"width": "48px", "textAlign": "right"}),
        html.Div(
            f"${price:.2f}" if price else "—",
            style={"width": "64px", "textAlign": "right",
                   "color": C["text"], "fontSize": "0.72rem"},
        ),
        html.Div(
            _fmt_mktcap(mktcap),
            style={"width": "60px", "textAlign": "right",
                   "color": C["dim"], "fontSize": "0.72rem"},
        ),
        # Momentum score + percentil
        html.Div([
            html.Div(mom_str, style={
                "color": mom_col, "fontWeight": "600",
                "fontSize": "0.78rem", "lineHeight": "1",
            }),
            html.Div(mom_detail, style={
                "color": C["muted"], "fontSize": "0.60rem", "lineHeight": "1",
            }),
        ], style={"width": "52px", "textAlign": "right"}),
        # Estrella watchlist
        html.Span(
            "★",
            id={"type": "wl-star-screener", "ticker": tk},
            n_clicks=0,
            title="Agregar a Watchlist",
            style={
                "width": "24px", "textAlign": "center",
                "fontSize": "1.3rem", "cursor": "pointer",
                "color": C["blue"] if in_wl else C["muted"],
                "opacity": "1" if in_wl else "0.4",
                "userSelect": "none",
                "lineHeight": "1",
            },
        ),
        html.Div(
            "▲" if is_exp else "▼",
            id=f"scr-xbtn-{tk}",
            style={
                "width": "24px", "textAlign": "center",
                "color": C["blue"] if is_exp else C["muted"],
                "cursor": "pointer", "fontSize": "0.65rem",
                "userSelect": "none",
            },
        ),
        html.Span(
            "✕",
            id={"type": "screener-delete-btn", "ticker": tk},
            n_clicks=0,
            title="Eliminar ticker de la DB",
            style={
                "width": "22px", "textAlign": "center",
                "fontSize": "0.80rem", "cursor": "pointer",
                "color": C["muted"], "opacity": "0.45",
                "userSelect": "none", "lineHeight": "1",
            },
        ),
    ], style={
        "display": "flex", "alignItems": "center",
        "padding": "8px 0", "borderBottom": f"1px solid {C['border']}", "gap": "4px",
    })

    expand_row = html.Div([
        html.Div(style={"width": "28px", "minWidth": "28px"}),
        html.Div([
            html.Div([
                html.Div(_PILLAR_LABELS[k], style={
                    "color": C["dim"], "fontSize": "0.65rem", "marginBottom": "4px",
                }),
                _pilar_bar(pillar.get(k), k),
            ], style={"flex": "1", "minWidth": "80px"})
            for k in _PILLAR_KEYS
        ], style={
            "display": "flex", "gap": "16px", "flex": "1",
            "flexWrap": "wrap", "padding": "8px 0 10px 0",
        }),
    ], id=f"scr-xpnl-{tk}",
       style={
           "display": "flex" if is_exp else "none",
           "borderBottom": f"1px solid {C['border']}",
           "background": "#0A0F1E", "paddingLeft": "4px",
       })

    return html.Div([main_row, expand_row])


def _TABLE_HEADER():
    col = lambda label, w, align="right": html.Div(label, style={
        "width": w, "color": C["muted"], "fontSize": "0.65rem",
        "letterSpacing": "0.08em", "textAlign": align,
    })
    return html.Div([
        html.Div("#",      style={"width":"28px","minWidth":"28px","color":C["muted"],"fontSize":"0.65rem","textAlign":"right","paddingRight":"8px"}),
        html.Div("TICKER", style={"flex":"1.2","color":C["muted"],"fontSize":"0.65rem","letterSpacing":"0.08em"}),
        html.Div("SECTOR", style={"flex":"0.7","color":C["muted"],"fontSize":"0.65rem","letterSpacing":"0.08em"}),
        col("SCORE",   "48px"),
        col("GRADO",   "40px", "center"),
        col("VS ANT.", "48px"),
        col("PRECIO",  "64px"),
        col("MKT CAP", "60px"),
        col("MOM.",    "52px"),
        html.Div("★", style={"width":"24px","color":C["muted"],"fontSize":"0.65rem","textAlign":"center"}),
        html.Div("",  style={"width":"24px"}),
        html.Div("✕", style={"width":"22px","color":C["muted"],"fontSize":"0.60rem","textAlign":"center"}),
    ], style={
        "display": "flex", "alignItems": "center",
        "padding": "0 0 6px 0", "borderBottom": f"2px solid {C['border']}",
        "gap": "4px", "marginBottom": "2px",
    })


def _build_screener_table(expanded_tickers, grade_filter="TODOS", sector_filter="TODOS",
                          cap_filter="main", page=0, page_size=50):
    """Genera el html.Div con la tabla paginada desde la DB."""
    _t0 = time.time()
    expanded = set(expanded_tickers or [])
    rows     = _get_scores_cached()
    print(f"[screener] scores_cached: {time.time()-_t0:.2f}s  ({len(rows)} rows)")

    if not rows:
        _screener_state["total"] = 0
        _screener_state["total_pages"] = 1
        return html.Div(
            "Sin resultados — corre el screener para empezar.",
            style={"color": C["muted"], "padding": "48px 0",
                   "textAlign": "center", "fontSize": "0.78rem"},
        )

    if not _screener_show_delisted:
        rows = [r for r in rows if r.get("status") != "delisted"]

    if grade_filter and grade_filter != "TODOS":
        rows = [r for r in rows if (r.get("grade") or "") == grade_filter]

    if sector_filter and sector_filter != "TODOS":
        rows = [r for r in rows if (r.get("sector") or "") == sector_filter]

    if cap_filter == "smallcap":
        rows = [r for r in rows
                if get_cap_tier(r.get("market_cap")) in ("small_cap", "micro_cap")]

    if not rows:
        _screener_state["total"] = 0
        _screener_state["total_pages"] = 1
        return html.Div(
            "Sin resultados con los filtros aplicados.",
            style={"color": C["muted"], "padding": "48px 0",
                   "textAlign": "center", "fontSize": "0.78rem"},
        )

    total_rows  = len(rows)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    page        = max(0, min(page, total_pages - 1))
    _screener_state["total"]       = total_rows
    _screener_state["total_pages"] = total_pages
    page_rows   = rows[page * page_size : (page + 1) * page_size]
    page_offset = page * page_size  # para el número de fila (#)

    tks          = [r["ticker"] for r in rows]
    tks_page      = [r["ticker"] for r in page_rows]
    ph_page       = ",".join("?" * len(tks_page))
    _t1 = time.time()
    price_map    = _dm.get_latest_prices(tks_page)
    print(f"[screener] prices: {time.time()-_t1:.2f}s")

    # Momentum batch — usa share_price_monthly ya en DB, sin llamadas API
    # Cache de 5 min para evitar deserializar raw_json en cada re-render/poll.
    # Llena el cache con todos los tickers para que las páginas siguientes sean rápidas.
    try:
        from price_momentum import calc_momentum, calc_momentum_percentiles
        _MOMENTUM_TTL = 300  # segundos
        now = time.time()
        momentum_raw = {}
        with _momentum_lock:
            tks_miss = [tk for tk in tks
                        if tk not in _momentum_cache
                        or now - _momentum_cache[tk][0] > _MOMENTUM_TTL]
        if tks_miss:
            miss_ph   = ",".join("?" * len(tks_miss))
            snap_rows = _dm.conn.execute(
                f"""SELECT ticker, raw_json FROM metrics_snapshot
                    WHERE ticker IN ({miss_ph})
                    GROUP BY ticker""",
                tks_miss,
            ).fetchall()
            new_entries = {}
            for sr in snap_rows:
                try:
                    raw_d  = json.loads(sr["raw_json"])
                    result = calc_momentum(raw_d)
                    new_entries[sr["ticker"]] = (now, result)
                except Exception as e:
                    print(f"[screener] calc_momentum({sr['ticker']}) error: {e}")
            with _momentum_lock:
                _momentum_cache.update(new_entries)
        with _momentum_lock:
            for tk in tks_page:
                if tk in _momentum_cache:
                    momentum_raw[tk] = _momentum_cache[tk][1]
        if momentum_raw:
            momentum_raw = calc_momentum_percentiles(momentum_raw)
    except Exception:
        momentum_raw = {}
    print(f"[screener] momentum: {time.time()-_t1:.2f}s  (miss={len(tks_miss) if 'tks_miss' in dir() else '?'})")

    _t2 = time.time()
    prev_score_rows = _dm.conn.execute(
        f"""SELECT ticker, score
            FROM (
                SELECT ticker, score,
                       ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY score_date DESC) AS rn
                FROM scores_history
                WHERE ticker IN ({ph_page})
            )
            WHERE rn = 2""",
        tks_page,
    ).fetchall()
    prev_score_map = {r["ticker"]: r["score"] for r in prev_score_rows}

    for row in page_rows:
        tk         = row["ticker"]
        prev_score = prev_score_map.get(tk)
        row["score_delta"] = (row["score"] - prev_score) if prev_score is not None else None
        row["price"]       = price_map.get(tk, {}).get("price")
        row["market_cap"]  = price_map.get(tk, {}).get("market_cap")
        row["pillar"]      = {
            "profitability": row.get("pillar_profitability"),
            "growth":        row.get("pillar_growth"),
            "balance":       row.get("pillar_balance"),
            "valuation":     row.get("pillar_valuation"),
            "consistency":   row.get("pillar_consistency"),
        }
        row["momentum"] = momentum_raw.get(tk, {})

    print(f"[screener] score_delta+assembly: {time.time()-_t2:.2f}s")
    wl_set     = _dm.watchlist_tickers()
    _t3 = time.time()
    loaded_set = set()
    result = html.Div([_TABLE_HEADER()] + [
        _screener_row(r, expanded, page_offset + i + 1, wl_set, loaded_set)
        for i, r in enumerate(page_rows)
    ])
    print(f"[screener] component_build: {time.time()-_t3:.2f}s  TOTAL={time.time()-_t0:.2f}s")
    return result

def _last_run_str():
    row = _dm.conn.execute("SELECT MAX(score_date) FROM scores_history").fetchone()
    return f"Último run: {row[0]}" if row and row[0] else ""


def _page_info_text(page):
    t  = _screener_state["total"]
    tp = _screener_state["total_pages"]
    return f"Pág. {page + 1} / {tp}  ·  {t} tickers"


def _get_sectors_from_scores():
    """Retorna lista de sectores únicos con scores en DB."""
    rows = _dm.conn.execute(
        """SELECT DISTINCT m.sector FROM scores_history s
           JOIN ticker_meta m ON s.ticker=m.ticker
           WHERE m.sector IS NOT NULL ORDER BY m.sector"""
    ).fetchall()
    return [r["sector"] for r in rows if r["sector"]]


def _sector_dropdown(store_id, current_sector, sectors):
    """Dropdown de sector reutilizable para screener y watchlist."""
    options = [{"label": "Todos los sectores", "value": "TODOS"}] + \
              [{"label": s, "value": s} for s in sorted(sectors)]
    return dcc.Dropdown(
        id=store_id,
        options=options,
        value=current_sector or "TODOS",
        clearable=False,
        searchable=True,
        placeholder="Sector...",
        style={
            "width": "210px",
            "fontSize": "0.68rem",
            "fontFamily": "'JetBrains Mono', monospace",
        },
        className="orion-dropdown",
    )


_screener_lock        = threading.Lock()
_refresh_all_lock     = threading.Lock()
_last_poll_key        = None
_screener_view_cache  = None   # layout cacheado tras la primera visita
_momentum_cache: dict = {}
_momentum_lock        = threading.Lock()
_refresh_all_progress = {"done": 0, "total": 0, "current": ""}
_screener_show_delisted = False   # toggle "DESLISTADOS" del screener
_screener_state       = {"total": 0, "total_pages": 1}  # actualizado en cada build



def render_screener_view():
    """Vista screener con panel de configuración colapsable."""
    global _last_poll_key, _screener_view_cache
    _last_poll_key = None          # Fuerza rebuild en el próximo poll

    if _screener_view_cache is not None:
        return _screener_view_cache

    last_run = _last_run_str()
    sectors  = _get_sectors_from_scores()
    # Skeleton: la tabla se llena por callback tras render del layout
    table    = html.Div(
        "Cargando...",
        style={"color": C["muted"], "padding": "48px 0",
               "textAlign": "center", "fontSize": "0.78rem"},
    )

    universos = [
        ("sp500",       "S&P 500"),
        ("nasdaq100",   "Nasdaq 100"),
        ("dow30",       "Dow Jones"),
        ("russell2000", "Russell 2000"),
    ]

    # ── Contenido del panel de configuración ─────────────────────────────────
    config_content = html.Div([
        html.Div([
            html.Div("UNIVERSO", style={"fontSize":"0.6rem","color":C["muted"],
                                        "letterSpacing":"0.1em","marginBottom":"8px"}),
            html.Div([
                # Botones de índices estándar
                *[html.Button(label,
                    id={"type": "screener-universe-btn", "key": key},
                    n_clicks=0, className="screener-filter-btn",
                ) for key, label in universos],
                # Separador visual
                html.Span(style={
                    "width":"1px","background":C["border"],
                    "alignSelf":"stretch","margin":"0 4px","display":"inline-block",
                }),
                # Botón Personalizado — activa textarea + upload
                html.Button("✎  Personalizado",
                    id={"type": "screener-universe-btn", "key": "custom"},
                    n_clicks=0, className="screener-filter-btn",
                ),
            ], id="screener-universe-pills",
               style={"display":"flex","gap":"6px","flexWrap":"wrap","alignItems":"center"}),
        ], style={"marginBottom":"12px"}),

        # ── Bloque personalizado: visible solo cuando "custom" está activo ────
        html.Div([
            html.Div("TICKERS PERSONALIZADOS", style={
                "fontSize":"0.6rem","color":C["muted"],
                "letterSpacing":"0.1em","marginBottom":"4px",
            }),
            html.Div(
                "Ingresa uno o varios tickers. Se descargarán y analizarán con el "
                "scoring engine aunque no estén en la DB.",
                style={"fontSize":"0.62rem","color":C["muted"],"marginBottom":"8px"},
            ),
            html.Div([
                dcc.Textarea(id="screener-config-custom",
                    placeholder="AAPL, MSFT, GOOGL  ó  un solo ticker: NVDA",
                    style={"flex":"1","minHeight":"60px","background":C["bg"],
                           "border":f"1px solid {C['border']}","borderRadius":"4px",
                           "color":C["text"],"fontSize":"0.72rem",
                           "fontFamily":"'JetBrains Mono',monospace",
                           "padding":"6px 10px","outline":"none","resize":"vertical"}),
                html.Div([
                    dcc.Upload(id="screener-config-upload",
                        children=html.Div([
                            html.Div("📄", style={"fontSize":"1.2rem"}),
                            html.Div("CSV / TXT", style={"fontSize":"0.6rem",
                                     "color":C["muted"],"marginTop":"2px"}),
                        ]),
                        style={"width":"72px","height":"60px",
                               "border":f"1px dashed {C['border']}","borderRadius":"4px",
                               "cursor":"pointer","display":"flex","alignItems":"center",
                               "justifyContent":"center","flexDirection":"column",
                               "marginLeft":"8px"},
                        accept=".csv,.txt"),
                    html.Div(id="screener-upload-status",
                             style={"fontSize":"0.6rem","color":C["green"],"marginTop":"4px",
                                    "textAlign":"center","width":"72px","marginLeft":"8px"}),
                ], style={"display":"flex","flexDirection":"column","alignItems":"center"}),
            ], style={"display":"flex","alignItems":"flex-start"}),
        ], id="screener-custom-block", style={"display":"none","marginBottom":"16px"}),

        html.Div([
            html.Div([
                html.Div("TOP N CANDIDATOS", style={"fontSize":"0.6rem","color":C["muted"],
                                                     "letterSpacing":"0.1em","marginBottom":"6px"}),
                dcc.Input(id="screener-config-topn", type="number", value=100,
                          min=10, max=500, step=10, debounce=True,
                          style={"width":"80px","background":C["bg"],
                                 "border":f"1px solid {C['border']}","borderRadius":"4px",
                                 "color":C["text"],"fontSize":"0.72rem",
                                 "fontFamily":"'JetBrains Mono',monospace",
                                 "padding":"4px 8px","outline":"none"}),
            ], style={"marginRight":"32px"}),
            html.Div([
                html.Div("MARKET CAP MÍN.", style={"fontSize":"0.6rem","color":C["muted"],
                                                    "letterSpacing":"0.1em","marginBottom":"6px"}),
                dcc.Dropdown(id="screener-config-mktcap",
                    options=[{"label":"Sin filtro","value":0},
                             {"label":"$100M","value":100_000_000},
                             {"label":"$500M","value":500_000_000},
                             {"label":"$1B","value":1_000_000_000},
                             {"label":"$5B","value":5_000_000_000},
                             {"label":"$10B","value":10_000_000_000}],
                    value=1_000_000_000, clearable=False,
                    style={"width":"130px"}, className="orion-dropdown"),
            ]),
        ], style={"display":"flex","alignItems":"flex-end","marginBottom":"16px"}),
        # ── Botón CORRER dentro del panel ────────────────────────────────────
        html.Div(
            html.Button([
                html.Span("◉", style={"color": C["green"], "fontSize": "0.65rem",
                                       "marginRight": "6px"}),
                "CORRER SCREENER",
            ],
                id="screener-run-btn-inline",
                n_clicks=0,
                style={
                    "display": "flex", "alignItems": "center", "cursor": "pointer",
                    "background": f"rgba(84,184,139,0.20)",
                    "border": f"1px solid {C['green']}",
                    "borderRadius": "6px", "color": C["bright"],
                    "fontFamily": "'JetBrains Mono', monospace",
                    "fontSize": "0.72rem", "fontWeight": "700",
                    "letterSpacing": "0.10em", "padding": "8px 20px",
                },
            ),
            style={"display":"flex","justifyContent":"flex-end","marginTop":"4px"},
        ),
    ])



    # ── Sub-tab helper ───────────────────────────────────────────────────────
    def _subtab_btn(label, tab_id, active_id, color=None):
        is_active = (tab_id == active_id)
        c = color or C["blue"]
        return html.Button(label,
            id={"type": "screener-subtab-btn", "tab": tab_id},
            n_clicks=0,
            style={
                "cursor": "pointer",
                "background": f"rgba(70,157,246,0.18)" if is_active else "transparent",
                "border": f"1px solid {c}" if is_active else f"1px solid {C['border']}",
                "borderRadius": "4px", "color": c if is_active else C["muted"],
                "fontFamily": "'JetBrains Mono', monospace",
                "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.08em", "padding": "4px 14px",
            },
        )

    layout = html.Div([
        # ── Fila: título + última ejecución ─────────────────────────────────
        html.Div([
            html.Span("SCREENER", style={
                "fontSize": "0.75rem", "fontWeight": "700",
                "letterSpacing": "0.14em", "color": C["dim"],
            }),
            html.Span(id="screener-last-run", children=last_run, style={
                "fontSize": "0.65rem", "color": C["muted"], "marginLeft": "12px",
            }),
        ], style={"marginBottom": "8px"}),

        # ── Sub-tabs ─────────────────────────────────────────────────────────
        html.Div([
            _subtab_btn("LARGE / MID", "main",      "main"),
            _subtab_btn("SMALL CAPS",  "smallcap",  "main", color=C["purple"]),
        ], id="screener-subtab-bar",
           style={"display": "flex", "gap": "6px", "marginBottom": "12px"}),

        # ── Botones CONFIG + ACTUALIZAR TODO ─────────────────────────────────
        html.Div([
            html.Button("⚙  CONFIG",
                id="screener-config-toggle-inline",
                n_clicks=0,
                style={
                    "cursor": "pointer",
                    "background": "rgba(180,180,180,0.15)",
                    "border": f"1px solid {C['border']}",
                    "borderRadius": "4px", "color": C["dim"],
                    "fontFamily": "'JetBrains Mono', monospace",
                    "fontSize": "0.65rem", "fontWeight": "600",
                    "letterSpacing": "0.08em", "padding": "4px 12px",
                },
            ),
            html.Button("↻  ACTUALIZAR TODO",
                id="screener-refresh-all-btn-inline",
                n_clicks=0,
                style={
                    "cursor": "pointer",
                    "background": f"rgba(70,157,246,0.15)",
                    "border": f"1px solid {C['blue']}",
                    "borderRadius": "4px", "color": C["blue"],
                    "fontFamily": "'JetBrains Mono', monospace",
                    "fontSize": "0.65rem", "fontWeight": "600",
                    "letterSpacing": "0.08em", "padding": "4px 12px",
                },
            ),
        ], style={"display": "flex", "gap": "8px", "marginBottom": "10px"}),

        # ── Panel de configuración (colapsable) ──────────────────────────────
        html.Div(id="screener-config-panel-inline",
                 children=config_content,
                 style={"display": "none"}),

        # ── Fila: filtro grados (izq) + filtro sector (der, en columna) ──────
        html.Div([
            # Lado izquierdo: grados (ocupa el espacio disponible)
            html.Div([
                html.Button(g,
                    id={"type": "screener-grade-filter", "grade": g},
                    n_clicks=0, className="screener-filter-btn",
                )
                for g in ["TODOS", "A+", "A", "B", "C", "D"]
            ] + [
                html.Button("DESLISTADOS", id="screener-delisted-toggle", n_clicks=0,
                    className="screener-filter-btn",
                    title="Mostrar/ocultar tickers que Yahoo dejó de reportar",
                    style={"marginLeft": "10px", "opacity": "0.55"}),
            ], style={"display": "flex", "gap": "6px", "alignItems": "center",
                      "flexWrap": "wrap"}),

            # Lado derecho: sector debajo de los grados (columna)
            html.Div([
                _sector_dropdown("screener-sector-dropdown", "TODOS", sectors),
            ], style={"display": "flex", "flexDirection": "column",
                      "alignItems": "flex-end", "gap": "6px"}),
        ], style={
            "display": "flex", "justifyContent": "space-between",
            "alignItems": "flex-start", "marginBottom": "14px",
        }),

        # ── Buscador ──────────────────────────────────────────────────────────
        dcc.Input(
            id="screener-search-input",
            placeholder="Buscar ticker o empresa…",
            debounce=False,
            value="",
            style={
                "width": "100%", "background": C["panel"],
                "border": f"1px solid {C['border']}", "borderRadius": "3px",
                "color": C["text"], "fontSize": "0.75rem",
                "padding": "6px 10px", "marginBottom": "12px",
                "outline": "none", "boxSizing": "border-box",
                "fontFamily": "'JetBrains Mono', monospace",
            },
        ),

        html.Div(id="screener-status", style={
            "fontSize": "0.68rem", "color": C["dim"],
            "marginBottom": "12px", "minHeight": "18px",
        }),
        html.Div(id="screener-table", children=table),
        html.Div([
            html.Button("← Anterior", id="screener-prev-btn", n_clicks=0, style={
                "background": "none", "border": f"1px solid {C['border']}",
                "color": C["muted"], "fontSize": "0.68rem", "padding": "4px 10px",
                "cursor": "pointer", "borderRadius": "3px",
                "fontFamily": "'JetBrains Mono', monospace",
            }),
            html.Span(id="screener-page-info", style={
                "fontSize": "0.68rem", "color": C["dim"],
                "fontFamily": "'JetBrains Mono', monospace",
            }),
            html.Button("Siguiente →", id="screener-next-btn", n_clicks=0, style={
                "background": "none", "border": f"1px solid {C['border']}",
                "color": C["muted"], "fontSize": "0.68rem", "padding": "4px 10px",
                "cursor": "pointer", "borderRadius": "3px",
                "fontFamily": "'JetBrains Mono', monospace",
            }),
        ], style={
            "display": "flex", "alignItems": "center", "justifyContent": "center",
            "gap": "16px", "padding": "14px 0 4px 0",
        }),
    ], style={"padding": "4px 0", "maxWidth": "900px", "margin": "0 auto"})
    _screener_view_cache = layout
    return layout


# Poblar el contenedor persistente ahora que render_screener_view está definida.
# El módulo ya está completamente cargado en este punto.
_screener_ph.children = render_screener_view()
_last_navigate_build  = {"key": None}   # evita reconstruir tabla si no cambió nada


@app.callback(
    Output("screener-table",      "children",  allow_duplicate=True),
    Output("screener-last-run",   "children",  allow_duplicate=True),
    Output("screener-page-info",  "children",  allow_duplicate=True),
    Output("store-screener-page", "data",      allow_duplicate=True),
    Input("store-active-view",        "data"),
    State("store-screener-grade",     "data"),
    State("store-screener-sector",    "data"),
    State("store-screener-subtab",    "data"),
    prevent_initial_call="initial_duplicate",
)
def load_screener_on_navigate(active_view, grade_filter, sector_filter, subtab):
    """Llena la tabla al entrar al screener; salta si datos y filtros no cambiaron."""
    if active_view != "screener":
        return no_update, no_update, no_update, no_update
    last_run = _last_run_str()
    nav_key  = (last_run, grade_filter or "TODOS", sector_filter or "TODOS", subtab or "main",
                _screener_show_delisted)
    if nav_key == _last_navigate_build["key"]:
        return no_update, no_update, no_update, no_update
    _last_navigate_build["key"] = nav_key
    table = _build_screener_table([], grade_filter, sector_filter, subtab or "main", page=0)
    return table, last_run, _page_info_text(0), 0


@app.callback(
    Output("store-screener-trigger", "data"),
    Input("screener-run-btn",        "n_clicks"),
    Input("screener-run-btn-inline", "n_clicks"),
    State("store-screener-trigger",  "data"),
    prevent_initial_call=True,
)
def screener_btn_click(n_clicks, n_clicks_inline, current):
    total = (n_clicks or 0) + (n_clicks_inline or 0)
    print(f"[SCREENER BTN] total_clicks={total}")
    if not total:
        return no_update
    return (current or 0) + 1


# ── Pausar/reanudar poll según vista activa ───────────────────────────────────
@app.callback(
    Output("screener-poll", "disabled", allow_duplicate=True),
    Input("store-active-view", "data"),
    prevent_initial_call=True,
)
def toggle_poll_by_view(active_view):
    """Pausa el poll cuando el usuario sale del screener (evita trabajo innecesario en background)."""
    if active_view != "screener":
        return True   # pausar — no hay razón para correr en background
    return no_update  # al volver al screener, el estado lo maneja el botón CORRER


@app.callback(
    Output("screener-poll",         "disabled",  allow_duplicate=True),
    Output("store-screener-status", "data"),
    Input("store-screener-trigger", "data"),
    State("store-screener-config",  "data"),
    prevent_initial_call=True,
)
def start_screener(trigger, config):
    if not trigger:
        return no_update, no_update
    if not _screener_lock.acquire(blocking=False):
        return no_update, no_update  # ya hay un screener corriendo

    cfg          = config or {}
    universes    = cfg.get("universes") or ["sp500"]
    top_n        = int(cfg.get("top_n") or 100)
    min_mktcap   = float(cfg.get("min_mktcap") or 1_000_000_000)
    max_mktcap   = cfg.get("max_mktcap")
    custom_raw   = (cfg.get("custom_tickers") or "").strip()
    use_custom   = "custom" in universes and bool(custom_raw)

    effective_min = 0.0 if use_custom else min_mktcap
    effective_max = None if use_custom else (float(max_mktcap) if max_mktcap else None)

    def _run():
        try:
            from screener import Screener
            import logging as _log
            _logger = _log.getLogger("orion.screener")
            s = Screener(
                data_manager=_dm,
                top_n=top_n,
                filters={"min_market_cap": effective_min,
                         "max_market_cap": effective_max},
            )
            if use_custom:
                tickers = [t.strip().upper()
                           for t in re.split(r"[\s,;\n]+", custom_raw) if t.strip()]
                candidates = [
                    {"ticker": tk, "company": None, "sector": None,
                     "universe": "custom", "pre_score": 50.0}
                    for tk in tickers if tk
                ]
                _logger.info(f"Modo personalizado: {len(candidates)} tickers → Fase 2 directo")
                s.phase2(candidates)
            else:
                s.run(*universes)
        except Exception as e:
            print(f"[SCREENER] Error: {e}")
            import traceback; traceback.print_exc()
        finally:
            _screener_lock.release()
            _scores_cache["ts"] = 0.0
            _screener_view_cache = None
            _last_navigate_build["key"] = None

    threading.Thread(target=_run, daemon=True, name="orion-screener").start()
    return False, "● Screener corriendo en background..."


# ── Toggle panel de configuración (nuevo botón inline en screener view) ──────
@app.callback(
    Output("screener-config-panel-inline", "style"),
    Output("store-screener-panel",         "data"),
    Input("screener-config-toggle-inline", "n_clicks"),
    State("store-screener-panel",          "data"),
    prevent_initial_call=True,
)
def toggle_config_panel_inline(n_clicks, is_open):
    now_open = not (is_open or False)
    panel_style = {
        "background":   C["panel"],
        "border":       f"1px solid {C['border']}",
        "borderRadius": "6px",
        "padding":      "16px 20px",
        "marginBottom": "16px",
        "display":      "block" if now_open else "none",
    }
    return panel_style, now_open




# ── Actualizar todas las acciones del screener ───────────────────────────────
@app.callback(
    Output("screener-poll",         "disabled",  allow_duplicate=True),
    Output("store-screener-status", "data",      allow_duplicate=True),
    Input("screener-refresh-all-btn-inline", "n_clicks"),
    prevent_initial_call=True,
)
def refresh_all_screener(n_clicks):
    global _refresh_all_progress
    if not n_clicks:
        return no_update, no_update
    if not _refresh_all_lock.acquire(blocking=False):
        return no_update, no_update  # ya hay un refresh corriendo
    if _screener_lock.locked():
        _refresh_all_lock.release()
        return no_update, no_update  # no correr mientras screener activo

    try:
        rows = _dm.conn.execute(
            "SELECT DISTINCT ticker FROM scores_history ORDER BY ticker"
        ).fetchall()
        tickers = [r[0] for r in rows]
    except Exception:
        _refresh_all_lock.release()
        return no_update, no_update

    if not tickers:
        _refresh_all_lock.release()
        return no_update, no_update

    def _run():
        global _refresh_all_progress
        _refresh_all_progress = {"done": 0, "total": len(tickers), "current": ""}
        try:
            for i, tk in enumerate(tickers):
                _refresh_all_progress = {"done": i, "total": len(tickers), "current": tk}
                try:
                    _dm.full_refresh(tk, force=True)
                except Exception as e:
                    print(f"[REFRESH ALL] {tk}: {e}")
            _refresh_all_progress = {"done": len(tickers), "total": len(tickers), "current": ""}
        finally:
            _refresh_all_lock.release()

    threading.Thread(target=_run, daemon=True, name="orion-refresh-all").start()
    return False, f"↻ Actualizando {len(tickers)} acciones..."


# ── Guardar config en store al cambiar universo, top_n, mktcap, custom ───────
@app.callback(
    Output("store-screener-config", "data"),
    Input({"type": "screener-universe-btn", "key": ALL}, "n_clicks"),
    Input("screener-config-topn",   "value"),
    Input("screener-config-mktcap", "value"),
    Input("screener-config-custom", "value"),
    State("store-screener-config",  "data"),
    prevent_initial_call=True,
)
def save_screener_config(universe_clicks, top_n, mktcap, custom, current_cfg):
    ctx   = callback_context
    cfg   = dict(current_cfg or {})
    prop  = ctx.triggered[0]["prop_id"] if ctx.triggered else ""

    if "screener-universe-btn" in prop:
        try:
    
            key = json.loads(prop.split(".")[0])["key"]
        except Exception:
            return no_update
        universes = list(cfg.get("universes") or ["sp500"])
        if key == "custom":
            # Activar custom desactiva todos los índices y viceversa
            if "custom" in universes:
                universes = ["sp500"]   # volver al default al desactivar
            else:
                universes = ["custom"]
        else:
            # Activar un índice desactiva custom
            universes = [u for u in universes if u != "custom"]
            if key in universes:
                if len(universes) > 1:
                    universes.remove(key)
            else:
                universes.append(key)
            if not universes:
                universes = ["sp500"]
        cfg["universes"] = universes

    if top_n is not None:
        cfg["top_n"] = int(top_n)
    if mktcap is not None:
        cfg["min_mktcap"] = float(mktcap)
    if custom is not None:
        cfg["custom_tickers"] = custom

    return cfg


# ── Screener sub-tab switching ───────────────────────────────────────────────
@app.callback(
    Output("store-screener-subtab",  "data"),
    Output("store-screener-config",  "data", allow_duplicate=True),
    Input({"type": "screener-subtab-btn", "tab": ALL}, "n_clicks"),
    State("store-screener-config",   "data"),
    prevent_initial_call=True,
)
def switch_screener_subtab(clicks, current_cfg):
    ctx = callback_context
    if not ctx.triggered or not any(c for c in (clicks or [])):
        return no_update, no_update
    prop = ctx.triggered[0]["prop_id"]
    try:

        tab = json.loads(prop.split(".")[0])["tab"]
    except Exception:
        return no_update, no_update

    cfg = dict(current_cfg or {})
    if tab == "smallcap":
        # Pre-configurar para small caps: Russell 2000, cap range $100M-$2B
        cfg["universes"]  = ["russell2000"]
        cfg["min_mktcap"] = 100_000_000
        cfg["max_mktcap"] = 2_000_000_000
    else:
        # Volver a large/mid: S&P500, min $1B, sin máximo
        cfg["universes"]  = ["sp500"]
        cfg["min_mktcap"] = 1_000_000_000
        cfg["max_mktcap"] = None
    return tab, cfg


# ── Actualizar estilos del sub-tab bar del screener ──────────────────────────
@app.callback(
    Output("screener-subtab-bar", "children"),
    Input("store-screener-subtab", "data"),
    prevent_initial_call=False,
)
def update_screener_subtab_styles(active_tab):
    active_tab = active_tab or "main"
    _C = C  # closure
    def _btn(label, tab_id, color=None):
        is_active = (tab_id == active_tab)
        c = color or _C["blue"]
        return html.Button(label,
            id={"type": "screener-subtab-btn", "tab": tab_id},
            n_clicks=0,
            style={
                "cursor": "pointer",
                "background": f"rgba(70,157,246,0.18)" if (is_active and not color) else
                              (f"rgba(186,39,230,0.18)" if (is_active and color) else "transparent"),
                "border": f"1px solid {c}" if is_active else f"1px solid {_C['border']}",
                "borderRadius": "4px", "color": c if is_active else _C["muted"],
                "fontFamily": "'JetBrains Mono', monospace",
                "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.08em", "padding": "4px 14px",
            },
        )
    return [
        _btn("LARGE / MID", "main"),
        _btn("SMALL CAPS",  "smallcap", color=_C["purple"]),
    ]


# ── Resaltar universos activos + mostrar/ocultar bloque custom ───────────────
@app.callback(
    Output({"type": "screener-universe-btn", "key": ALL}, "style"),
    Output("screener-custom-block", "style"),
    Input("store-screener-config", "data"),
    State({"type": "screener-universe-btn", "key": ALL}, "id"),
    prevent_initial_call=False,
)
def update_universe_pills(config, ids):
    cfg       = config or {}
    active    = set(cfg.get("universes") or ["sp500"])
    custom_on = "custom" in active
    styles    = []

    for id_dict in (ids or []):
        key   = id_dict["key"]
        is_on = key in active

        if key == "custom":
            # Botón Personalizado: color naranja cuando activo
            styles.append({
                "background":    C["orange"] if is_on else "transparent",
                "border":        f"1px solid {C['orange'] if is_on else C['border']}",
                "borderRadius":  "4px",
                "color":         C["bright"] if is_on else C["dim"],
                "fontFamily":    "'JetBrains Mono', monospace",
                "fontSize":      "0.65rem",
                "fontWeight":    "600" if is_on else "400",
                "letterSpacing": "0.08em",
                "padding":       "3px 10px",
                "cursor":        "pointer",
                "opacity":       "1",
            })
        else:
            # Botones de índice: se atenúan cuando custom está activo
            styles.append({
                "background":    C["blue"] if is_on else "transparent",
                "border":        f"1px solid {C['blue'] if is_on else C['border']}",
                "borderRadius":  "4px",
                "color":         C["bright"] if is_on else C["dim"],
                "fontFamily":    "'JetBrains Mono', monospace",
                "fontSize":      "0.65rem",
                "fontWeight":    "600" if is_on else "400",
                "letterSpacing": "0.08em",
                "padding":       "3px 10px",
                "cursor":        "pointer",
                "opacity":       "0.35" if custom_on else "1",
            })

    # Mostrar/ocultar bloque de tickers personalizados
    custom_block_style = {
        "display":      "block" if custom_on else "none",
        "marginBottom": "16px",
        "borderLeft":   f"2px solid {C['orange']}",
        "paddingLeft":  "12px",
    }
    return styles, custom_block_style


# ── Procesar upload de CSV/TXT ────────────────────────────────────────────────
@app.callback(
    Output("screener-config-custom",  "value",    allow_duplicate=True),
    Output("screener-upload-status",  "children"),
    Input("screener-config-upload",   "contents"),
    State("screener-config-upload",   "filename"),
    prevent_initial_call=True,
)
def process_upload(contents, filename):
    if not contents:
        return no_update, ""
    try:
        header, data = contents.split(",", 1)
        decoded = base64.b64decode(data).decode("utf-8", errors="ignore")
        # Extraer tickers: palabras de 1-5 chars mayúsculas (o convertibles)
        tickers = [t.strip().upper()
                   for t in re.split(r"[\s,;\n\r|]+", decoded)
                   if re.match(r"^[A-Za-z]{1,5}(-[A-Za-z])?$", t.strip())]
        tickers = list(dict.fromkeys(tickers))   # deduplicar orden
        return ", ".join(tickers), f"✓ {len(tickers)} tickers"
    except Exception as e:
        return no_update, f"Error: {e}"


@app.callback(
    Output("screener-config-topn",   "value"),
    Output("screener-config-mktcap", "value"),
    Input("store-active-view",       "data"),
    Input("store-results",           "data"),
    State("store-screener-config",   "data"),
    State("store-active-view",       "data"),
    prevent_initial_call=True,
)
def restore_config_inputs(_, __, config, active_view):
    if active_view != "screener":
        return no_update, no_update
    cfg = config or {}
    return cfg.get("top_n", 100), cfg.get("min_mktcap", 1_000_000_000)


@app.callback(
    Output("screener-config-custom", "value"),
    Input("store-active-view",       "data"),
    Input("store-results",           "data"),
    State("store-screener-config",   "data"),
    State("store-active-view",       "data"),
    prevent_initial_call=True,
)
def restore_config_custom(_, __, config, active_view):
    if active_view != "screener":
        return no_update
    return (config or {}).get("custom_tickers", "")


@app.callback(
    Output("screener-table",     "children",  allow_duplicate=True),
    Output("screener-last-run",  "children",  allow_duplicate=True),
    Output("screener-status",    "children",  allow_duplicate=True),
    Output("screener-poll",      "disabled",  allow_duplicate=True),
    Output("screener-page-info", "children",  allow_duplicate=True),
    Input("screener-poll",           "n_intervals"),
    State("store-screener-exp",      "data"),
    State("store-screener-grade",    "data"),
    State("store-screener-sector",   "data"),
    State("store-screener-subtab",   "data"),
    State("store-active-view",       "data"),
    State("store-screener-page",     "data"),
    prevent_initial_call=True,
)
def poll_screener(n_intervals, expanded_tickers, grade_filter, sector_filter, subtab,
                  active_view, page):
    if active_view != "screener":
        return no_update, no_update, no_update, no_update, no_update

    global _last_poll_key
    last_run = _last_run_str()
    subtab   = subtab or "main"
    page     = page or 0

    screener_active    = _screener_lock.locked()
    refresh_all_active = _refresh_all_lock.locked()

    if screener_active:
        status = "● Screener corriendo en background..."
    elif refresh_all_active:
        p = _refresh_all_progress
        done, total, cur = p["done"], p["total"], p["current"]
        pct = int(done / total * 100) if total else 0
        status = f"↻ Actualizando acciones... {done}/{total} ({pct}%)" + (f" — {cur}" if cur else "")
    else:
        status = ""

    exp_hash = hash(tuple(sorted(expanded_tickers or [])))
    poll_key = (screener_active or refresh_all_active, last_run,
                grade_filter or "TODOS", sector_filter or "TODOS", exp_hash, subtab, page)
    if poll_key == _last_poll_key:
        return no_update, no_update, status, not (screener_active or refresh_all_active), no_update
    _last_poll_key = poll_key

    table = _build_screener_table(expanded_tickers, grade_filter, sector_filter, subtab, page=page)
    return table, last_run, status, not (screener_active or refresh_all_active), _page_info_text(page)


# Expand/collapse de pilares manejado por assets/screener_expand.js (event delegation pura)


# ── Callback: abrir modal al pulsar ✕ ────────────────────────────────────────
@app.callback(
    Output("store-delete-pending",     "data"),
    Output("delete-confirm-modal",     "style"),
    Output("delete-modal-body",        "children"),
    Input({"type": "screener-delete-btn", "ticker": ALL}, "n_clicks"),
    Input("delete-cancel-btn",         "n_clicks"),
    Input("delete-confirm-btn",        "n_clicks"),
    State("store-delete-pending",      "data"),
    prevent_initial_call=True,
)
def handle_delete_modal(delete_clicks, cancel_clicks, confirm_clicks, pending):
    ctx = callback_context
    if not ctx.triggered:
        return no_update, no_update, no_update
    prop = ctx.triggered[0]["prop_id"]

    _modal_hidden = {"display": "none"}
    _modal_shown  = {
        "display": "flex", "position": "fixed", "top": "0", "left": "0",
        "width": "100vw", "height": "100vh",
        "background": "rgba(0,0,0,0.65)", "zIndex": "9999",
        "alignItems": "center", "justifyContent": "center",
    }

    if "delete-cancel-btn" in prop:
        return None, _modal_hidden, no_update

    if "delete-confirm-btn" in prop:
        if pending:
            _dm.delete_ticker(pending)
        return None, _modal_hidden, no_update

    # Botón ✕ de algún ticker
    if not any(delete_clicks):
        return no_update, no_update, no_update
    try:

        tk = json.loads(prop.split(".")[0])["ticker"]
    except Exception:
        return no_update, no_update, no_update

    body = [
        html.Span(f"¿Eliminar ", style={"color": C["dim"]}),
        html.Span(tk, style={"color": C["bright"], "fontWeight": "700",
                             "fontFamily": "'JetBrains Mono', monospace"}),
        html.Span(" de la base de datos?", style={"color": C["dim"]}),
    ]
    return tk, _modal_shown, body


# ── Callback: reconstruir tabla tras delete ───────────────────────────────────
@app.callback(
    Output("screener-table",      "children",  allow_duplicate=True),
    Output("screener-page-info",  "children",  allow_duplicate=True),
    Output("store-screener-page", "data",      allow_duplicate=True),
    Input("store-delete-pending",  "data"),
    State("store-screener-exp",    "data"),
    State("store-screener-grade",  "data"),
    State("store-screener-sector", "data"),
    State("store-screener-subtab", "data"),
    prevent_initial_call=True,
)
def rebuild_after_delete(pending, expanded, grade_filter, sector_filter, subtab):
    if pending is not None:
        return no_update, no_update, no_update
    table = _build_screener_table(expanded, grade_filter, sector_filter, subtab or "main", page=0)
    return table, _page_info_text(0), 0


@app.callback(
    Output("store-screener-page", "data",     allow_duplicate=True),
    Input("store-screener-grade",  "data"),
    Input("store-screener-sector", "data"),
    Input("store-screener-subtab", "data"),
    prevent_initial_call=True,
)
def reset_page_on_filter(_g, _s, _t):
    return 0


@app.callback(
    Output("screener-table",     "children",  allow_duplicate=True),
    Output("screener-page-info", "children",  allow_duplicate=True),
    Input("store-screener-page",    "data"),
    State("store-screener-grade",   "data"),
    State("store-screener-sector",  "data"),
    State("store-screener-subtab",  "data"),
    State("store-screener-exp",     "data"),
    State("store-active-view",      "data"),
    prevent_initial_call=True,
)
def rebuild_on_page_change(page, grade, sector, subtab, expanded, active_view):
    if active_view != "screener":
        return no_update, no_update
    p = page or 0
    table = _build_screener_table(expanded, grade, sector, subtab or "main", page=p)
    return table, _page_info_text(p)


@app.callback(
    Output("store-screener-page", "data",     allow_duplicate=True),
    Input("screener-prev-btn",    "n_clicks"),
    Input("screener-next-btn",    "n_clicks"),
    State("store-screener-page",  "data"),
    prevent_initial_call=True,
)
def screener_page_nav(prev, nxt, page):
    ctx = callback_context
    if not ctx.triggered:
        return no_update
    cur  = page or 0
    prop = ctx.triggered[0]["prop_id"]
    if "prev" in prop:
        return max(0, cur - 1)
    return min(_screener_state.get("total_pages", 1) - 1, cur + 1)


@app.callback(
    Output("store-screener-grade", "data"),
    Input({"type": "screener-grade-filter", "grade": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def set_grade_filter(n_clicks_list):
    ctx = callback_context
    if not ctx.triggered or not any(n_clicks_list):
        return no_update
    try:

        grade = json.loads(ctx.triggered[0]["prop_id"].split(".")[0])["grade"]
        return grade
    except Exception:
        return no_update


@app.callback(
    Output("screener-table",           "children", allow_duplicate=True),
    Output("screener-page-info",       "children", allow_duplicate=True),
    Output("store-screener-page",      "data",     allow_duplicate=True),
    Output("screener-delisted-toggle", "style"),
    Input("screener-delisted-toggle",  "n_clicks"),
    State("store-screener-exp",    "data"),
    State("store-screener-grade",  "data"),
    State("store-screener-sector", "data"),
    State("store-screener-subtab", "data"),
    prevent_initial_call=True,
)
def toggle_delisted(n, expanded, grade, sector, subtab):
    global _screener_show_delisted
    if not n:
        return no_update, no_update, no_update, no_update
    _screener_show_delisted = not _screener_show_delisted
    _last_navigate_build["key"] = None
    table = _build_screener_table(expanded, grade, sector, subtab or "main", page=0)
    style = {"marginLeft": "10px",
             "opacity": "1" if _screener_show_delisted else "0.55",
             "borderColor": C["orange"] if _screener_show_delisted else None,
             "color": C["orange"] if _screener_show_delisted else None}
    return table, _page_info_text(0), 0, style


@app.callback(
    Output("store-screener-sector", "data"),
    Input("screener-sector-dropdown", "value"),
    prevent_initial_call=True,
)
def set_screener_sector(value):
    return value or "TODOS"


@app.callback(
    Output("screener-sector-dropdown", "value"),
    Input("store-active-view", "data"),
    Input("store-results",     "data"),
    State("store-screener-sector", "data"),
    State("store-active-view",     "data"),
    prevent_initial_call=True,
)
def restore_screener_sector_dropdown(active_view_trigger, results_trigger,
                                      stored, active_view):
    if active_view != "screener":
        return no_update
    return stored or "TODOS"


# ─────────────────────────────────────────────────────────────────────────────
# Vista TOP PICKS
# ─────────────────────────────────────────────────────────────────────────────

def _apply_sector_cap(rows: list, top_n: int, cap_pct: float = 0.20) -> list:
    """
    Filtra rows (ordenados por score DESC) aplicando un cap sectorial.
    max_per_sector = max(1, round(top_n * cap_pct))
    Devuelve hasta top_n tickers respetando el límite por sector.
    """
    max_per_sector = max(1, round(top_n * cap_pct))
    sector_count: dict[str, int] = {}
    result = []
    for r in rows:
        sector = r.get("sector") or "Sin sector"
        cnt = sector_count.get(sector, 0)
        if cnt < max_per_sector:
            result.append(r)
            sector_count[sector] = cnt + 1
        if len(result) >= top_n:
            break
    return result


def _filter_picks(top_n: int, use_seccap: bool,
                  cap_filter: str = "main",
                  sector_filter: str = "TODOS") -> list:
    """Obtiene y filtra la lista de picks según los controles de Top Picks.
    Centraliza la lógica que antes estaba duplicada en _build_toppicks_table
    y download_toppicks_csv."""
    all_rows = [r for r in (_get_scores_cached() or []) if r.get("status") != "delisted"]
    if not all_rows:
        return []
    if cap_filter == "smallcap":
        all_rows = [r for r in all_rows
                    if get_cap_tier(r.get("market_cap")) in ("small_cap", "micro_cap")]
    if sector_filter and sector_filter != "TODOS":
        all_rows = [r for r in all_rows if r.get("sector") == sector_filter]
    if use_seccap:
        return _apply_sector_cap(all_rows, top_n, cap_pct=0.20)
    return all_rows[:top_n]


def _fmt_pillar(val) -> str:
    if val is None:
        return html.Span("—", style={"color": C["muted"]})
    v = float(val)
    if v >= 75:
        color = C["green"]
    elif v >= 55:
        color = C["blue"]
    elif v >= 35:
        color = C["orange"]
    else:
        color = C["pink"]
    return html.Span(f"{v:.0f}", style={"color": color, "fontWeight": "600"})


def _grade_badge_tp(grade: str) -> html.Span:
    colors = {
        "A+": (C["green"],  "rgba(84,184,139,0.15)"),
        "A":  (C["blue"],   "rgba(70,157,246,0.15)"),
        "B":  (C["orange"], "rgba(237,121,47,0.15)"),
        "C":  (C["muted"],  "rgba(58,74,107,0.15)"),
        "D":  (C["pink"],   "rgba(200,43,140,0.15)"),
    }
    fg, bg = colors.get(grade, (C["muted"], "transparent"))
    return html.Span(grade, style={
        "background": bg, "color": fg,
        "border": f"1px solid {fg}",
        "borderRadius": "4px", "padding": "1px 7px",
        "fontSize": "0.68rem", "fontWeight": "700",
    })


def _build_toppicks_table(top_n: int, use_seccap: bool,
                          cap_filter: str = "main",
                          sector_filter: str = "TODOS") -> html.Div:
    picks = _filter_picks(top_n, use_seccap, cap_filter, sector_filter)
    if not picks:
        return html.Div("Sin datos. Corre el screener primero.",
                        style={"color": C["muted"], "padding": "40px 0",
                               "textAlign": "center", "fontSize": "0.78rem"})

    # Contar distribución sectorial
    sector_dist: dict[str, int] = {}
    for r in picks:
        s = r.get("sector") or "Sin sector"
        sector_dist[s] = sector_dist.get(s, 0) + 1

    # ── Tabla ─────────────────────────────────────────────────────────────
    header = html.Div([
        html.Div("#",           style={"width":"32px",  "textAlign":"center"}),
        html.Div("TICKER",      style={"width":"70px"}),
        html.Div("SECTOR",      style={"flex":"1",      "minWidth":"100px"}),
        html.Div("SCORE",       style={"width":"60px",  "textAlign":"center"}),
        html.Div("GRADE",       style={"width":"54px",  "textAlign":"center"}),
        html.Div("RENT.",       style={"width":"44px",  "textAlign":"center"}),
        html.Div("CREC.",       style={"width":"44px",  "textAlign":"center"}),
        html.Div("BAL.",        style={"width":"44px",  "textAlign":"center"}),
        html.Div("VAL.",        style={"width":"44px",  "textAlign":"center"}),
        html.Div("CONS.",       style={"width":"44px",  "textAlign":"center"}),
        html.Div("MOM.",        style={"width":"44px",  "textAlign":"center"}),
    ], style={
        "display":"flex","alignItems":"center","gap":"6px",
        "padding":"6px 10px","borderBottom":f"1px solid {C['border']}",
        "fontSize":"0.58rem","letterSpacing":"0.09em","color":C["muted"],
        "fontWeight":"700",
    })

    rows_html = []
    for i, r in enumerate(picks):
        tk     = r["ticker"]
        score  = r.get("score")
        grade  = r.get("grade") or "—"
        sector = r.get("sector") or "Sin sector"
        score_color = (C["green"] if (score or 0) >= 75
                       else C["blue"] if (score or 0) >= 55
                       else C["orange"] if (score or 0) >= 35
                       else C["pink"])

        row = html.Div([
            html.Div(str(i + 1), style={
                "width":"32px","textAlign":"center",
                "color":C["muted"],"fontSize":"0.68rem",
            }),
            html.Button(tk, id={"type":"tp-ticker-btn","ticker":tk}, n_clicks=0,
                style={
                    "width":"70px","background":"transparent","border":"none",
                    "color":C["blue"],"fontFamily":"'JetBrains Mono',monospace",
                    "fontSize":"0.78rem","fontWeight":"700","cursor":"pointer",
                    "textAlign":"left","padding":"0",
                }),
            html.Div(sector, style={
                "flex":"1","minWidth":"100px","fontSize":"0.68rem",
                "color":C["dim"],"overflow":"hidden",
                "textOverflow":"ellipsis","whiteSpace":"nowrap",
            }),
            html.Div(f"{score:.1f}" if score is not None else "—", style={
                "width":"60px","textAlign":"center",
                "color":score_color,"fontWeight":"700","fontSize":"0.82rem",
            }),
            html.Div(_grade_badge_tp(grade), style={"width":"54px","textAlign":"center"}),
            html.Div(_fmt_pillar(r.get("pillar_profitability")),
                     style={"width":"44px","textAlign":"center","fontSize":"0.72rem"}),
            html.Div(_fmt_pillar(r.get("pillar_growth")),
                     style={"width":"44px","textAlign":"center","fontSize":"0.72rem"}),
            html.Div(_fmt_pillar(r.get("pillar_balance")),
                     style={"width":"44px","textAlign":"center","fontSize":"0.72rem"}),
            html.Div(_fmt_pillar(r.get("pillar_valuation")),
                     style={"width":"44px","textAlign":"center","fontSize":"0.72rem"}),
            html.Div(_fmt_pillar(r.get("pillar_consistency")),
                     style={"width":"44px","textAlign":"center","fontSize":"0.72rem"}),
            html.Div(_fmt_pillar(r.get("pillar_momentum")),
                     style={"width":"44px","textAlign":"center","fontSize":"0.72rem"}),
        ], style={
            "display":"flex","alignItems":"center","gap":"6px",
            "padding":"7px 10px",
            "borderBottom":f"1px solid {C['border']}44",
            "background": C["panel"] if i % 2 == 0 else "transparent",
            "borderRadius":"4px",
        })
        rows_html.append(row)

    # ── Resumen sectorial ──────────────────────────────────────────────────
    sector_pills = html.Div([
        html.Div(
            f"{s}: {n}",
            style={
                "fontSize":"0.62rem","padding":"2px 8px",
                "background":f"rgba(186,39,230,0.10)",
                "border":f"1px solid {C['purple']}44",
                "borderRadius":"4px","color":C["dim"],
            }
        )
        for s, n in sorted(sector_dist.items(), key=lambda x: -x[1])
    ], style={"display":"flex","flexWrap":"wrap","gap":"6px","marginTop":"16px"})

    return html.Div([
        html.Div([header] + rows_html,
                 style={"border":f"1px solid {C['border']}","borderRadius":"6px",
                        "overflow":"hidden"}),
        html.Div("DISTRIBUCIÓN SECTORIAL", style={
            "fontSize":"0.58rem","color":C["muted"],"letterSpacing":"0.10em",
            "marginTop":"20px","marginBottom":"8px","fontWeight":"700",
        }),
        sector_pills,
    ])


def render_toppicks_view() -> html.Div:
    table = html.Div("Cargando...", style={"color": C["muted"], "padding": "48px 0",
                                           "textAlign": "center", "fontSize": "0.78rem"})

    def _tp_subtab_btn(label, tab_id, color=None):
        c = color or C["blue"]
        is_active = (tab_id == "main")   # "main" active by default on render
        return html.Button(label,
            id={"type": "toppicks-subtab-btn", "tab": tab_id},
            n_clicks=0,
            style={
                "cursor": "pointer",
                "background": f"rgba(70,157,246,0.18)" if (is_active and not color) else
                              (f"rgba(186,39,230,0.18)" if (is_active and color) else "transparent"),
                "border": f"1px solid {c}" if is_active else f"1px solid {C['border']}",
                "borderRadius": "4px", "color": c if is_active else C["muted"],
                "fontFamily": "'JetBrains Mono', monospace",
                "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.08em", "padding": "4px 14px",
            },
        )

    return html.Div([
        # ── Título ────────────────────────────────────────────────────────
        html.Div([
            html.Span("TOP PICKS", style={
                "fontSize":"0.75rem","fontWeight":"700",
                "letterSpacing":"0.14em","color":C["dim"],
            }),
            html.Span("Ranking filtrado con cap sectorial",
                      style={"fontSize":"0.62rem","color":C["muted"],"marginLeft":"12px"}),
        ], style={"marginBottom":"10px"}),

        # ── Sub-tabs ──────────────────────────────────────────────────────
        html.Div([
            _tp_subtab_btn("LARGE / MID", "main"),
            _tp_subtab_btn("SMALL CAPS",  "smallcap", color=C["purple"]),
        ], id="toppicks-subtab-bar",
           style={"display":"flex","gap":"6px","marginBottom":"16px"}),

        # ── Controles ─────────────────────────────────────────────────────
        html.Div([
            # Slider Top N
            html.Div([
                html.Div("TOP N", style={
                    "fontSize":"0.58rem","color":C["muted"],
                    "letterSpacing":"0.10em","marginBottom":"6px","fontWeight":"700",
                }),
                html.Div([
                    dcc.Slider(
                        id="toppicks-n-slider",
                        min=5, max=50, step=5, value=20,
                        marks={n: {"label": str(n), "style": {"color": C["muted"],
                               "fontSize": "0.60rem"}}
                               for n in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]},
                        tooltip={"placement": "top", "always_visible": False},
                        updatemode="drag",
                    ),
                ], style={"width":"320px"}),
            ], style={"marginRight":"40px"}),

            # Toggle cap sectorial
            html.Div([
                html.Div("CAP SECTORIAL (20%)", style={
                    "fontSize":"0.58rem","color":C["muted"],
                    "letterSpacing":"0.10em","marginBottom":"6px","fontWeight":"700",
                }),
                html.Div([
                    html.Button("ON",
                        id="toppicks-seccap-on",  n_clicks=0,
                        style={
                            "cursor":"pointer","borderRadius":"4px 0 0 4px",
                            "background":f"rgba(84,184,139,0.25)",
                            "border":f"1px solid {C['green']}",
                            "color":C["green"],"fontFamily":"'JetBrains Mono',monospace",
                            "fontSize":"0.65rem","fontWeight":"700",
                            "padding":"4px 14px","letterSpacing":"0.08em",
                        }),
                    html.Button("OFF",
                        id="toppicks-seccap-off", n_clicks=0,
                        style={
                            "cursor":"pointer","borderRadius":"0 4px 4px 0",
                            "background":"transparent",
                            "border":f"1px solid {C['border']}",
                            "borderLeft":"none",
                            "color":C["muted"],"fontFamily":"'JetBrains Mono',monospace",
                            "fontSize":"0.65rem","fontWeight":"700",
                            "padding":"4px 14px","letterSpacing":"0.08em",
                        }),
                ], id="toppicks-seccap-toggle", style={"display":"flex"}),
            ], style={"marginRight":"40px"}),

            # Filtro por sector
            html.Div([
                html.Div("SECTOR", style={
                    "fontSize":"0.58rem","color":C["muted"],
                    "letterSpacing":"0.10em","marginBottom":"6px","fontWeight":"700",
                }),
                _sector_dropdown("toppicks-sector-dropdown", "TODOS",
                                 _get_sectors_from_scores()),
            ], style={"marginRight":"auto"}),

            # Botón CSV
            html.Div([
                html.Div("\u00a0", style={"marginBottom":"6px"}),  # spacer alineación
                html.Button("⬇ CSV",
                    id="toppicks-csv-btn", n_clicks=0,
                    style={
                        "cursor":"pointer","borderRadius":"4px",
                        "background":f"rgba(70,157,246,0.12)",
                        "border":f"1px solid {C['blue']}44",
                        "color":C["blue"],"fontFamily":"'JetBrains Mono',monospace",
                        "fontSize":"0.65rem","fontWeight":"700",
                        "padding":"4px 16px","letterSpacing":"0.08em",
                        "whiteSpace":"nowrap",
                    }),
            ]),
        ], style={"display":"flex","alignItems":"flex-end","gap":"20px",
                  "marginBottom":"20px","padding":"14px 16px","background":C["panel"],
                  "border":f"1px solid {C['border']}","borderRadius":"6px"}),

        # ── Tabla (se llena por callback) ─────────────────────────────────
        html.Div(id="toppicks-table", children=table),

    ], style={"padding":"4px 0","maxWidth":"960px","margin":"0 auto"})


# ── Callbacks Top Picks ───────────────────────────────────────────────────────

@app.callback(
    Output("store-toppicks-n",      "data"),
    Output("store-toppicks-seccap", "data"),
    Input("toppicks-n-slider",      "value"),
    Input("toppicks-seccap-on",     "n_clicks"),
    Input("toppicks-seccap-off",    "n_clicks"),
    State("store-toppicks-seccap",  "data"),
    prevent_initial_call=True,
)
def update_toppicks_controls(n_val, on_clicks, off_clicks, current_seccap):
    ctx = callback_context
    if not ctx.triggered:
        return no_update, no_update
    trigger = ctx.triggered[0]["prop_id"]
    seccap = current_seccap
    if "seccap-on"  in trigger:
        seccap = True
    elif "seccap-off" in trigger:
        seccap = False
    return n_val or 20, seccap


@app.callback(
    Output("store-toppicks-sector", "data"),
    Input("toppicks-sector-dropdown", "value"),
    prevent_initial_call=True,
)
def update_toppicks_sector(value):
    return value or "TODOS"


@app.callback(
    Output("toppicks-table",        "children"),
    Output("toppicks-seccap-on",    "style"),
    Output("toppicks-seccap-off",   "style"),
    Output("toppicks-subtab-bar",   "children"),
    Input("store-toppicks-n",       "data"),
    Input("store-toppicks-seccap",  "data"),
    Input("store-active-view",      "data"),
    Input("store-toppicks-subtab",  "data"),
    Input("store-toppicks-sector",  "data"),
    prevent_initial_call=True,
)
def render_toppicks_table(top_n, use_seccap, active_view, subtab, sector_filter):
    if active_view != "toppicks":
        return no_update, no_update, no_update, no_update
    subtab = subtab or "main"
    sector_filter = sector_filter or "TODOS"

    _on_active  = {
        "cursor":"pointer","borderRadius":"4px 0 0 4px",
        "background":f"rgba(84,184,139,0.25)",
        "border":f"1px solid {C['green']}","borderLeft":f"1px solid {C['green']}",
        "color":C["green"],"fontFamily":"'JetBrains Mono',monospace",
        "fontSize":"0.65rem","fontWeight":"700","padding":"4px 14px","letterSpacing":"0.08em",
    }
    _on_inactive = {
        "cursor":"pointer","borderRadius":"4px 0 0 4px",
        "background":"transparent",
        "border":f"1px solid {C['border']}",
        "color":C["muted"],"fontFamily":"'JetBrains Mono',monospace",
        "fontSize":"0.65rem","fontWeight":"700","padding":"4px 14px","letterSpacing":"0.08em",
    }
    _off_active  = {
        "cursor":"pointer","borderRadius":"0 4px 4px 0",
        "background":f"rgba(200,43,140,0.20)",
        "border":f"1px solid {C['pink']}","borderLeft":"none",
        "color":C["pink"],"fontFamily":"'JetBrains Mono',monospace",
        "fontSize":"0.65rem","fontWeight":"700","padding":"4px 14px","letterSpacing":"0.08em",
    }
    _off_inactive = {
        "cursor":"pointer","borderRadius":"0 4px 4px 0",
        "background":"transparent",
        "border":f"1px solid {C['border']}","borderLeft":"none",
        "color":C["muted"],"fontFamily":"'JetBrains Mono',monospace",
        "fontSize":"0.65rem","fontWeight":"700","padding":"4px 14px","letterSpacing":"0.08em",
    }

    on_style  = _on_active  if use_seccap else _on_inactive
    off_style = _off_inactive if use_seccap else _off_active

    table = _build_toppicks_table(top_n=top_n or 20, use_seccap=bool(use_seccap),
                                   cap_filter=subtab, sector_filter=sector_filter)

    # Rebuild subtab bar with current active state
    def _tp_btn(label, tab_id, color=None):
        is_active = (tab_id == subtab)
        c = color or C["blue"]
        bg = (f"rgba(186,39,230,0.18)" if (is_active and color)
              else (f"rgba(70,157,246,0.18)" if is_active else "transparent"))
        return html.Button(label,
            id={"type": "toppicks-subtab-btn", "tab": tab_id},
            n_clicks=0,
            style={
                "cursor": "pointer", "background": bg,
                "border": f"1px solid {c}" if is_active else f"1px solid {C['border']}",
                "borderRadius": "4px", "color": c if is_active else C["muted"],
                "fontFamily": "'JetBrains Mono', monospace",
                "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.08em", "padding": "4px 14px",
            },
        )
    subtab_bar = [_tp_btn("LARGE / MID", "main"), _tp_btn("SMALL CAPS", "smallcap", C["purple"])]

    return table, on_style, off_style, subtab_bar


# ── Top Picks sub-tab switching ──────────────────────────────────────────────
@app.callback(
    Output("store-toppicks-subtab", "data"),
    Input({"type": "toppicks-subtab-btn", "tab": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def switch_toppicks_subtab(clicks):
    ctx = callback_context
    if not ctx.triggered or not any(c for c in (clicks or [])):
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    try:

        return json.loads(prop.split(".")[0])["tab"]
    except Exception:
        return no_update


@app.callback(
    Output("toppicks-download", "data"),
    Input("toppicks-csv-btn",          "n_clicks"),
    State("store-toppicks-n",          "data"),
    State("store-toppicks-seccap",     "data"),
    State("store-toppicks-subtab",     "data"),
    State("store-toppicks-sector",     "data"),
    prevent_initial_call=True,
)
def download_toppicks_csv(n_clicks, top_n, use_seccap, subtab, sector_filter):
    if not n_clicks:
        return no_update
    picks = _filter_picks(
        top_n=top_n or 20,
        use_seccap=bool(use_seccap),
        cap_filter=subtab or "main",
        sector_filter=sector_filter or "TODOS",
    )
    if not picks:
        return no_update

    def _fv(val, decimals=2):
        """Formatea un valor numérico o retorna string vacío."""
        if val is None:
            return ""
        if isinstance(val, float):
            return f"{val:.{decimals}f}"
        return str(val)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "#", "Ticker", "Nombre", "Sector",
        # Score
        "Score", "Grade",
        "Pillar Rentabilidad", "Pillar Crecimiento", "Pillar Balance",
        "Pillar Valuación", "Pillar Consistencia", "Pillar Momentum",
        # Precio & Cap
        "Precio (USD)", "Market Cap", "EPS TTM", "EPS Forward",
        # Valuación
        "P/E Trailing", "P/E Forward", "P/B", "P/S TTM",
        # Rentabilidad
        "ROE (%)", "ROA (%)", "ROIC (%)",
        "Net Margin (%)", "Gross Margin (%)", "Op. Margin (%)",
        "EBITDA", "FCF TTM",
        # Crecimiento
        "Rev. CAGR (%)", "NI CAGR (%)", "EPS CAGR (%)", "FCF CAGR (%)",
        "Div. Yield (%)",
        # Balance
        "Current Ratio", "Working Capital", "Deuda Total", "Equity",
        # WACC
        "WACC (%)", "Ke (%)", "Kd (%)",
    ])

    for i, r in enumerate(picks, 1):
        tk_sym = r.get("ticker", "")
        # Cargar datos financieros completos
        try:
            _raw, _mets = _dm.load(tk_sym)
        except Exception:
            _raw, _mets = None, None
        _raw  = _raw  or {}
        _mets = _mets or {}
        _cur  = _raw.get("current_data", {})
        _comp = _raw.get("company_info", {})
        _summ = _mets.get("summary", {})
        _wacc = _raw.get("wacc", {})

        writer.writerow([
            i,
            tk_sym,
            _comp.get("name", r.get("name", "")),
            r.get("sector", _comp.get("sector", "")),
            # Score
            _fv(r.get("score"), 1),
            r.get("grade", ""),
            _fv(r.get("pillar_profitability"), 1),
            _fv(r.get("pillar_growth"),        1),
            _fv(r.get("pillar_balance"),        1),
            _fv(r.get("pillar_valuation"),     1),
            _fv(r.get("pillar_consistency"),   1),
            _fv(r.get("pillar_momentum"),      1),
            # Precio & Cap
            _fv(_cur.get("share_price")),
            _fv(_cur.get("market_cap"), 0),
            _fv(_summ.get("eps_ttm")),
            _fv(_cur.get("eps_forward")),
            # Valuación
            _fv(_summ.get("pe_trailing")),
            _fv(_summ.get("pe_forward")),
            _fv(_summ.get("price_to_book")),
            _fv(_cur.get("price_to_sales_ttm")),
            # Rentabilidad
            _fv(_summ.get("roe_pct")),
            _fv(_summ.get("roa_pct")),
            _fv(_summ.get("roic_pct")),
            _fv(_summ.get("net_profit_margin_pct")),
            _fv(_summ.get("gross_margin_pct")),
            _fv(_summ.get("operating_margin_pct")),
            _fv(_cur.get("ebitda"), 0),
            _fv(_cur.get("free_cash_flow_ttm"), 0),
            # Crecimiento
            _fv(_summ.get("revenue_cagr_pct")),
            _fv(_summ.get("net_income_cagr_pct")),
            _fv(_summ.get("eps_cagr_pct")),
            _fv(_summ.get("fcf_cagr_pct")),
            _fv(_div_yield(_cur)),
            # Balance
            _fv(_summ.get("current_ratio")),
            _fv(_summ.get("working_capital"), 0),
            _fv(_cur.get("total_debt"), 0),
            _fv(_cur.get("equity_total"), 0),
            # WACC
            _fv(_wacc.get("wacc")),
            _fv(_wacc.get("ke")),
            _fv(_wacc.get("kd")),
        ])

    filename = f"orion_toppicks_{date.today().isoformat()}.csv"
    return dcc.send_string(buf.getvalue(), filename)


# ── Callback: descarga CSV resumen de acción individual ───────────────────────
@app.callback(
    Output("detail-download", "data"),
    Input({"type": "detail-download-btn", "ticker": ALL}, "n_clicks"),
    State("store-results", "data"),
    State("detail-tk",     "data"),
    prevent_initial_call=True,
)
def download_detail_csv(n_clicks_list, results, tk):
    results = _results_cache
    if not any(n_clicks_list) or not results or not tk or tk not in results:
        return no_update

    data = results[tk]
    raw  = data.get("raw", {})
    mets = data.get("metrics", {})
    cur  = raw.get("current_data", {})
    comp = raw.get("company_info", {})
    summ = mets.get("summary", {})
    wacc = raw.get("wacc", {})

    # Buscar score/pillars en el scoring engine
    score_row = {}
    try:
        all_scores = _get_scores_cached() or []
        for r in all_scores:
            if r.get("ticker") == tk:
                score_row = r
                break
    except Exception as e:
        print(f"[download_detail_csv] get_scores_cached error: {e}")

    # Buscar valor intrínseco DCF si está disponible
    dcf_intrinsic = None
    dcf_upside    = None
    try:
        dcf_res = mets.get("dcf", {}) or raw.get("dcf", {})
        dcf_intrinsic = dcf_res.get("intrinsic_value") or dcf_res.get("fair_value")
        price = cur.get("share_price")
        if dcf_intrinsic and price and price > 0:
            dcf_upside = (dcf_intrinsic / price - 1) * 100
    except Exception as e:
        print(f"[download_detail_csv] dcf_upside error: {e}")

    def _v(val, suffix="", decimals=2):
        if val is None:
            return ""
        if isinstance(val, float):
            return f"{val:.{decimals}f}{suffix}"
        return f"{val}{suffix}"

    buf = io.StringIO()
    writer = csv.writer(buf)

    # ── Sección: Info general ─────────────────────────────────────────────
    writer.writerow(["## ORION — Resumen", tk, date.today().isoformat()])
    writer.writerow([])
    writer.writerow(["INFORMACIÓN GENERAL", ""])
    writer.writerow(["Ticker",     tk])
    writer.writerow(["Empresa",    comp.get("name", "")])
    writer.writerow(["Sector",     comp.get("sector", "")])
    writer.writerow(["Industria",  comp.get("industry", "")])
    writer.writerow(["País",       comp.get("country", "")])
    writer.writerow(["Exchange",   comp.get("exchange", "")])
    writer.writerow(["Moneda",     comp.get("currency", "")])
    writer.writerow([])

    # ── Sección: Score ORION ──────────────────────────────────────────────
    if score_row:
        writer.writerow(["SCORE ORION", ""])
        writer.writerow(["Score Total",    _v(score_row.get("score"),    decimals=1)])
        writer.writerow(["Grade",          score_row.get("grade", "")])
        writer.writerow(["Rentabilidad",   _v(score_row.get("pillar_profitability"), decimals=1)])
        writer.writerow(["Crecimiento",    _v(score_row.get("pillar_growth"),        decimals=1)])
        writer.writerow(["Balance",        _v(score_row.get("pillar_balance"),       decimals=1)])
        writer.writerow(["Valuación",      _v(score_row.get("pillar_valuation"),     decimals=1)])
        writer.writerow(["Consistencia",   _v(score_row.get("pillar_consistency"),   decimals=1)])
        writer.writerow(["Momentum",       _v(score_row.get("pillar_momentum"),      decimals=1)])
        writer.writerow([])

    # ── Sección: Precio & Capitalización ─────────────────────────────────
    writer.writerow(["PRECIO & CAPITALIZACIÓN", ""])
    writer.writerow(["Precio",        _v(cur.get("share_price"), suffix=" USD")])
    writer.writerow(["Market Cap",    fmt(cur.get("market_cap"))])
    writer.writerow(["EPS TTM",       _v(summ.get("eps_ttm"),     suffix=" USD")])
    writer.writerow(["EPS Forward",   _v(cur.get("eps_forward"),  suffix=" USD")])
    writer.writerow([])

    # ── Sección: Valuación ───────────────────────────────────────────────
    writer.writerow(["VALUACIÓN", ""])
    writer.writerow(["P/E Trailing",  _v(summ.get("pe_trailing"),         suffix="x")])
    writer.writerow(["P/E Forward",   _v(summ.get("pe_forward"),          suffix="x")])
    writer.writerow(["P/B",           _v(summ.get("price_to_book"),       suffix="x")])
    writer.writerow(["P/S TTM",       _v(cur.get("price_to_sales_ttm"),   suffix="x")])
    if dcf_intrinsic is not None:
        writer.writerow(["DCF Valor Intrínseco", _v(dcf_intrinsic, suffix=" USD")])
    if dcf_upside is not None:
        writer.writerow(["DCF Upside/Downside",  _v(dcf_upside,    suffix="%")])
    writer.writerow([])

    # ── Sección: Rentabilidad ────────────────────────────────────────────
    writer.writerow(["RENTABILIDAD", ""])
    writer.writerow(["ROE (%)",        _v(summ.get("roe_pct"),                suffix="%")])
    writer.writerow(["ROA (%)",        _v(summ.get("roa_pct"),                suffix="%")])
    writer.writerow(["ROIC (%)",       _v(summ.get("roic_pct"),               suffix="%")])
    writer.writerow(["Net Margin",     _v(summ.get("net_profit_margin_pct"),  suffix="%")])
    writer.writerow(["Gross Margin",   _v(summ.get("gross_margin_pct"),       suffix="%")])
    writer.writerow(["Op. Margin",     _v(summ.get("operating_margin_pct"),   suffix="%")])
    writer.writerow(["EBITDA",         fmt(cur.get("ebitda"))])
    writer.writerow(["FCF TTM",        fmt(cur.get("free_cash_flow_ttm"))])
    writer.writerow([])

    # ── Sección: Crecimiento ─────────────────────────────────────────────
    writer.writerow(["CRECIMIENTO", ""])
    writer.writerow(["Rev. CAGR",   _v(summ.get("revenue_cagr_pct"),    suffix="%")])
    writer.writerow(["NI CAGR",     _v(summ.get("net_income_cagr_pct"), suffix="%")])
    writer.writerow(["EPS CAGR",    _v(summ.get("eps_cagr_pct"),        suffix="%")])
    writer.writerow(["FCF CAGR",    _v(summ.get("fcf_cagr_pct"),        suffix="%")])
    writer.writerow(["Div./Acción", _v(cur.get("dividend_per_share"),    suffix=" USD")])
    writer.writerow(["Div. Yield",  _v(_div_yield(cur),   suffix="%")])
    writer.writerow([])

    # ── Sección: Balance & Liquidez ──────────────────────────────────────
    writer.writerow(["BALANCE & LIQUIDEZ", ""])
    writer.writerow(["Current Ratio",  _v(summ.get("current_ratio"),   suffix="x")])
    writer.writerow(["Working Cap.",   fmt(summ.get("working_capital"))])
    writer.writerow(["Deuda Total",    fmt(cur.get("total_debt"))])
    writer.writerow(["Equity",         fmt(cur.get("equity_total"))])
    writer.writerow(["Activos Circ.",  fmt(cur.get("current_assets"))])
    writer.writerow(["Pasivos Circ.",  fmt(cur.get("current_liabilities"))])
    writer.writerow([])

    # ── Sección: WACC ────────────────────────────────────────────────────
    writer.writerow(["WACC", ""])
    writer.writerow(["WACC (%)",   _v(wacc.get("wacc"),   suffix="%")])
    writer.writerow(["Ke (%)",     _v(wacc.get("ke"),     suffix="%")])
    writer.writerow(["Kd (%)",     _v(wacc.get("kd"),     suffix="%")])

    filename = f"orion_{tk}_{date.today().isoformat()}.csv"
    return dcc.send_string(buf.getvalue(), filename)


# ─────────────────────────────────────────────────────────────────────────────
# Vista WATCHLIST
# ─────────────────────────────────────────────────────────────────────────────

def _star_color(ticker, wl_set):
    """Retorna color relleno si está en watchlist, borde si no."""
    return C["blue"] if ticker in wl_set else C["muted"]

def _star_opacity(ticker, wl_set):
    return "1" if ticker in wl_set else "0.4"


def _build_watchlist_rows(wl: list, all_scores: dict, price_map: dict) -> list:
    """Construye [header, fila1, fila2, ...] para la tabla watchlist.
    Fuente única de la UI — usada por render_watchlist_view y refresh_watchlist_table."""
    header = html.Div([
        html.Div("TICKER",  style={"flex":"1.4","color":C["muted"],"fontSize":"0.65rem","letterSpacing":"0.08em"}),
        html.Div("SECTOR",  style={"flex":"0.9","color":C["muted"],"fontSize":"0.65rem","letterSpacing":"0.08em"}),
        html.Div("SCORE",   style={"width":"48px","color":C["muted"],"fontSize":"0.65rem","textAlign":"right"}),
        html.Div("GRADO",   style={"width":"40px","color":C["muted"],"fontSize":"0.65rem","textAlign":"center"}),
        html.Div("PRECIO",  style={"width":"64px","color":C["muted"],"fontSize":"0.65rem","textAlign":"right"}),
        html.Div("MKT CAP", style={"width":"60px","color":C["muted"],"fontSize":"0.65rem","textAlign":"right"}),
        html.Div("NOTAS",   style={"flex":"2","color":C["muted"],"fontSize":"0.65rem","paddingLeft":"12px"}),
        html.Div("⇄",       style={"width":"28px","color":C["muted"],"fontSize":"0.65rem","textAlign":"center"}),
        html.Div("",        style={"width":"28px"}),
    ], style={
        "display":"flex","alignItems":"center",
        "padding":"0 0 6px 0","borderBottom":f"2px solid {C['border']}",
        "gap":"4px","marginBottom":"2px",
    })

    def _row(entry):
        tk     = entry["ticker"]
        notes  = entry["notes"] or ""
        sc     = all_scores.get(tk, {})
        price  = price_map.get(tk, {})
        score  = sc.get("score")
        grade  = sc.get("grade", "—")
        sector = sc.get("sector") or "—"
        name   = sc.get("name") or tk
        return html.Div([
            html.Div([
                html.Span(tk, className="scr-tk",
                          style={"color":C["bright"],"fontWeight":"700",
                                 "fontSize":"0.85rem","letterSpacing":"0.06em"}),
                html.Span(f"  {name[:20]}", className="scr-name",
                          style={"color":C["dim"],"fontSize":"0.68rem"}),
            ], id={"type": "wl-ticker-link", "ticker": tk},
               n_clicks=0,
               title=f"Ver análisis de {tk}",
               className="screener-ticker-link",
               style={"flex":"1.4","minWidth":"0","overflow":"hidden",
                      "whiteSpace":"nowrap","textOverflow":"ellipsis"}),
            html.Div(sector[:16], style={
                "flex":"0.9","minWidth":"0","color":C["dim"],"fontSize":"0.68rem",
                "overflow":"hidden","textOverflow":"ellipsis","whiteSpace":"nowrap",
            }),
            html.Div(f"{score:.1f}" if score else "—", style={
                "width":"48px","textAlign":"right",
                "color":C["bright"],"fontWeight":"600","fontSize":"0.85rem",
            }),
            html.Div(_grade_badge(grade), style={"width":"40px","textAlign":"center"}),
            html.Div(f"${price.get('price'):.2f}" if price.get("price") else "—",
                     style={"width":"64px","textAlign":"right",
                            "color":C["text"],"fontSize":"0.72rem"}),
            html.Div(_fmt_mktcap(price.get("market_cap")),
                     style={"width":"60px","textAlign":"right",
                            "color":C["dim"],"fontSize":"0.72rem"}),
            dcc.Input(
                id={"type": "wl-note", "ticker": tk},
                value=notes,
                placeholder="Agregar nota...",
                debounce=True,
                style={
                    "flex":"2","background":"transparent",
                    "border":f"1px solid {C['border']}","borderRadius":"4px",
                    "color":C["text"],"fontSize":"0.68rem",
                    "fontFamily":"'JetBrains Mono',monospace",
                    "padding":"3px 8px","marginLeft":"12px","outline":"none",
                },
            ),
            _compare_btn(tk, False, "compare-btn-watchlist"),
            html.Span("✕",
                id={"type": "wl-remove", "ticker": tk},
                n_clicks=0,
                title="Quitar de watchlist",
                style={"width":"28px","textAlign":"center","cursor":"pointer",
                       "color":C["muted"],"fontSize":"0.75rem","userSelect":"none"},
            ),
        ], style={
            "display":"flex","alignItems":"center","gap":"4px",
            "padding":"8px 0","borderBottom":f"1px solid {C['border']}",
        })

    return [header] + [_row(e) for e in wl]


def render_watchlist_view():
    """Vista watchlist — esqueleto; la tabla se llena por callback."""
    skeleton = html.Div("Cargando...", style={"color": C["muted"], "padding": "48px 0",
                                              "textAlign": "center", "fontSize": "0.78rem"})
    return html.Div([
        html.Div([
            html.Div([
                html.Span("WATCHLIST", style={
                    "fontSize":"0.75rem","fontWeight":"700",
                    "letterSpacing":"0.14em","color":C["dim"],
                }),
            ]),
            _sector_dropdown("wl-sector-dropdown", "TODOS", []),
        ], style={"display":"flex","justifyContent":"space-between",
                  "alignItems":"center","marginBottom":"14px"}),
        html.Div(id="watchlist-table", children=skeleton),
    ], style={"padding":"4px 0","maxWidth":"920px","margin":"0 auto"})


# ── Callback: toggle estrella desde detalle ───────────────────────────────────
@app.callback(
    Output("store-watchlist", "data"),
    Input({"type": "wl-star-detail",   "ticker": ALL}, "n_clicks"),
    Input({"type": "wl-star-screener", "ticker": ALL}, "n_clicks"),
    Input({"type": "wl-remove",        "ticker": ALL}, "n_clicks"),
    State("store-watchlist", "data"),
    prevent_initial_call=True,
)
def toggle_watchlist(clicks_detail, clicks_screener, clicks_remove, wl_store):
    ctx = callback_context
    if not ctx.triggered:
        return no_update
    if not any(clicks_detail or []) and not any(clicks_screener or []) \
            and not any(clicks_remove or []):
        return no_update

    prop = ctx.triggered[0]["prop_id"]
    try:

        info = json.loads(prop.split(".")[0])
        tk   = info["ticker"]
        action = info["type"]
    except Exception:
        return no_update

    if action == "wl-remove":
        _dm.watchlist_remove(tk)
    else:
        wl_set = _dm.watchlist_tickers()
        if tk in wl_set:
            _dm.watchlist_remove(tk)
        else:
            _dm.watchlist_add(tk)

    return list(_dm.watchlist_tickers())


# ── Callback: color de estrellas en detalle ───────────────────────────────────
@app.callback(
    Output({"type": "wl-star-detail", "ticker": ALL}, "style"),
    Input("store-watchlist", "data"),
    State({"type": "wl-star-detail", "ticker": ALL}, "id"),
    prevent_initial_call=False,
)
def update_star_detail_style(wl_data, ids):
    wl_set = set(wl_data or [])
    styles = []
    for id_dict in (ids or []):
        tk   = id_dict["ticker"]
        filled = tk in wl_set
        styles.append({
            "fontSize": "1.4rem", "marginLeft": "14px",
            "cursor": "pointer", "lineHeight": "1",
            "color": C["blue"] if filled else C["muted"],
            "opacity": "1" if filled else "0.45",
            "alignSelf": "center",
        })
    return styles


# ── Callback: color de estrellas en screener ──────────────────────────────────
@app.callback(
    Output({"type": "wl-star-screener", "ticker": ALL}, "style"),
    Input("store-watchlist", "data"),
    State({"type": "wl-star-screener", "ticker": ALL}, "id"),
    prevent_initial_call=False,
)
def update_star_screener_style(wl_data, ids):
    wl_set = set(wl_data or [])
    styles = []
    for id_dict in (ids or []):
        tk     = id_dict["ticker"]
        filled = tk in wl_set
        styles.append({
            "width": "20px", "textAlign": "center",
            "fontSize": "0.85rem", "cursor": "pointer",
            "color": C["blue"] if filled else C["muted"],
            "opacity": "1" if filled else "0.4",
            "userSelect": "none",
        })
    return styles


# ── Callback: guardar nota ─────────────────────────────────────────────────────
@app.callback(
    Output("store-watchlist", "data", allow_duplicate=True),
    Input({"type": "wl-note", "ticker": ALL}, "value"),
    State({"type": "wl-note", "ticker": ALL}, "id"),
    prevent_initial_call=True,
)
def save_wl_note(values, ids):
    ctx = callback_context
    if not ctx.triggered:
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    try:

        tk  = json.loads(prop.split(".")[0])["ticker"]
        val = ctx.triggered[0]["value"]
        _dm.watchlist_set_note(tk, val or "")
    except Exception as e:
        print(f"[save_wl_note] error: {e}")
    return no_update


# ── Callback: redibujar watchlist al cambiar el store o el sector ─────────────
@app.callback(
    Output("watchlist-table",        "children"),
    Output("wl-sector-dropdown",     "options"),
    Input("store-watchlist",         "data"),
    Input("store-wl-sector",         "data"),
    prevent_initial_call=True,
)
def refresh_watchlist_table(wl_data, sector_filter):
    wl         = _dm.watchlist_get()
    wl_set     = {r["ticker"] for r in wl}
    all_scores = {r["ticker"]: r for r in _dm.get_scores(*list(wl_set))} if wl_set else {}

    wl_sectors = sorted({all_scores[tk].get("sector") for tk in wl_set
                         if all_scores.get(tk, {}).get("sector")})
    sector_options = [{"label": "Todos los sectores", "value": "TODOS"}] + \
                     [{"label": s, "value": s} for s in wl_sectors]

    if sector_filter and sector_filter != "TODOS":
        wl = [e for e in wl
              if (all_scores.get(e["ticker"], {}).get("sector") or "") == sector_filter]

    if not wl:
        msg = "Sin tickers con ese sector." if (sector_filter and sector_filter != "TODOS") \
              else "Watchlist vacía."
        empty = html.Div([
            html.Div("★", style={"fontSize": "3rem", "color": C["muted"],
                                  "marginBottom": "12px"}),
            html.Div(msg, style={"color": C["dim"], "fontSize": "0.85rem"}),
            html.Div("Haz click en ★ en el screener o en la vista de detalle para agregar.",
                     style={"color": C["muted"], "fontSize": "0.72rem", "marginTop": "6px"},
            ) if msg == "Watchlist vacía." else None,
        ], style={"textAlign": "center", "padding": "60px 0"})
        return empty, sector_options

    price_map = _dm.get_latest_prices([e["ticker"] for e in wl])
    return _build_watchlist_rows(wl, all_scores, price_map), sector_options


@app.callback(
    Output("store-wl-sector", "data"),
    Input("wl-sector-dropdown", "value"),
    prevent_initial_call=True,
)
def set_wl_sector(value):
    return value or "TODOS"


@app.callback(
    Output("wl-sector-dropdown", "value"),
    Input("store-active-view", "data"),
    Input("store-results",     "data"),
    State("store-wl-sector",   "data"),
    State("store-active-view", "data"),
    prevent_initial_call=True,
)
def restore_wl_sector_dropdown(active_view_trigger, results_trigger,
                                stored, active_view):
    if active_view != "watchlist":
        return no_update
    return stored or "TODOS"


# ── Inicializar store-watchlist con datos de DB al cargar ─────────────────────
@app.callback(
    Output("store-watchlist", "data", allow_duplicate=True),
    Input("store-active-view", "data"),
    prevent_initial_call="initial_duplicate",
)
def init_watchlist_store(active_view):
    if active_view != "watchlist":
        return no_update
    return list(_dm.watchlist_tickers())


# ─────────────────────────────────────────────────────────────────────────────
# Botón ⇄ — Agregar al análisis
# ─────────────────────────────────────────────────────────────────────────────

@app.callback(
    Output("store-add-ticker", "data"),
    Input({"type": "compare-btn-screener",  "ticker": ALL}, "n_clicks"),
    Input({"type": "compare-btn-watchlist", "ticker": ALL}, "n_clicks"),
    State("store-results", "data"),
    prevent_initial_call=True,
)
def queue_add_ticker(clicks_s, clicks_w, current_results):
    ctx = callback_context
    if not ctx.triggered:
        return no_update
    if not any(clicks_s or []) and not any(clicks_w or []):
        return no_update
    try:

        tk = json.loads(ctx.triggered[0]["prop_id"].split(".")[0])["ticker"]
    except Exception:
        return no_update
    # Ignorar si ya está cargado
    if tk in _results_cache:
        return no_update
    return tk


@app.callback(
    Output("store-results", "data",        allow_duplicate=True),
    Output("status-bar",    "children",    allow_duplicate=True),
    Input("store-add-ticker", "data"),
    State("store-results",    "data"),
    prevent_initial_call=True,
)
def add_ticker_to_analysis(ticker, current_results):
    if not ticker:
        return no_update, no_update
    ok, msg = _load_into_analysis(ticker)
    return (_make_store() if ok else no_update), msg


def _load_into_analysis(ticker):
    """Carga ticker (DB o descarga) en _results_cache. Devuelve (ok, status_msg)."""
    raw, mets = load_ticker_data(ticker)

    if raw is None or mets is None:
        is_valid, _ = validate_ticker(ticker)
        if not is_valid:
            msg = html.Span(f"{ticker} — no encontrado",
                            style={"color": C["pink"], "fontSize": "0.72rem"})
            return False, msg
        res = collect_and_compute(ticker)
        if res:
            raw, mets = res
        else:
            msg = html.Span(f"{ticker} — error al descargar",
                            style={"color": C["orange"], "fontSize": "0.72rem"})
            return False, msg

    if raw and mets:
        # zscore si falta
        if not mets.get("zscore"):
            fx = (raw.get("fx_info", {}).get("fx_to_usd") or 1.0)
            mets["zscore"] = calc_zscore(
                raw.get("current_data", {}),
                raw.get("historical_data", {}),
                raw.get("company_info", {}),
                fx=fx,
            )
        _results_cache[ticker] = {"raw": raw, "metrics": mets}
        msg = html.Span(
            [html.Span(ticker, style={"color": C["green"], "fontWeight": "700"}),
             html.Span(" agregado al análisis", style={"color": C["dim"]})],
            style={"fontSize": "0.72rem"},
        )
        return True, msg

    return False, no_update


# ─────────────────────────────────────────────────────────────────────────────
# Click en ticker (Screener / Watchlist / Top Picks) → agregar al análisis y abrir detalle
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("store-results",       "data",     allow_duplicate=True),
    Output("store-active-view",   "data",     allow_duplicate=True),
    Output("store-active-ticker", "data",     allow_duplicate=True),
    Output("detail-tk",           "data",     allow_duplicate=True),
    Output("detail-active-tab",   "data",     allow_duplicate=True),
    Output("status-bar",          "children", allow_duplicate=True),
    Input({"type": "screener-ticker-link", "ticker": ALL}, "n_clicks"),
    Input({"type": "wl-ticker-link",       "ticker": ALL}, "n_clicks"),
    Input({"type": "tp-ticker-btn",        "ticker": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def open_ticker_from_list(_scr, _wl, _tp):
    nu = (no_update,) * 6
    ctx = callback_context
    # Ignorar disparos por re-render de la tabla (n_clicks=0)
    if not ctx.triggered or not ctx.triggered[0].get("value"):
        return nu
    try:
        tk = json.loads(ctx.triggered[0]["prop_id"].split(".")[0])["ticker"]
    except Exception:
        return nu

    if tk in _results_cache:
        return no_update, "detail", tk, tk, "metricas", no_update

    ok, msg = _load_into_analysis(tk)
    if not ok:
        return no_update, no_update, no_update, no_update, no_update, msg
    return _make_store(), "detail", tk, tk, "metricas", msg


# Startup background tasks
# ─────────────────────────────────────────────────────────────────────────────

_STARTUP_MIN_GAP_H = 6   # horas mínimas entre arranques completos

def _startup_tasks():
    return  # DEMO: datos incluidos en Data/orion.db, sin refresh al arrancar
    """
    Tareas que corren en background al lanzar el dashboard:
      1. Precio ligero (fast_info) para todos los tickers conocidos en DB
      2. Smart refresh: detecta tickers con datos nuevos en Yahoo y los actualiza
    No bloquea el inicio del servidor.
    """
    time.sleep(2)   # esperar a que el servidor Dash termine de arrancar

    # Evitar repetir el arranque completo si ya corrió hace poco (reinicios,
    # auto-reload del modo debug). ORION_FORCE_STARTUP=1 lo fuerza.
    if os.environ.get("ORION_FORCE_STARTUP") != "1":
        recent = _dm.conn.execute(
            """SELECT 1 FROM refresh_log WHERE operation='startup_price'
               AND created_at > datetime('now', ?) LIMIT 1""",
            (f"-{_STARTUP_MIN_GAP_H} hours",),
        ).fetchone()
        if recent:
            print(f"[STARTUP] Ya corrió hace menos de {_STARTUP_MIN_GAP_H}h — se omite.")
            return

    known = _dm.get_known_tickers()
    if not known:
        print("[STARTUP] Sin tickers en DB — ejecuta: python Data/data_manager.py migrate")
        return

    tickers = _dm.get_refresh_tickers()
    print(f"[STARTUP] {len(tickers)}/{len(known)} tickers a consultar "
          f"({len(known) - len(tickers)} deslistados omitidos) — actualizando precios...")
    _dm.startup_refresh(tickers)

    print("[STARTUP] Verificando staleness...")
    # Excluir los que fallaron hoy (sin precio → el full refresh también fallaría)
    _dm.smart_refresh(_dm.get_refresh_tickers(skip_failed_today=True), background=False)
    _scores_cache["ts"] = 0.0   # refrescar status en el screener
    print("[STARTUP] Background tasks completadas.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import threading
    # Con debug=True Werkzeug lanza un proceso padre (vigila archivos) y un hijo
    # (sirve la app). Solo el hijo — WERKZEUG_RUN_MAIN=true — corre el arranque.
    if False:  # DEMO: sin tareas de arranque
        threading.Thread(target=_startup_tasks, daemon=True, name="orion-startup").start()
    app.run(debug=False, port=8050, threaded=True)