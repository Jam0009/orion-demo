"""
sector_comparables.py — Comparables Sectoriales para ORION
===========================================================
Calcula percentiles de métricas clave dentro del sector de cada ticker,
usando únicamente los datos ya en DB (metrics_snapshot + ticker_meta).

Sin llamadas adicionales a APIs. Se cachea en memoria al iniciar.

Uso:
    from sector_comparables import SectorComparables
    sc = SectorComparables(dm)          # dm = DataManager instance
    sc.build()                          # construye percentiles desde DB

    result = sc.get_percentiles("LULU")
    # {"roe_pct": {"value": 35.2, "percentile": 82, "sector": "Consumer Cyclical",
    #              "sector_median": 18.4, "sector_n": 46}, ...}
"""

from __future__ import annotations
import json
import math
import logging
from typing import Optional

logger = logging.getLogger("orion.sector_comparables")

# ─────────────────────────────────────────────────────────────────────────────
# Métricas a comparar y sus propiedades
# ─────────────────────────────────────────────────────────────────────────────

# (key_in_summary, label, higher_is_better, min_valid, max_valid)
# min/max_valid: rango razonable para filtrar outliers contables
METRICS_DEF = [
    # Rentabilidad
    ("roe_pct",                "ROE",              True,  -200,  500),
    ("roa_pct",                "ROA",              True,  -50,   100),
    ("roic_pct",               "ROIC",             True,  -100,  300),
    ("net_profit_margin_pct",  "Margen Neto",      True,  -100,  80),
    ("gross_margin_pct",       "Margen Bruto",     True,  0,     100),
    ("operating_margin_pct",   "Margen Operativo", True,  -100,  80),
    # Crecimiento
    ("revenue_cagr_pct",       "Revenue CAGR",     True,  -50,   200),
    ("eps_cagr_pct",           "EPS CAGR",         True,  -100,  300),
    ("fcf_cagr_pct",           "FCF CAGR",         True,  -100,  300),
    # Valoración (higher P/E = más caro = lower_is_better para "barato")
    ("pe_trailing",            "P/E Trailing",     False, 0,     500),
    ("pe_forward",             "P/E Forward",      False, 0,     300),
    ("price_to_book",          "P/B",              False, 0,     100),
    # Liquidez
    ("current_ratio",          "Current Ratio",    True,  0,     20),
]

# Fuente alternativa para métricas no en summary
METRICS_FROM_CURRENT = {
    "price_to_sales_ttm": ("P/S", False, 0, 50),
}

MIN_SECTOR_N = 8   # mínimo tickers para mostrar percentil


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe(v, default=None):
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def _percentile_rank(value: float, sorted_values: list[float]) -> float:
    """Percentil de `value` dentro de `sorted_values` (0-100, interpolado)."""
    n = len(sorted_values)
    if n == 0:
        return 50.0
    below = sum(1 for v in sorted_values if v < value)
    equal = sum(1 for v in sorted_values if v == value)
    # Interpolación: percentil del punto medio del grupo igual
    return round((below + equal * 0.5) / n * 100, 1)


def _median(sorted_values: list[float]) -> Optional[float]:
    n = len(sorted_values)
    if n == 0:
        return None
    if n % 2 == 1:
        return sorted_values[n // 2]
    return (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2


def _pct_color(percentile: float, higher_is_better: bool) -> str:
    """Retorna 'green' | 'orange' | 'red' según el percentil."""
    p = percentile if higher_is_better else (100 - percentile)
    if p >= 65:
        return "green"
    if p >= 35:
        return "orange"
    return "red"


# ─────────────────────────────────────────────────────────────────────────────
# SectorComparables
# ─────────────────────────────────────────────────────────────────────────────

class SectorComparables:
    """
    Construye y cachea las distribuciones sectoriales de métricas clave.

    Uso típico:
        sc = SectorComparables(dm)
        sc.build()
        pcts = sc.get_percentiles("LULU")
    """

    def __init__(self, dm):
        self.dm          = dm
        self._built      = False
        # {sector: {metric_key: sorted_list_of_values}}
        self._sector_data: dict[str, dict[str, list[float]]] = {}
        # {ticker: sector}
        self._ticker_sector: dict[str, str] = {}
        # {ticker: {metric_key: value}}
        self._ticker_values: dict[str, dict[str, float]] = {}

    # ── Construcción ──────────────────────────────────────────────────────────

    def build(self) -> None:
        """
        Lee todos los tickers de metrics_snapshot, extrae las métricas
        definidas en METRICS_DEF y construye las distribuciones por sector.
        """
        conn = self.dm.conn

        rows = conn.execute("""
            SELECT ms.ticker, m.sector, ms.metrics_json, ms.raw_json
            FROM metrics_snapshot ms
            JOIN ticker_meta m ON ms.ticker = m.ticker
            WHERE m.sector IS NOT NULL
            GROUP BY ms.ticker
        """).fetchall()

        sector_raw: dict[str, dict[str, list[float]]] = {}
        ticker_values: dict[str, dict[str, float]]    = {}
        ticker_sector: dict[str, str]                 = {}

        for row in rows:
            tk     = row["ticker"]
            sector = row["sector"]
            if not sector:
                continue

            try:
                mets = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
                raw  = json.loads(row["raw_json"])     if row["raw_json"]     else {}
            except Exception:
                continue

            summ = mets.get("summary", {})
            cur  = raw.get("current_data", {})

            ticker_sector[tk] = sector
            if sector not in sector_raw:
                sector_raw[sector] = {m[0]: [] for m in METRICS_DEF}
                for k in METRICS_FROM_CURRENT:
                    sector_raw[sector][k] = []

            vals = {}

            # Métricas desde summary
            for key, label, hib, lo, hi in METRICS_DEF:
                v = _safe(summ.get(key))
                if v is not None and lo <= v <= hi:
                    sector_raw[sector][key].append(v)
                    vals[key] = v

            # Métricas desde current_data
            for key, (label, hib, lo, hi) in METRICS_FROM_CURRENT.items():
                v = _safe(cur.get(key))
                if v is not None and lo <= v <= hi:
                    sector_raw[sector][key].append(v)
                    vals[key] = v

            ticker_values[tk] = vals

        # Ordenar las listas para percentile_rank eficiente
        for sector, metrics in sector_raw.items():
            for key in metrics:
                metrics[key].sort()

        self._sector_data   = sector_raw
        self._ticker_values = ticker_values
        self._ticker_sector = ticker_sector
        self._built         = True

        n_sectors = len(sector_raw)
        n_tickers = len(ticker_values)
        logger.info(f"SectorComparables: {n_tickers} tickers, {n_sectors} sectores")

    # ── Consulta ──────────────────────────────────────────────────────────────

    def get_percentiles(self, ticker: str) -> dict:
        """
        Retorna los percentiles sectoriales para un ticker.

        Retorna dict con:
          sector      : nombre del sector
          sector_n    : número de tickers en el sector
          has_data    : True si hay suficientes datos (≥ MIN_SECTOR_N)
          metrics     : {key: {value, percentile, sector_median, sector_p25,
                               sector_p75, higher_is_better, color, label}}
        """
        if not self._built:
            self.build()

        sector = self._ticker_sector.get(ticker)
        if not sector:
            return {"sector": None, "has_data": False, "metrics": {}}

        sector_metrics = self._sector_data.get(sector, {})
        ticker_vals    = self._ticker_values.get(ticker, {})

        result_metrics = {}

        all_metric_defs = list(METRICS_DEF) + [
            (k, v[0], v[1], v[2], v[3])
            for k, v in METRICS_FROM_CURRENT.items()
        ]

        for key, label, hib, lo, hi in all_metric_defs:
            sorted_vals = sector_metrics.get(key, [])
            n           = len(sorted_vals)
            val         = ticker_vals.get(key)

            if val is None or n < MIN_SECTOR_N:
                result_metrics[key] = {
                    "value":            val,
                    "percentile":       None,
                    "sector_median":    _median(sorted_vals) if sorted_vals else None,
                    "sector_p25":       sorted_vals[int(0.25 * n)] if n >= 4 else None,
                    "sector_p75":       sorted_vals[int(0.75 * n)] if n >= 4 else None,
                    "sector_n":         n,
                    "higher_is_better": hib,
                    "color":            "dim",
                    "label":            label,
                    "has_data":         n >= MIN_SECTOR_N,
                }
                continue

            pct = _percentile_rank(val, sorted_vals)
            col = _pct_color(pct, hib)

            result_metrics[key] = {
                "value":            round(val, 4),
                "percentile":       pct,
                "sector_median":    round(_median(sorted_vals), 4),
                "sector_p25":       round(sorted_vals[int(0.25 * n)], 4),
                "sector_p75":       round(sorted_vals[int(0.75 * n)], 4),
                "sector_n":         n,
                "higher_is_better": hib,
                "color":            col,
                "label":            label,
                "has_data":         True,
            }

        sector_n = max(
            (len(v) for v in sector_metrics.values() if v),
            default=0,
        )

        return {
            "sector":   sector,
            "sector_n": sector_n,
            "has_data": sector_n >= MIN_SECTOR_N,
            "metrics":  result_metrics,
        }

    def sector_summary(self) -> dict:
        """Resumen de cuántos tickers y qué sectores hay disponibles."""
        if not self._built:
            self.build()
        return {
            sector: max((len(v) for v in metrics.values() if v), default=0)
            for sector, metrics in self._sector_data.items()
        }
