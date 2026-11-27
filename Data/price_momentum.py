"""
price_momentum.py — Momentum de Precio Ajustado por Riesgo
===========================================================
Calcula el momentum de 12-1 meses (retorno de los últimos 12 meses
excluyendo el último mes) y lo ajusta por volatilidad para obtener
el ratio de Sharpe del momentum.

Métricas calculadas:
  ret_12_1    : Retorno 12m-1m (momentum clásico de Jegadeesh-Titman)
  ret_6_1     : Retorno 6m-1m (momentum de horizonte medio)
  ret_1m      : Retorno último mes (reversión corto plazo — señal opuesta)
  volatility  : Volatilidad anualizada de retornos mensuales (12m)
  sharpe_mom  : ret_12_1 / volatility (momentum ajustado por riesgo)
  momentum_score : Score 0-100 ponderando las tres señales

Interpretación del momentum_score:
  ≥ 70  → Momentum fuerte positivo
  50-69 → Momentum moderado positivo
  40-49 → Neutral
  25-39 → Momentum moderado negativo
  < 25  → Momentum fuerte negativo (posible deterioro estructural)

Uso:
    from price_momentum import calc_momentum
    result = calc_momentum(raw_data)
"""

from __future__ import annotations
import math
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe(v, default=None):
    if isinstance(v, (int, float)) and not math.isnan(float(v)):
        return float(v)
    return default


def _monthly_returns(prices: list[float]) -> list[float]:
    """Retornos mensuales simples: (p_t / p_{t-1}) - 1."""
    returns = []
    for i in range(1, len(prices)):
        if prices[i - 1] and prices[i - 1] > 0:
            returns.append(prices[i] / prices[i - 1] - 1)
        else:
            returns.append(0.0)
    return returns


def _annualized_vol(monthly_returns: list[float]) -> Optional[float]:
    """Volatilidad anualizada desde retornos mensuales. Escala: × √12."""
    n = len(monthly_returns)
    if n < 3:
        return None
    mean = sum(monthly_returns) / n
    variance = sum((r - mean) ** 2 for r in monthly_returns) / (n - 1)
    return math.sqrt(variance) * math.sqrt(12) * 100   # en porcentaje


def _percentile_rank(value: float, values: list[float]) -> float:
    """Rango percentil de `value` dentro de `values` (0-100)."""
    if not values:
        return 50.0
    below = sum(1 for v in values if v < value)
    return round(below / len(values) * 100, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Cálculo principal para un ticker
# ─────────────────────────────────────────────────────────────────────────────

def calc_momentum(raw: dict) -> dict:
    """
    Calcula el momentum de precio ajustado por riesgo para un ticker.

    Usa share_price_monthly del historical_data (60 meses disponibles).
    Necesita al menos 14 meses para calcular ret_12_1.

    Retorna dict con todas las métricas y su interpretación.
    """
    hist = raw.get("historical_data", {})
    spm  = hist.get("share_price_monthly", [])

    # Ordenar por fecha ascendente y extraer precios
    spm_sorted = sorted(spm, key=lambda x: x.get("date", ""))
    prices = [_safe(e.get("close")) for e in spm_sorted]
    prices = [p for p in prices if p is not None and p > 0]
    dates  = [e.get("date") for e in spm_sorted if _safe(e.get("close"))]

    if len(prices) < 14:
        return {
            "error":  f"Datos insuficientes ({len(prices)} meses, mínimo 14)",
            "available_months": len(prices),
        }

    # Precios clave
    p_now   = prices[-1]          # precio actual (último mes)
    p_1m    = prices[-2]          # hace 1 mes
    p_6m    = prices[-7]  if len(prices) >= 7  else None   # hace 6 meses
    p_12m   = prices[-13] if len(prices) >= 13 else None   # hace 12 meses

    # ── Retornos ──────────────────────────────────────────────────────────────

    # Retorno 12-1 meses: desde p_12m hasta p_1m (excluye el último mes)
    ret_12_1 = None
    if p_12m and p_12m > 0:
        ret_12_1 = (p_1m / p_12m - 1) * 100

    # Retorno 6-1 meses: desde p_6m hasta p_1m
    ret_6_1 = None
    if p_6m and p_6m > 0:
        ret_6_1 = (p_1m / p_6m - 1) * 100

    # Retorno 1 mes (el más reciente — señal de reversión)
    ret_1m = None
    if p_1m and p_1m > 0:
        ret_1m = (p_now / p_1m - 1) * 100

    # Retorno YTD (desde enero del año actual si disponible)
    ret_ytd = None
    current_year = dates[-1][:4] if dates else None
    if current_year:
        jan_prices = [prices[i] for i, d in enumerate(dates)
                      if d.startswith(current_year + "-01")]
        if jan_prices:
            ret_ytd = (p_now / jan_prices[0] - 1) * 100

    # ── Volatilidad ───────────────────────────────────────────────────────────
    monthly_rets_12 = _monthly_returns(prices[-13:])   # últimos 12 retornos
    vol_12m = _annualized_vol(monthly_rets_12)

    monthly_rets_all = _monthly_returns(prices)
    vol_all = _annualized_vol(monthly_rets_all)

    # ── Sharpe del momentum ───────────────────────────────────────────────────
    # Sharpe = ret_12_1 / vol_12m (sin tasa libre de riesgo — momentum puro)
    sharpe_mom = None
    if ret_12_1 is not None and vol_12m and vol_12m > 0:
        sharpe_mom = ret_12_1 / vol_12m

    # ── Score de momentum (0-100) ─────────────────────────────────────────────
    # Componentes ponderados:
    #   ret_12_1   → 45% (señal principal)
    #   ret_6_1    → 30% (señal media)
    #   ret_1m     → -15% (reversión — señal opuesta, negativa cuando alto)
    #   sharpe     → 25% (ajuste por calidad del momentum)
    # Resultado final normalizado a 0-100.

    def _score_ret(ret, excellent, good, poor):
        """Convierte retorno a score 0-100."""
        if ret is None:
            return None
        if ret >= excellent:
            return 100.0
        if ret >= good:
            return 60.0 + 40.0 * (ret - good) / (excellent - good)
        if ret >= poor:
            return 60.0 * (ret - poor) / (good - poor)
        return max(0.0, 60.0 * (ret - poor) / (good - poor))

    sc_12_1 = _score_ret(ret_12_1, excellent=40, good=10, poor=-20)
    sc_6_1  = _score_ret(ret_6_1,  excellent=25, good=5,  poor=-15)
    # ret_1m: señal invertida — retorno alto reciente → señal de reversión
    sc_1m_inv = _score_ret(-(ret_1m or 0), excellent=5, good=0, poor=-10)

    # Sharpe score
    sc_sharpe = None
    if sharpe_mom is not None:
        if sharpe_mom >= 2.0:
            sc_sharpe = 100.0
        elif sharpe_mom >= 0.5:
            sc_sharpe = 50.0 + 50.0 * (sharpe_mom - 0.5) / 1.5
        elif sharpe_mom >= -0.5:
            sc_sharpe = 50.0 * (sharpe_mom + 0.5) / 1.0
        else:
            sc_sharpe = max(0.0, 25.0 * (sharpe_mom + 1.5))

    # Promedio ponderado
    components = [
        (sc_12_1,  0.45),
        (sc_6_1,   0.30),
        (sc_1m_inv,0.10),
        (sc_sharpe,0.15),
    ]
    valid = [(s, w) for s, w in components if s is not None]
    if valid:
        total_w = sum(w for _, w in valid)
        momentum_score = sum(s * w for s, w in valid) / total_w
        momentum_score = round(max(0.0, min(100.0, momentum_score)), 1)
    else:
        momentum_score = None

    # ── Clasificación ─────────────────────────────────────────────────────────
    if momentum_score is None:
        trend = "Sin datos"
        signal = "NEUTRAL"
        description = "Datos insuficientes para calcular momentum."
    elif momentum_score >= 70:
        trend = "Fuerte positivo"
        signal = "POSITIVO"
        description = (
            f"Retorno 12-1m de {ret_12_1:+.1f}% con volatilidad controlada. "
            f"El mercado está reconociendo valor de forma sostenida."
        ) if ret_12_1 is not None else "Momentum fuerte positivo."
    elif momentum_score >= 55:
        trend = "Moderado positivo"
        signal = "POSITIVO"
        description = (
            f"Retorno 12-1m de {ret_12_1:+.1f}%. "
            f"Tendencia alcista moderada — confirma tesis fundamental."
        ) if ret_12_1 is not None else "Momentum moderado positivo."
    elif momentum_score >= 42:
        trend = "Neutral"
        signal = "NEUTRAL"
        description = "Sin tendencia clara. El precio se mueve en rango."
    elif momentum_score >= 28:
        trend = "Moderado negativo"
        signal = "NEGATIVO"
        description = (
            f"Retorno 12-1m de {ret_12_1:+.1f}%. "
            f"El mercado muestra escepticismo — revisar si hay razón fundamental."
        ) if ret_12_1 is not None else "Momentum moderado negativo."
    else:
        trend = "Fuerte negativo"
        signal = "NEGATIVO"
        description = (
            f"Retorno 12-1m de {ret_12_1:+.1f}%. "
            f"Deterioro sostenido del precio — posible value trap o problema estructural."
        ) if ret_12_1 is not None else "Momentum fuerte negativo."

    # ── Precio máx/mín 52 semanas ─────────────────────────────────────────────
    prices_52w = prices[-13:] if len(prices) >= 13 else prices
    high_52w = max(prices_52w)
    low_52w  = min(prices_52w)
    pct_from_high = ((p_now - high_52w) / high_52w * 100) if high_52w > 0 else None
    pct_from_low  = ((p_now - low_52w)  / low_52w  * 100) if low_52w  > 0 else None

    return {
        "error":         None,
        "momentum_score": momentum_score,
        "trend":         trend,
        "signal":        signal,
        "description":   description,

        "returns": {
            "ret_12_1_pct": round(ret_12_1, 2) if ret_12_1 is not None else None,
            "ret_6_1_pct":  round(ret_6_1,  2) if ret_6_1  is not None else None,
            "ret_1m_pct":   round(ret_1m,   2) if ret_1m   is not None else None,
            "ret_ytd_pct":  round(ret_ytd,  2) if ret_ytd  is not None else None,
        },
        "risk": {
            "vol_12m_ann_pct": round(vol_12m, 2) if vol_12m is not None else None,
            "vol_all_ann_pct": round(vol_all, 2) if vol_all is not None else None,
            "sharpe_mom":      round(sharpe_mom, 3) if sharpe_mom is not None else None,
        },
        "price_levels": {
            "current":       round(p_now,  2),
            "high_52w":      round(high_52w, 2),
            "low_52w":       round(low_52w,  2),
            "pct_from_high": round(pct_from_high, 1) if pct_from_high else None,
            "pct_from_low":  round(pct_from_low,  1) if pct_from_low  else None,
        },
        "sub_scores": {
            "sc_12_1":   round(sc_12_1,   1) if sc_12_1   is not None else None,
            "sc_6_1":    round(sc_6_1,    1) if sc_6_1    is not None else None,
            "sc_1m_inv": round(sc_1m_inv, 1) if sc_1m_inv is not None else None,
            "sc_sharpe": round(sc_sharpe, 1) if sc_sharpe is not None else None,
        },
        "data": {
            "months_available": len(prices),
            "date_range":      f"{dates[0]} → {dates[-1]}" if dates else None,
            "prices_12m":      [round(p, 2) for p in prices[-13:]],
            "dates_12m":       dates[-13:] if dates else [],
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Percentiles cross-seccionales (para comparar tickers entre sí)
# ─────────────────────────────────────────────────────────────────────────────

def calc_momentum_percentiles(
    momentum_results: dict[str, dict],
) -> dict[str, dict]:
    """
    Dado un dict {ticker: momentum_result}, calcula el percentil de cada
    ticker dentro del universo para ret_12_1, sharpe_mom y momentum_score.

    Útil para el screener: mostrar no solo el valor absoluto sino
    "NVDA está en percentil 92 de momentum en tu universo".

    Retorna el mismo dict con campo "percentiles" añadido a cada ticker.
    """
    # Extraer valores válidos
    ret_vals   = {tk: r["returns"]["ret_12_1_pct"]
                  for tk, r in momentum_results.items()
                  if r.get("returns", {}).get("ret_12_1_pct") is not None}
    sharpe_vals= {tk: r["risk"]["sharpe_mom"]
                  for tk, r in momentum_results.items()
                  if r.get("risk", {}).get("sharpe_mom") is not None}
    score_vals = {tk: r["momentum_score"]
                  for tk, r in momentum_results.items()
                  if r.get("momentum_score") is not None}

    all_rets   = list(ret_vals.values())
    all_sharpe = list(sharpe_vals.values())
    all_scores = list(score_vals.values())

    result = {}
    for tk, r in momentum_results.items():
        pcts = {}
        if tk in ret_vals:
            pcts["ret_12_1_pct"] = _percentile_rank(ret_vals[tk], all_rets)
        if tk in sharpe_vals:
            pcts["sharpe_mom"]   = _percentile_rank(sharpe_vals[tk], all_sharpe)
        if tk in score_vals:
            pcts["momentum_score"] = _percentile_rank(score_vals[tk], all_scores)

        result[tk] = {**r, "percentiles": pcts}

    return result
