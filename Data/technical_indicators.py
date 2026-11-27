"""
technical_indicators.py — Indicadores Técnicos para ORION
==========================================================
Descarga OHLCV diario desde yfinance y calcula:
  - RSI (14 períodos)
  - MACD (12/26/9 EMA)
  - Bandas de Bollinger (20 SMA, ±2σ)
  - Volumen relativo (vol / SMA_vol_20)

Además produce un semáforo consolidado de señal (COMPRA / NEUTRAL / VENTA)
basado en la combinación ponderada de las cuatro señales.

No depende de pandas ni numpy — pura stdlib + yfinance.
"""

from __future__ import annotations
from typing import Optional
import math
try:
    from symbols import yf_symbol
except ImportError:  # importado como paquete (Data.xxx)
    from Data.symbols import yf_symbol


# ─────────────────────────────────────────────────────────────────────────────
# Descarga de datos
# ─────────────────────────────────────────────────────────────────────────────

def fetch_ohlcv(ticker: str, period: str = "2y") -> list[dict]:
    """
    Descarga OHLCV diario desde yfinance.
    yfinance >=0.2.50 usa curl_cffi internamente — no pasar session externa.
    Retorna lista de dicts ordenada por fecha ascendente.
    """
    import yfinance as yf

    try:
        tk = yf.Ticker(yf_symbol(ticker))
        df = tk.history(period=period, interval="1d", auto_adjust=True)
    except Exception as e:
        raise RuntimeError(f"Error descargando {ticker}: {e}")

    if df is None or df.empty:
        return []

    rows = []
    for ts, row in df.iterrows():
        try:
            rows.append({
                "date":   ts.strftime("%Y-%m-%d"),
                "open":   float(row["Open"])   if row["Open"]   is not None and not math.isnan(float(row["Open"]))   else None,
                "high":   float(row["High"])   if row["High"]   is not None and not math.isnan(float(row["High"]))   else None,
                "low":    float(row["Low"])    if row["Low"]    is not None and not math.isnan(float(row["Low"]))    else None,
                "close":  float(row["Close"])  if row["Close"]  is not None and not math.isnan(float(row["Close"]))  else None,
                "volume": float(row["Volume"]) if row["Volume"] is not None and not math.isnan(float(row["Volume"])) else None,
            })
        except (TypeError, ValueError):
            continue  # fila con datos corruptos — saltar
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de series
# ─────────────────────────────────────────────────────────────────────────────

def _ema(values: list[float], period: int) -> list[Optional[float]]:
    """EMA de longitud `period`. Retorna lista con None en los primeros períodos."""
    result = [None] * len(values)
    k = 2 / (period + 1)
    # Primer EMA = SMA de los primeros `period` valores
    if len(values) < period:
        return result
    sma = sum(values[:period]) / period
    result[period - 1] = sma
    for i in range(period, len(values)):
        result[i] = values[i] * k + result[i - 1] * (1 - k)
    return result


def _sma(values: list[float], period: int) -> list[Optional[float]]:
    result = [None] * len(values)
    for i in range(period - 1, len(values)):
        result[i] = sum(values[i - period + 1: i + 1]) / period
    return result


def _std(values: list[float], period: int) -> list[Optional[float]]:
    result = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i - period + 1: i + 1]
        mu  = sum(window) / period
        var = sum((v - mu) ** 2 for v in window) / period
        result[i] = math.sqrt(var)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Indicadores
# ─────────────────────────────────────────────────────────────────────────────

def calc_rsi(closes: list[float], period: int = 14) -> list[Optional[float]]:
    """RSI de Wilder. Retorna lista con None en los primeros `period` valores."""
    n      = len(closes)
    result = [None] * n
    if n < period + 1:
        return result

    gains  = [max(closes[i] - closes[i-1], 0) for i in range(1, n)]
    losses = [max(closes[i-1] - closes[i], 0) for i in range(1, n)]

    # Primer RS = SMA de los primeros `period` gains/losses
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def _rsi(ag, al):
        if al == 0:
            return 100.0
        rs = ag / al
        return 100 - 100 / (1 + rs)

    result[period] = _rsi(avg_gain, avg_loss)

    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        result[i] = _rsi(avg_gain, avg_loss)

    return result


def calc_macd(closes: list[float],
              fast: int = 12, slow: int = 26,
              signal: int = 9) -> dict:
    """
    MACD estándar. Retorna dict:
      macd_line, signal_line, histogram — cada uno es list[Optional[float]]
    """
    ema_fast   = _ema(closes, fast)
    ema_slow   = _ema(closes, slow)
    macd_line  = [
        (f - s) if f is not None and s is not None else None
        for f, s in zip(ema_fast, ema_slow)
    ]
    # Signal = EMA(9) del MACD line — sobre los valores no-None
    valid_idx   = [i for i, v in enumerate(macd_line) if v is not None]
    valid_vals  = [macd_line[i] for i in valid_idx]
    sig_vals    = _ema(valid_vals, signal)
    signal_line = [None] * len(closes)
    for i, idx in enumerate(valid_idx):
        signal_line[idx] = sig_vals[i]

    histogram = [
        (m - s) if m is not None and s is not None else None
        for m, s in zip(macd_line, signal_line)
    ]
    return {
        "macd_line":   macd_line,
        "signal_line": signal_line,
        "histogram":   histogram,
    }


def calc_bollinger(closes: list[float],
                   period: int = 20,
                   n_std: float = 2.0) -> dict:
    """
    Bandas de Bollinger. Retorna dict: mid, upper, lower, pct_b.
    pct_b = (close - lower) / (upper - lower)  → 0=banda inf, 1=banda sup
    """
    mid   = _sma(closes, period)
    stds  = _std(closes, period)
    upper = [m + n_std * s if m is not None and s is not None else None
             for m, s in zip(mid, stds)]
    lower = [m - n_std * s if m is not None and s is not None else None
             for m, s in zip(mid, stds)]
    pct_b = []
    for c, u, l in zip(closes, upper, lower):
        if u is not None and l is not None and (u - l) > 0:
            pct_b.append((c - l) / (u - l))
        else:
            pct_b.append(None)
    return {"mid": mid, "upper": upper, "lower": lower, "pct_b": pct_b}


def calc_volume_ratio(volumes: list[Optional[float]],
                      period: int = 20) -> list[Optional[float]]:
    """Volumen / SMA(volumen, 20). >1.5 = volumen elevado."""
    vols  = [v if v is not None else 0.0 for v in volumes]
    smas  = _sma(vols, period)
    result = []
    for v, s in zip(vols, smas):
        if s and s > 0:
            result.append(round(v / s, 3))
        else:
            result.append(None)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Semáforo de señal
# ─────────────────────────────────────────────────────────────────────────────

def _signal_rsi(rsi: Optional[float]) -> tuple[str, str, float]:
    """Retorna (señal, descripción, score entre -1 y +1)."""
    if rsi is None:
        return "NEUTRAL", "Sin datos", 0.0
    if rsi <= 30:
        return "COMPRA",  f"RSI sobrevendido ({rsi:.0f})",    1.0
    if rsi <= 40:
        return "COMPRA",  f"RSI en zona baja ({rsi:.0f})",    0.5
    if rsi >= 70:
        return "VENTA",   f"RSI sobrecomprado ({rsi:.0f})",  -1.0
    if rsi >= 60:
        return "VENTA",   f"RSI en zona alta ({rsi:.0f})",   -0.5
    return "NEUTRAL",     f"RSI neutral ({rsi:.0f})",          0.0


def _signal_macd(macd_line: Optional[float],
                 signal_line: Optional[float],
                 histogram: Optional[float],
                 prev_histogram: Optional[float]) -> tuple[str, str, float]:
    if macd_line is None or signal_line is None:
        return "NEUTRAL", "Sin datos", 0.0

    above  = macd_line > signal_line
    cross  = (histogram is not None and prev_histogram is not None and
              ((histogram > 0 and prev_histogram <= 0) or
               (histogram < 0 and prev_histogram >= 0)))

    if cross and above:
        return "COMPRA",  "MACD cruzó al alza (señal reciente)", 1.0
    if cross and not above:
        return "VENTA",   "MACD cruzó a la baja (señal reciente)", -1.0
    if above:
        return "COMPRA",  f"MACD sobre señal ({macd_line:+.3f})",  0.4
    return "VENTA",       f"MACD bajo señal ({macd_line:+.3f})",  -0.4


def _signal_bollinger(pct_b: Optional[float],
                      close: float,
                      upper: Optional[float],
                      lower: Optional[float]) -> tuple[str, str, float]:
    if pct_b is None:
        return "NEUTRAL", "Sin datos", 0.0
    if pct_b <= 0.05:
        return "COMPRA",  f"Precio cerca de banda inferior ({pct_b:.0%})",  1.0
    if pct_b <= 0.20:
        return "COMPRA",  f"Precio en zona baja de banda ({pct_b:.0%})",    0.5
    if pct_b >= 0.95:
        return "VENTA",   f"Precio cerca de banda superior ({pct_b:.0%})", -1.0
    if pct_b >= 0.80:
        return "VENTA",   f"Precio en zona alta de banda ({pct_b:.0%})",   -0.5
    return "NEUTRAL",     f"Precio dentro de bandas ({pct_b:.0%})",          0.0


def _signal_volume(vol_ratio: Optional[float],
                   price_change_pct: Optional[float]) -> tuple[str, str, float]:
    if vol_ratio is None:
        return "NEUTRAL", "Sin datos", 0.0
    high_vol = vol_ratio >= 1.5
    if not high_vol:
        return "NEUTRAL", f"Volumen normal ({vol_ratio:.1f}x promedio)", 0.0
    # Volumen alto: confirma dirección del precio
    if price_change_pct and price_change_pct > 0:
        return "COMPRA",  f"Volumen alto con precio al alza ({vol_ratio:.1f}x)",  0.6
    if price_change_pct and price_change_pct < 0:
        return "VENTA",   f"Volumen alto con precio a la baja ({vol_ratio:.1f}x)", -0.6
    return "NEUTRAL",     f"Volumen alto sin dirección clara ({vol_ratio:.1f}x)",   0.0


def build_signal(rsi_val, macd_val, sig_val, hist_val, prev_hist,
                 pct_b, close, upper, lower, vol_ratio,
                 price_change_pct) -> dict:
    """
    Consolida las 4 señales en un semáforo único.
    Pesos: MACD 35%, Bollinger 30%, RSI 25%, Volumen 10%.
    """
    s_rsi,  d_rsi,  sc_rsi  = _signal_rsi(rsi_val)
    s_macd, d_macd, sc_macd = _signal_macd(macd_val, sig_val, hist_val, prev_hist)
    s_bb,   d_bb,   sc_bb   = _signal_bollinger(pct_b, close, upper, lower)
    s_vol,  d_vol,  sc_vol  = _signal_volume(vol_ratio, price_change_pct)

    weights = {"macd": 0.35, "bb": 0.30, "rsi": 0.25, "vol": 0.10}
    score   = (sc_macd * weights["macd"] + sc_bb   * weights["bb"] +
               sc_rsi  * weights["rsi"]  + sc_vol  * weights["vol"])

    if score >= 0.30:
        overall = "COMPRA"
    elif score <= -0.30:
        overall = "VENTA"
    else:
        overall = "NEUTRAL"

    return {
        "overall":  overall,
        "score":    round(score, 3),
        "signals": {
            "rsi":       {"signal": s_rsi,  "detail": d_rsi,  "score": round(sc_rsi,  2)},
            "macd":      {"signal": s_macd, "detail": d_macd, "score": round(sc_macd, 2)},
            "bollinger": {"signal": s_bb,   "detail": d_bb,   "score": round(sc_bb,   2)},
            "volume":    {"signal": s_vol,  "detail": d_vol,  "score": round(sc_vol,  2)},
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Función principal
# ─────────────────────────────────────────────────────────────────────────────

def run_technical_analysis(ticker: str, period: str = "2y") -> dict:
    """
    Descarga datos y calcula todos los indicadores para un ticker.

    Retorna dict con:
        dates, closes, highs, lows, volumes  — listas de la misma longitud
        rsi, macd, bollinger, volume_ratio   — indicadores calculados
        signal                               — semáforo consolidado
        last                                 — valores más recientes
        error                                — None si ok, str si falló
    """
    try:
        rows = fetch_ohlcv(ticker, period)
    except Exception as e:
        return {"error": f"Error descargando datos: {e}"}

    if len(rows) < 30:
        return {"error": f"Datos insuficientes ({len(rows)} días). Mínimo 30 requerido."}

    dates   = [r["date"]   for r in rows]
    closes  = [r["close"]  for r in rows if r["close"]  is not None]
    highs   = [r["high"]   for r in rows if r["high"]   is not None]
    lows    = [r["low"]    for r in rows if r["low"]    is not None]
    volumes = [r["volume"] for r in rows]

    # Asegurar que todas las listas tienen la misma longitud
    n = min(len(dates), len(closes), len(highs), len(lows), len(volumes))
    dates, closes, highs, lows, volumes = (
        dates[:n], closes[:n], highs[:n], lows[:n], volumes[:n]
    )

    # ── Calcular indicadores ──────────────────────────────────────────────────
    rsi_vals  = calc_rsi(closes)
    macd_data = calc_macd(closes)
    bb_data   = calc_bollinger(closes)
    vol_ratio = calc_volume_ratio(volumes)

    # ── Valores más recientes ─────────────────────────────────────────────────
    last_close  = closes[-1]
    last_rsi    = next((v for v in reversed(rsi_vals)  if v is not None), None)
    last_macd   = next((v for v in reversed(macd_data["macd_line"])   if v is not None), None)
    last_sig    = next((v for v in reversed(macd_data["signal_line"]) if v is not None), None)
    last_hist   = next((v for v in reversed(macd_data["histogram"])   if v is not None), None)
    last_pct_b  = next((v for v in reversed(bb_data["pct_b"])         if v is not None), None)
    last_upper  = next((v for v in reversed(bb_data["upper"])         if v is not None), None)
    last_lower  = next((v for v in reversed(bb_data["lower"])         if v is not None), None)
    last_mid    = next((v for v in reversed(bb_data["mid"])           if v is not None), None)
    last_vol_r  = next((v for v in reversed(vol_ratio)                if v is not None), None)

    # Histograma anterior para detectar cruce
    hist_vals_clean = [v for v in macd_data["histogram"] if v is not None]
    prev_hist = hist_vals_clean[-2] if len(hist_vals_clean) >= 2 else None

    # Variación diaria del precio
    price_change_pct = ((closes[-1] - closes[-2]) / closes[-2] * 100
                        if len(closes) >= 2 and closes[-2] != 0 else None)

    signal = build_signal(
        last_rsi, last_macd, last_sig, last_hist, prev_hist,
        last_pct_b, last_close, last_upper, last_lower,
        last_vol_r, price_change_pct,
    )

    return {
        "error":   None,
        "ticker":  ticker,
        "n_days":  n,
        "dates":   dates,
        "closes":  closes,
        "highs":   highs,
        "lows":    lows,
        "volumes": volumes,
        "rsi":          rsi_vals,
        "macd":         macd_data,
        "bollinger":    bb_data,
        "volume_ratio": vol_ratio,
        "signal":       signal,
        "last": {
            "close":         round(last_close,  2) if last_close  is not None else None,
            "rsi":           round(last_rsi,    1) if last_rsi    is not None else None,
            "macd":          round(last_macd,   4) if last_macd   is not None else None,
            "macd_signal":   round(last_sig,    4) if last_sig    is not None else None,
            "macd_hist":     round(last_hist,   4) if last_hist   is not None else None,
            "bb_upper":      round(last_upper,  2) if last_upper  is not None else None,
            "bb_mid":        round(last_mid,    2) if last_mid    is not None else None,
            "bb_lower":      round(last_lower,  2) if last_lower  is not None else None,
            "bb_pct_b":      round(last_pct_b,  3) if last_pct_b  is not None else None,
            "vol_ratio":     round(last_vol_r,  2) if last_vol_r  is not None else None,
            "price_chg_pct": round(price_change_pct, 2) if price_change_pct is not None else None,
        },
    }