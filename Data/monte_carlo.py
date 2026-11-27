"""
monte_carlo.py — Simulación Monte Carlo para Valuación
=======================================================
Corre N simulaciones del DCF perturbando los inputs clave con distribuciones
de probabilidad calibradas a partir de los datos históricos del ticker.

Variables estocásticas:
  - WACC              : Normal(μ=wacc_base, σ=sigma_wacc)
  - FCF margin        : Normal truncada(μ=margin_base, σ=sigma_margin), min=0
  - Crecimiento g1    : Normal(μ=g1_base, σ=sigma_g), acotado [g_terminal, cap]
  - Terminal growth   : Normal(μ=g_term_base, σ=0.3), acotado [0.5, 4.0]

Outputs:
  - prices       : array de N precios intrínsecos simulados
  - stats        : media, mediana, std, percentiles (5,10,25,50,75,90,95)
  - var          : Value at Risk al 5% y 1% (lado bajista y alcista)
  - prob_upside  : P(precio_intrínseco > precio_actual)
  - inputs_used  : resumen de parámetros de la simulación
"""

from __future__ import annotations
import math
import statistics
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Helpers estadísticos (sin numpy — pura stdlib)
# ─────────────────────────────────────────────────────────────────────────────

def _box_muller() -> tuple[float, float]:
    """Genera dos valores N(0,1) independientes via Box-Muller."""
    import random, math
    while True:
        u1 = random.random()
        u2 = random.random()
        if u1 > 0:
            break
    z0 = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    z1 = math.sqrt(-2 * math.log(u1)) * math.sin(2 * math.pi * u2)
    return z0, z1


def _normal_samples(n: int, mu: float, sigma: float) -> list[float]:
    """N muestras de Normal(mu, sigma)."""
    samples = []
    pairs = (n + 1) // 2
    for _ in range(pairs):
        z0, z1 = _box_muller()
        samples.append(mu + sigma * z0)
        samples.append(mu + sigma * z1)
    return samples[:n]


def _truncated_normal(n: int, mu: float, sigma: float,
                      lo: float = 0.0, hi: float = float("inf")) -> list[float]:
    """N muestras de Normal(mu, sigma) acotada en [lo, hi] por rechazo."""
    import random
    results, attempts = [], 0
    while len(results) < n and attempts < n * 50:
        z0, z1 = _box_muller()
        for z in (z0, z1):
            v = mu + sigma * z
            if lo <= v <= hi:
                results.append(v)
            if len(results) >= n:
                break
        attempts += 1
    # Completar con mu si agotamos intentos
    while len(results) < n:
        results.append(mu)
    return results[:n]


def _percentile(sorted_data: list[float], p: float) -> float:
    """Percentil p (0-100) de una lista ya ordenada."""
    n = len(sorted_data)
    if n == 0:
        return 0.0
    idx = (p / 100) * (n - 1)
    lo  = int(idx)
    hi  = min(lo + 1, n - 1)
    return sorted_data[lo] + (idx - lo) * (sorted_data[hi] - sorted_data[lo])


# ─────────────────────────────────────────────────────────────────────────────
# DCF core (inline — sin importar financial_dcf para evitar dependencias)
# ─────────────────────────────────────────────────────────────────────────────

def _project_3phase(fcf0: float, g1: float, g_term: float,
                    years: int = 10) -> list[float]:
    """Proyección 3 fases simplificada para Monte Carlo."""
    phase1_end = 3
    phase2_end = 7
    g_mid = (g1 + g_term) / 2
    fcf, fcfs = fcf0, []
    for i in range(1, years + 1):
        if i <= phase1_end:
            g = g1
        elif i <= phase2_end:
            t = (i - phase1_end) / (phase2_end - phase1_end)
            g = g1 + (g_mid - g1) * t
        else:
            t = (i - phase2_end) / max(years - phase2_end, 1)
            g = g_mid + (g_term - g_mid) * t
        fcf *= (1 + g / 100)
        fcfs.append(fcf)
    return fcfs


def _project_mature(fcf0: float, g: float, years: int = 10) -> list[float]:
    fcf, fcfs = fcf0, []
    for _ in range(years):
        fcf *= (1 + g / 100)
        fcfs.append(fcf)
    return fcfs


def _dcf_price(fcfs: list[float], wacc_pct: float,
               g_term_pct: float, shares: float) -> Optional[float]:
    r = wacc_pct / 100
    g = g_term_pct / 100
    if r <= g:
        g = r - 0.005
    if shares <= 0:
        return None
    pv    = sum(f / (1 + r) ** i for i, f in enumerate(fcfs, 1))
    tv    = fcfs[-1] * (1 + g) / (r - g)
    pv_tv = tv / (1 + r) ** len(fcfs)
    return (pv + pv_tv) / shares


# ─────────────────────────────────────────────────────────────────────────────
# Estimación de sigma de WACC desde beta
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_wacc_sigma(beta: Optional[float], sector: Optional[str]) -> float:
    """
    Estima la desviación estándar del WACC a partir del beta del ticker.
    Regla: sigma_wacc ≈ |beta| × 1.5, acotado entre 1.0 y 4.0.
    Sectores defensivos (utilities, consumer defensive) → sigma más baja.
    """
    base = abs(beta) * 1.5 if beta and beta != 0 else 2.0
    defensive = sector in ("Utilities", "Consumer Defensive", "Real Estate")
    if defensive:
        base = min(base, 1.5)
    return max(1.0, min(4.0, round(base, 2)))


def _estimate_margin_sigma(fcf_series: list, rev_series: list) -> float:
    """
    Sigma del FCF margin basado en la volatilidad histórica real.
    Usa el coeficiente de variación de los márgenes anuales positivos.
    """
    rev_by_yr = {e.get("year"): e.get("revenue") for e in rev_series
                 if isinstance(e.get("revenue"), (int, float))}
    margins = []
    for e in fcf_series:
        yr  = e.get("year")
        fcf = e.get("free_cash_flow")
        rev = rev_by_yr.get(yr)
        if (isinstance(fcf, (int, float)) and isinstance(rev, (int, float))
                and rev > 0 and fcf > 0):
            margins.append(fcf / rev * 100)
    if len(margins) < 2:
        return 4.0   # default conservador
    mu  = sum(margins) / len(margins)
    std = math.sqrt(sum((m - mu) ** 2 for m in margins) / len(margins))
    # sigma = std real, acotada entre 1.5% y 8%
    return max(1.5, min(8.0, round(std, 2)))


# ─────────────────────────────────────────────────────────────────────────────
# Función principal
# ─────────────────────────────────────────────────────────────────────────────

def run_monte_carlo(
    raw_data:     dict,
    metrics:      dict,
    dcf_result:   dict,
    n_sims:       int   = 50_000,
    sigma_wacc:   Optional[float] = None,   # None → auto desde beta
    sigma_growth: Optional[float] = None,   # None → auto desde CV de márgenes
    sigma_margin: Optional[float] = None,   # None → auto desde CV de márgenes
    seed:         Optional[int]   = 42,
) -> dict:
    """
    Corre N simulaciones Monte Carlo del DCF y retorna la distribución
    de precios intrínsecos con estadísticas y VaR.

    Parámetros:
        raw_data    : output de collect_financial_data()
        metrics     : output de calculate_all_metrics()
        dcf_result  : output de run_dcf() — usa sus inputs como base
        n_sims      : número de simulaciones (default 50,000)
        sigma_wacc  : desviación estándar del WACC en pp (auto si None)
        sigma_growth: sigma de la tasa de crecimiento fase 1 en pp
        sigma_margin: sigma del FCF margin normalizado en pp
        seed        : semilla aleatoria para reproducibilidad

    Retorna dict con:
        prices          : lista de n_sims precios intrínsecos
        stats           : {mean, median, std, p5, p10, p25, p50, p75, p90, p95}
        var             : {var5, var1, cvar5} — VaR y CVaR en precio
        prob_upside     : P(precio_intrínseco > precio_actual) en %
        prob_downside   : P(precio_intrínseco < precio_actual) en %
        inputs_used     : parámetros efectivos de la simulación
        price_actual    : precio actual de mercado
        strategy        : estrategia DCF usada (mature / hypergrowth / recovery)
    """
    import random
    if seed is not None:
        random.seed(seed)

    # ── Extraer inputs base del DCF ───────────────────────────────────────────
    cur       = raw_data.get("current_data",    {})
    hist      = raw_data.get("historical_data", {})
    comp      = raw_data.get("company_info",    {})
    dcf_inp   = dcf_result.get("inputs",        {})
    strategy  = dcf_result.get("strategy",      "mature")
    scen_base = dcf_result.get("scenarios",     {}).get("base", {})

    price_actual = dcf_inp.get("price")
    shares       = dcf_inp.get("shares")
    wacc_base    = dcf_inp.get("wacc_base_pct",   10.0)
    g_term_base  = dcf_inp.get("terminal_g_pct",   2.0)
    fcf0         = dcf_inp.get("fcf_normalized")
    margin_base  = dcf_inp.get("fcf_margin_norm_pct", 10.0)
    rev_ttm      = dcf_inp.get("revenue_ttm")

    # Tasa de crecimiento base según estrategia
    if strategy == "hypergrowth":
        g1_base = scen_base.get("growth_rate_pct") or dcf_inp.get("ref_growth_pct", 20.0)
        cap_g1  = 45.0
    else:
        g1_base = dcf_inp.get("ref_growth_pct", 8.0)
        cap_g1  = 30.0

    if not fcf0 or not shares or shares <= 0:
        return {"error": "Datos insuficientes para la simulación (FCF o shares nulos)."}

    # ── Calibrar sigmas automáticamente si no se pasan ────────────────────────
    beta    = cur.get("beta")
    sector  = comp.get("sector")
    fcf_ser = hist.get("free_cash_flow_history", [])
    rev_ser = hist.get("revenue_history",        [])

    eff_sigma_wacc   = sigma_wacc   if sigma_wacc   is not None else _estimate_wacc_sigma(beta, sector)
    eff_sigma_margin = sigma_margin if sigma_margin is not None else _estimate_margin_sigma(fcf_ser, rev_ser)
    # sigma_growth: por defecto 1/3 del rango bear→bull
    if sigma_growth is not None:
        eff_sigma_growth = sigma_growth
    else:
        bear_g = dcf_result.get("scenarios", {}).get("bear", {}).get("growth_rate_pct", g1_base * 0.7)
        bull_g = dcf_result.get("scenarios", {}).get("bull", {}).get("growth_rate_pct", g1_base * 1.2)
        eff_sigma_growth = max(1.0, (bull_g - bear_g) / 4)

    # ── Generar muestras ──────────────────────────────────────────────────────
    waccs    = _normal_samples(n_sims, wacc_base,  eff_sigma_wacc)
    growths  = _truncated_normal(n_sims, g1_base,  eff_sigma_growth,
                                 lo=g_term_base + 0.5, hi=cap_g1)
    margins  = _truncated_normal(n_sims, margin_base, eff_sigma_margin,
                                 lo=0.1, hi=margin_base * 3)
    g_terms  = _truncated_normal(n_sims, g_term_base, 0.3, lo=0.5, hi=4.0)

    # ── Simulación ────────────────────────────────────────────────────────────
    prices = []
    for i in range(n_sims):
        w  = max(waccs[i],   3.0)   # piso de WACC
        g1 = growths[i]
        gt = min(g_terms[i], w - 0.5)  # g_term siempre < WACC

        # FCF base estocástico desde margin simulado × revenue
        if rev_ttm and rev_ttm > 0:
            fcf_sim = (margins[i] / 100) * rev_ttm
        else:
            fcf_sim = fcf0

        fcf_sim = max(fcf_sim, fcf0 * 0.1)   # piso: 10% del FCF base

        # Proyección según estrategia
        if strategy == "hypergrowth":
            fcfs = _project_3phase(fcf_sim, g1, gt)
        else:
            fcfs = _project_mature(fcf_sim, g1)

        p = _dcf_price(fcfs, w, gt, shares)
        if p and p > 0:
            prices.append(p)

    if not prices:
        return {"error": "La simulación no produjo resultados válidos."}

    # ── Estadísticas ─────────────────────────────────────────────────────────
    prices_sorted = sorted(prices)
    n_valid       = len(prices_sorted)

    mean_p   = sum(prices_sorted) / n_valid
    median_p = _percentile(prices_sorted, 50)
    variance = sum((p - mean_p) ** 2 for p in prices_sorted) / n_valid
    std_p    = math.sqrt(variance)

    pcts = {
        "p1":  _percentile(prices_sorted,  1),
        "p5":  _percentile(prices_sorted,  5),
        "p10": _percentile(prices_sorted, 10),
        "p25": _percentile(prices_sorted, 25),
        "p50": median_p,
        "p75": _percentile(prices_sorted, 75),
        "p90": _percentile(prices_sorted, 90),
        "p95": _percentile(prices_sorted, 95),
        "p99": _percentile(prices_sorted, 99),
    }

    # VaR y CVaR (sobre distribución de precios intrínsecos)
    var_5  = pcts["p5"]   # 5% de simulaciones producen precio <= var_5
    var_1  = pcts["p1"]
    # CVaR 5%: promedio del peor 5%
    cutoff = int(0.05 * n_valid)
    cvar_5 = sum(prices_sorted[:cutoff]) / cutoff if cutoff > 0 else var_5

    # Probabilidad de que el intrínseco supere el precio actual
    prob_upside   = None
    prob_downside = None
    if price_actual and price_actual > 0:
        above = sum(1 for p in prices_sorted if p > price_actual)
        prob_upside   = round(above / n_valid * 100, 1)
        prob_downside = round(100 - prob_upside, 1)

    # Histograma (50 bins) para visualización
    p_min, p_max = prices_sorted[0], prices_sorted[-1]
    n_bins = 60
    bin_w  = (p_max - p_min) / n_bins if p_max > p_min else 1
    bins   = [p_min + i * bin_w for i in range(n_bins + 1)]
    counts = [0] * n_bins
    for p in prices_sorted:
        idx = min(int((p - p_min) / bin_w), n_bins - 1)
        counts[idx] += 1
    bin_centers = [round((bins[i] + bins[i+1]) / 2, 2) for i in range(n_bins)]

    return {
        "n_sims":        n_valid,
        "strategy":      strategy,
        "price_actual":  price_actual,
        "stats": {
            "mean":   round(mean_p,   2),
            "median": round(median_p, 2),
            "std":    round(std_p,    2),
            **{k: round(v, 2) for k, v in pcts.items()},
        },
        "var": {
            "var_5_pct":  round(var_5,  2),
            "var_1_pct":  round(var_1,  2),
            "cvar_5_pct": round(cvar_5, 2),
        },
        "prob_upside":   prob_upside,
        "prob_downside": prob_downside,
        "histogram": {
            "x":      bin_centers,
            "counts": counts,
        },
        "inputs_used": {
            "wacc_base_pct":     round(wacc_base,        2),
            "sigma_wacc_pct":    round(eff_sigma_wacc,   2),
            "g1_base_pct":       round(g1_base,          2),
            "sigma_growth_pct":  round(eff_sigma_growth, 2),
            "margin_base_pct":   round(margin_base,      2),
            "sigma_margin_pct":  round(eff_sigma_margin, 2),
            "g_term_base_pct":   round(g_term_base,      2),
            "fcf0":              round(fcf0,              0),
            "shares":            shares,
            "beta":              beta,
            "sector":            sector,
        },
    }
