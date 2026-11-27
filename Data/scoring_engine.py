"""
ORION — Scoring Engine
======================
Calcula un score 0-100 para cada ticker basado en 6 pilares financieros.
Los pesos de los pilares son configurables desde el dashboard.

Pilares:
  1. Rentabilidad   — ROIC, ROE, margen neto, margen operativo
  2. Crecimiento    — CAGR revenue, EPS, FCF
  3. Balance        — Deuda/Equity, current ratio, Z-score
  4. Valoración     — P/E, P/S, P/FCF vs sector + vs historial propio
  5. Consistencia   — Volatilidad de márgenes, % periodos positivos
  6. Momentum       — Retorno 12-1m ajustado por riesgo (Sharpe)

Categorías:
  A+  90-100   Calidad excepcional
  A   75-89    Alta calidad
  B   55-74    Calidad moderada
  C   35-54    Por debajo del promedio
  D    0-34    Descartable / alto riesgo

Uso:
    from scoring_engine import ScoringEngine
    engine = ScoringEngine()
    result = engine.score(raw, mets)
    # result["score"]     → 0-100
    # result["grade"]     → "A", "B+", etc.
    # result["pillar"]    → dict con score por pilar
    # result["detail"]    → dict con métricas usadas y sus sub-scores
"""

from __future__ import annotations
import math
import sys
import os
from typing import Optional

# price_momentum está en el mismo directorio Data/
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    from price_momentum import calc_momentum as _calc_momentum
    _MOMENTUM_AVAILABLE = True
except ImportError:
    _MOMENTUM_AVAILABLE = False

# ──────────────────────────────────────────────────────────────────────────────
# Categorías y umbrales
# ──────────────────────────────────────────────────────────────────────────────

GRADE_THRESHOLDS = [
    (90, "A+"),
    (75, "A"),
    (55, "B"),
    (35, "C"),
    ( 0, "D"),
]

def score_to_grade(score: float) -> str:
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "D"


# ──────────────────────────────────────────────────────────────────────────────
# Pesos por defecto por sector
# Los pesos deben sumar 1.0. El dashboard puede sobrescribirlos.
# ──────────────────────────────────────────────────────────────────────────────

# Pesos por defecto para empresas no financieras
# v3 calibrado 2026-04-09: val 0.18→0.08, cons 0.08→0.18
# Backtest 1995-2021 (largecap S&P500): α+5y +68.9% vs SPY (+5.1pp sobre baseline)
# sin degradar α+1y (+8.2%) ni α+3y (+28.1%)
_DEFAULT_WEIGHTS = {
    "profitability": 0.22,
    "growth":        0.22,
    "balance":       0.18,
    "valuation":     0.08,
    "consistency":   0.18,
    "momentum":      0.12,
}

# Ajustes sectoriales — solo se definen los pilares que difieren
_SECTOR_WEIGHT_OVERRIDES: dict[str, dict] = {
    "Financial Services": {
        "profitability": 0.18,
        "growth":        0.18,
        "balance":       0.32,   # el balance ES el negocio
        "valuation":     0.14,
        "consistency":   0.08,
        "momentum":      0.10,
    },
    "Financials": {   # alias yfinance
        "profitability": 0.18,
        "growth":        0.18,
        "balance":       0.32,
        "valuation":     0.14,
        "consistency":   0.08,
        "momentum":      0.10,
    },
    "Utilities": {
        # Deuda estructural alta → balance penaliza menos (ahora con umbrales ajustados)
        # Consistencia más importante: flujos regulados y predecibles son la propuesta de valor
        # Crecimiento bajo por naturaleza — bajamos su peso
        # Momentum bajo: sectores defensivos con rotación lenta
        "profitability": 0.18,
        "growth":        0.09,
        "balance":       0.23,
        "valuation":     0.23,
        "consistency":   0.18,
        "momentum":      0.09,
    },
    "Real Estate": {
        # REITs: net income engañoso → bajamos profitability, subimos consistencia (FCF muy estable)
        # Valoración importante: los REITs se compran por yield y múltiplo de FFO
        # Momentum bajo: REITs son posiciones de largo plazo, menos momentum
        "profitability": 0.13,
        "growth":        0.13,
        "balance":       0.23,
        "valuation":     0.23,
        "consistency":   0.18,
        "momentum":      0.10,
    },
    "Consumer Defensive": {
        # Márgenes bajos son estructurales (distribución, retail alimenticio)
        # Consistencia muy valorada: la propuesta es estabilidad ante ciclos
        "profitability": 0.18,
        "growth":        0.18,
        "balance":       0.18,
        "valuation":     0.18,
        "consistency":   0.18,
        "momentum":      0.10,
    },
    "Energy": {
        # Resultados cíclicos → consistencia baja su peso, balance sube
        # (sobrevivir al ciclo bajo es el diferencial real)
        # Momentum importante: el ciclo de commodities genera momentum fuerte
        "profitability": 0.18,
        "growth":        0.13,
        "balance":       0.27,
        "valuation":     0.22,
        "consistency":   0.08,
        "momentum":      0.12,
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# Cap tiers — detección y ajuste de pesos/umbrales
# ──────────────────────────────────────────────────────────────────────────────

def get_cap_tier(market_cap: Optional[float]) -> str:
    """
    Clasifica una empresa por su market cap.
      large_cap  ≥ $10B  (también mid cap $2B-$10B — comportamiento similar)
      small_cap  $300M – $10B
      micro_cap  < $300M
    Retorna "large_cap" si market_cap es None o inválido.
    """
    if not market_cap or market_cap <= 0:
        return "large_cap"
    if market_cap >= 10_000_000_000:
        return "large_cap"
    if market_cap >= 300_000_000:
        return "small_cap"
    return "micro_cap"


_CAP_TIER_WEIGHT_OVERRIDES: dict[str, dict] = {
    "small_cap": {
        # La tesis de small caps: crecimiento > todo lo demás.
        # Consistencia baja porque la volatilidad es esperada.
        # Menos valoración: P/E no aplica igual a empresas en expansión.
        "profitability": 0.20,
        "growth":        0.27,
        "balance":       0.18,
        "valuation":     0.15,
        "consistency":   0.05,
        "momentum":      0.15,
    },
    "micro_cap": {
        # Micro caps: balance crítico (riesgo quiebra real), crecimiento es el driver.
        "profitability": 0.18,
        "growth":        0.28,
        "balance":       0.24,
        "valuation":     0.13,
        "consistency":   0.05,
        "momentum":      0.12,
    },
}


def get_weights(sector: Optional[str], custom: Optional[dict] = None,
                cap_tier: str = "large_cap") -> dict:
    """
    Retorna los pesos para un sector y cap tier dados.
    Prioridad: custom > cap_tier (si no es large_cap) > sector > default.
    Siempre normaliza para que sumen exactamente 1.0.
    """
    if custom:
        weights = dict(custom)
    elif cap_tier in _CAP_TIER_WEIGHT_OVERRIDES:
        weights = dict(_CAP_TIER_WEIGHT_OVERRIDES[cap_tier])
    elif sector and sector in _SECTOR_WEIGHT_OVERRIDES:
        weights = dict(_SECTOR_WEIGHT_OVERRIDES[sector])
    else:
        weights = dict(_DEFAULT_WEIGHTS)

    # Normalizar
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


# ──────────────────────────────────────────────────────────────────────────────
# Helpers de scoring
# ──────────────────────────────────────────────────────────────────────────────

def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _score_metric(
    value: Optional[float],
    excellent: float,
    good: float,
    poor: float,
    higher_is_better: bool = True,
    weight: float = 1.0,
) -> tuple[float, float]:
    """
    Convierte un valor a un sub-score 0-100 usando interpolación lineal
    entre tres umbrales: excellent (→100), good (→60), poor (→0).

    Retorna (sub_score, weight) para luego calcular el promedio ponderado.
    Si value es None retorna (None, weight).
    """
    if value is None:
        return None, weight

    if not higher_is_better:
        # Invertir: valor bajo es mejor (ej. P/E, deuda/equity)
        value, excellent, good, poor = -value, -excellent, -good, -poor

    if value >= excellent:
        s = 100.0
    elif value >= good:
        s = 60.0 + 40.0 * (value - good) / (excellent - good)
    elif value >= poor:
        s = 0.0 + 60.0 * (value - poor) / (good - poor)
    else:
        # Por debajo del poor — puede ir negativo, pero lo clampamos en 0
        s = 0.0

    return _clamp(s), weight


def _weighted_avg(scores_weights: list[tuple]) -> Optional[float]:
    """
    Promedio ponderado de [(score_or_None, weight), ...].
    Ignora los None — redistribuye su peso entre los presentes.
    """
    valid = [(s, w) for s, w in scores_weights if s is not None]
    if not valid:
        return None
    total_w = sum(w for _, w in valid)
    if total_w == 0:
        return None
    return sum(s * w for s, w in valid) / total_w


def _pct_positive(values: list) -> Optional[float]:
    """% de valores > 0 en una lista. None si lista vacía."""
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return None
    return 100.0 * sum(1 for v in vals if v > 0) / len(vals)


def _coefficient_of_variation(values: list) -> Optional[float]:
    """CV = std / |mean| × 100. Mide volatilidad relativa. None si < 2 valores."""
    vals = [v for v in values if isinstance(v, (int, float))]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    if mean == 0:
        return None
    variance = sum((v - mean) ** 2 for v in vals) / len(vals)
    return (math.sqrt(variance) / abs(mean)) * 100


# ──────────────────────────────────────────────────────────────────────────────
# Pilares
# ──────────────────────────────────────────────────────────────────────────────

def _score_profitability(mets: dict, sector: Optional[str],
                         cap_tier: str = "large_cap") -> tuple[float, dict]:
    """
    Pilar 1 — Rentabilidad
    Métricas: ROIC, ROE, margen neto, margen operativo
    """
    prof  = mets.get("profitability", {})
    roic  = mets.get("roic", {})
    summ  = mets.get("summary", {})

    is_financial  = sector in ("Financial Services", "Financials")
    is_realestate = sector == "Real Estate"
    is_smallish   = cap_tier in ("small_cap", "micro_cap")

    roic_pct = roic.get("roic_pct")
    roe_pct  = summ.get("roe_pct")
    npm_pct  = summ.get("net_profit_margin_pct")
    opm_pct  = summ.get("operating_margin_pct")

    if is_financial:
        # Para bancos: ROIC=ROE (ya ajustado en financial_metrics), más peso a ROE.
        scores = [
            _score_metric(roe_pct,  excellent=20, good=12, poor=5,  weight=0.40),
            _score_metric(npm_pct,  excellent=25, good=12, poor=3,  weight=0.30),
            _score_metric(opm_pct,  excellent=35, good=18, poor=5,  weight=0.30),
        ]
    elif is_realestate:
        # REITs: el net income es engañoso (deprecian activos que se aprecian).
        # Ignoramos ROIC y bajamos el peso de net margin; priorizamos margen operativo
        # y ROE como proxies de eficiencia de capital.
        # El pilar de Consistencia (que puntúa muy alto en REITs) compensa.
        scores = [
            _score_metric(roe_pct,  excellent=10, good=5,  poor=0,  weight=0.40),
            _score_metric(opm_pct,  excellent=40, good=20, poor=5,  weight=0.40),
            _score_metric(npm_pct,  excellent=20, good=8,  poor=0,  weight=0.20),
        ]
    elif is_smallish:
        # Small/micro caps: márgenes negativos son más aceptables (empresas en expansión).
        # Bajamos umbral "excellent" y aceptamos valores negativos en "poor".
        scores = [
            _score_metric(roic_pct, excellent=15, good=7,  poor=-5, weight=0.35),
            _score_metric(roe_pct,  excellent=15, good=8,  poor=-5, weight=0.25),
            _score_metric(npm_pct,  excellent=15, good=5,  poor=-10, weight=0.20),
            _score_metric(opm_pct,  excellent=20, good=8,  poor=-10, weight=0.20),
        ]
    else:
        scores = [
            _score_metric(roic_pct, excellent=20, good=10, poor=3,  weight=0.35),
            _score_metric(roe_pct,  excellent=20, good=12, poor=5,  weight=0.25),
            _score_metric(npm_pct,  excellent=20, good=8,  poor=0,  weight=0.20),
            _score_metric(opm_pct,  excellent=25, good=12, poor=2,  weight=0.20),
        ]

    score = _weighted_avg(scores)
    detail = {
        "roic_pct":              roic_pct,
        "roe_pct":               roe_pct,
        "net_profit_margin_pct": npm_pct,
        "operating_margin_pct":  opm_pct,
        "sub_scores": {
            "roic": None if (is_financial or is_realestate) else scores[0][0],
            "roe":  scores[0][0] if is_financial else (scores[0][0] if is_realestate else scores[1][0]),
            "npm":  scores[-2][0],
            "opm":  scores[-1][0],
        },
    }
    return score, detail


def _score_growth(mets: dict) -> tuple[float, dict]:
    """
    Pilar 2 — Crecimiento
    Métricas: CAGR revenue, EPS, FCF, net income
    """
    summ = mets.get("summary", {})

    rev_cagr = summ.get("revenue_cagr_pct")
    eps_cagr = summ.get("eps_cagr_pct")
    fcf_cagr = summ.get("fcf_cagr_pct")
    ni_cagr  = summ.get("net_income_cagr_pct")

    scores = [
        _score_metric(rev_cagr, excellent=25, good=10, poor=0,   weight=0.30),
        _score_metric(eps_cagr, excellent=20, good=8,  poor=-5,  weight=0.30),
        _score_metric(fcf_cagr, excellent=20, good=8,  poor=-10, weight=0.25),
        _score_metric(ni_cagr,  excellent=20, good=8,  poor=-5,  weight=0.15),
    ]

    score = _weighted_avg(scores)
    detail = {
        "revenue_cagr_pct":    rev_cagr,
        "eps_cagr_pct":        eps_cagr,
        "fcf_cagr_pct":        fcf_cagr,
        "net_income_cagr_pct": ni_cagr,
        "sub_scores": {
            "revenue_cagr": scores[0][0],
            "eps_cagr":     scores[1][0],
            "fcf_cagr":     scores[2][0],
            "ni_cagr":      scores[3][0],
        },
    }
    return score, detail


def _score_balance(mets: dict, raw: dict, sector: Optional[str],
                   cap_tier: str = "large_cap") -> tuple[float, dict]:
    """
    Pilar 3 — Calidad del balance
    Métricas: Deuda/Equity, current ratio, Z-score
    """
    liq    = mets.get("liquidity", {})
    zscore = mets.get("zscore", {})
    cur    = raw.get("current_data", {})

    current_ratio = liq.get("current_ratio_current")
    z_score_val   = zscore.get("z_score")
    z_zone        = zscore.get("zone", {}).get("label", "")

    # Deuda / Equity
    total_debt    = cur.get("total_debt")
    equity_total  = cur.get("equity_total")
    debt_equity   = None
    if total_debt is not None and equity_total and equity_total > 0:
        debt_equity = total_debt / equity_total

    is_financial = sector in ("Financial Services", "Financials")
    is_utility   = sector == "Utilities"
    is_realestate = sector == "Real Estate"

    if is_financial:
        # Para bancos: current_ratio y D/E no aplican igual.
        # Usar Z-score como proxy de salud del balance.
        z_s, _  = _score_metric(z_score_val, excellent=3.0, good=1.8, poor=0.5, weight=0.60)
        if z_zone == "SANO":
            z_s = 100.0
        elif z_zone == "ZONA GRIS":
            z_s = 50.0
        elif z_zone == "DISTRESS":
            z_s = 10.0

        scores  = [(z_s, 1.0)]
        detail  = {
            "debt_equity":    debt_equity,
            "current_ratio":  current_ratio,
            "z_score":        z_score_val,
            "z_zone":         z_zone,
            "sub_scores": {"z_score": z_s, "debt_equity": None, "current_ratio": None},
        }
    else:
        # Umbrales de D/E ajustados por sector:
        #   Utilities y Real Estate tienen deuda estructural alta — un D/E de 2-3x
        #   es completamente normal y sano; penalizarlo igual que a una tech es un sesgo.
        #   Industrials/defensivos: umbrales conservadores (excellent=0.3, poor=2.5).
        if is_utility:
            de_thresholds = dict(excellent=1.0, good=3.0, poor=6.0)
            cr_thresholds = dict(excellent=1.5, good=0.8, poor=0.4)   # utilities: CR bajo es normal
        elif is_realestate:
            de_thresholds = dict(excellent=0.8, good=2.0, poor=5.0)
            cr_thresholds = dict(excellent=2.0, good=1.2, poor=0.6)
        elif cap_tier == "micro_cap":
            # Micro caps: acceso limitado a capital → deuda alta es señal de riesgo crítico
            de_thresholds = dict(excellent=0.2, good=0.7, poor=1.8)
            cr_thresholds = dict(excellent=2.5, good=1.5, poor=0.8)
        elif cap_tier == "small_cap":
            # Small caps: ligeramente más estrictos que large caps
            de_thresholds = dict(excellent=0.3, good=1.0, poor=2.0)
            cr_thresholds = dict(excellent=2.5, good=1.5, poor=0.8)
        else:
            de_thresholds = dict(excellent=0.3, good=1.0, poor=2.5)
            cr_thresholds = dict(excellent=2.5, good=1.5, poor=0.8)

        de_s, _  = _score_metric(debt_equity,   **de_thresholds,
                                  higher_is_better=False, weight=0.40)
        cr_s, _  = _score_metric(current_ratio, **cr_thresholds,
                                  weight=0.30)
        # Z-score: convertir zona a score numérico
        z_s = None
        if z_score_val is not None:
            if z_zone == "SANO":
                z_s = 90.0
            elif z_zone == "ZONA GRIS":
                z_s = 45.0
            elif z_zone == "DISTRESS":
                z_s = 5.0
            else:
                # Interpolación directa si no hay zona
                z_s_raw, _ = _score_metric(z_score_val, excellent=3.0, good=1.8, poor=0.5)
                z_s = z_s_raw

        scores = [(de_s, 0.40), (cr_s, 0.30), (z_s, 0.30)]
        detail = {
            "debt_equity":   debt_equity,
            "current_ratio": current_ratio,
            "z_score":       z_score_val,
            "z_zone":        z_zone,
            "sub_scores": {
                "debt_equity":   de_s,
                "current_ratio": cr_s,
                "z_score":       z_s,
            },
        }

    score = _weighted_avg(scores)
    return score, detail


def _score_valuation(
    mets: dict, raw: dict,
    sector_medians: Optional[dict] = None,
    sector: Optional[str] = None,
    cap_tier: str = "large_cap",
) -> tuple[float, dict]:
    """
    Pilar 4 — Valoración
    Combina:
      a) Valoración vs sector: compara P/E, P/S, P/FCF con medianas del sector
      b) Valoración vs historial propio: P/E actual vs P/E histórico promedio

    sector_medians: {"pe": float, "ps": float, "pfcf": float}
      Si es None se usa solo el historial propio (y umbrales genéricos).
    """
    summ   = mets.get("summary", {})
    basic  = mets.get("basic",   {})
    cur    = raw.get("current_data", {})
    hist   = raw.get("historical_data", {})

    pe_trail  = summ.get("pe_trailing")
    pe_fwd    = summ.get("pe_forward")
    pb        = summ.get("price_to_book")
    ps        = cur.get("price_to_sales_ttm")

    # P/FCF calculado desde precio y FCF por acción si está disponible
    pfcf = None
    fcf_ttm   = cur.get("free_cash_flow_ttm")
    shares    = cur.get("shares_outstanding")
    price     = cur.get("share_price")
    mktcap    = cur.get("market_cap")
    if fcf_ttm and fcf_ttm > 0 and mktcap:
        pfcf = mktcap / fcf_ttm

    # ── A: vs sector ─────────────────────────────────────────────────────────
    vs_sector_scores = []

    if sector_medians:
        med_pe   = sector_medians.get("pe")
        med_ps   = sector_medians.get("ps")
        med_pfcf = sector_medians.get("pfcf")

        # Ratio ticker/sector: < 1 = barato, > 1 = caro
        if pe_trail and med_pe and med_pe > 0:
            ratio = pe_trail / med_pe
            # ratio=0.5 (50% del sector) → 90pts; ratio=1.0 → 50pts; ratio=2.0 → 10pts
            s = _clamp(110 - 60 * ratio)
            vs_sector_scores.append((s, 0.40))

        if ps and med_ps and med_ps > 0:
            ratio = ps / med_ps
            s = _clamp(110 - 60 * ratio)
            vs_sector_scores.append((s, 0.30))

        if pfcf and med_pfcf and med_pfcf > 0:
            ratio = pfcf / med_pfcf
            s = _clamp(110 - 60 * ratio)
            vs_sector_scores.append((s, 0.30))

    sector_score = _weighted_avg(vs_sector_scores) if vs_sector_scores else None

    # ── B: vs historial propio ────────────────────────────────────────────────
    # Comparar precio actual / precio promedio histórico (últimos 3-5 años)
    price_hist = hist.get("share_price_history", [])
    hist_prices = [e.get("share_price") for e in price_hist if e.get("share_price")]
    own_history_score = None

    if hist_prices and price:
        avg_hist = sum(hist_prices) / len(hist_prices)
        if avg_hist > 0:
            ratio = price / avg_hist
            # ratio=0.8 (20% por debajo del histórico) → atractivo
            # ratio=1.0 → neutral
            # ratio=1.5 → caro
            s = _clamp(120 - 80 * ratio)
            own_history_score = s

    # Fallback con umbrales genéricos ajustados por sector.
    # El problema original: P/E excellent=12 destroza a cualquier tech company
    # con múltiplos justificados (MSFT ~33x, AAPL ~30x → score ~20/100).
    # Para utilities/REITs los múltiplos son más bajos pero el P/B es alto.
    sector_str = sector or ""
    is_tech    = sector_str in ("Technology", "Communication Services")
    is_util    = sector_str == "Utilities"
    is_re      = sector_str == "Real Estate"

    if is_tech:
        # Tech cotiza a múltiplos altos por crecimiento — umbrales más permisivos
        pe_thr  = dict(excellent=20, good=35, poor=70)
        ps_thr  = dict(excellent=4,  good=10, poor=25)
        pfcf_thr= dict(excellent=20, good=35, poor=70)
        pb_thr  = dict(excellent=3,  good=8,  poor=20)
    elif is_util:
        # Utilities: P/E moderado, P/B alto por activos regulados
        pe_thr  = dict(excellent=14, good=22, poor=40)
        ps_thr  = dict(excellent=1,  good=3,  poor=8)
        pfcf_thr= dict(excellent=12, good=22, poor=45)
        pb_thr  = dict(excellent=1,  good=2,  poor=5)
    elif is_re:
        # REITs: P/E engañoso; P/FCF y P/B son más relevantes
        pe_thr  = dict(excellent=20, good=35, poor=60)
        ps_thr  = dict(excellent=4,  good=10, poor=20)
        pfcf_thr= dict(excellent=15, good=28, poor=55)
        pb_thr  = dict(excellent=1.5, good=3, poor=8)
    else:
        # Industrials, defensivos, healthcare, cíclicos — umbrales base
        pe_thr  = dict(excellent=12, good=20, poor=40)
        ps_thr  = dict(excellent=2,  good=5,  poor=15)
        pfcf_thr= dict(excellent=15, good=25, poor=50)
        pb_thr  = dict(excellent=1.5, good=4, poor=10)

    # Ajuste por cap tier: small/micro caps con crecimiento justifican múltiplos más altos.
    # Tech ya tiene umbrales permisivos — no los tocamos.
    if cap_tier == "small_cap" and not is_tech:
        pe_thr   = dict(excellent=20, good=40, poor=80)
        ps_thr   = dict(excellent=3,  good=8,  poor=20)
        pfcf_thr = dict(excellent=20, good=40, poor=80)
    elif cap_tier == "micro_cap" and not is_tech:
        pe_thr   = dict(excellent=20, good=50, poor=100)
        ps_thr   = dict(excellent=4,  good=10, poor=25)
        pfcf_thr = dict(excellent=20, good=45, poor=90)

    generic_scores = []
    if pe_fwd:
        generic_scores.append(_score_metric(pe_fwd,   **pe_thr,   higher_is_better=False, weight=0.40))
    elif pe_trail:
        generic_scores.append(_score_metric(pe_trail, **pe_thr,   higher_is_better=False, weight=0.40))
    if ps:
        generic_scores.append(_score_metric(ps,       **ps_thr,   higher_is_better=False, weight=0.30))
    if pfcf:
        generic_scores.append(_score_metric(pfcf,     **pfcf_thr, higher_is_better=False, weight=0.30))
    if pb:
        generic_scores.append(_score_metric(pb,       **pb_thr,   higher_is_better=False, weight=0.20))
    generic_score = _weighted_avg(generic_scores) if generic_scores else None

    # ── Combinar A + B ────────────────────────────────────────────────────────
    # Si tenemos medianas de sector: 50% vs sector + 30% vs historial + 20% genérico
    # Si no hay medianas: 50% historial + 50% genérico
    combined_scores = []
    if sector_score is not None:
        combined_scores.append((sector_score,      0.50))
        combined_scores.append((own_history_score, 0.30))
        combined_scores.append((generic_score,     0.20))
    else:
        combined_scores.append((own_history_score, 0.50))
        combined_scores.append((generic_score,     0.50))

    score = _weighted_avg(combined_scores)

    detail = {
        "pe_trailing":        pe_trail,
        "pe_forward":         pe_fwd,
        "price_to_book":      pb,
        "price_to_sales":     ps,
        "price_to_fcf":       round(pfcf, 2) if pfcf else None,
        "vs_sector_score":    round(sector_score,      1) if sector_score      is not None else None,
        "vs_history_score":   round(own_history_score, 1) if own_history_score is not None else None,
        "generic_score":      round(generic_score,     1) if generic_score     is not None else None,
        "sector_medians_used": sector_medians is not None,
    }
    return score, detail


def _score_consistency(mets: dict, raw: dict) -> tuple[float, dict]:
    """
    Pilar 5 — Consistencia
    Métricas:
      - Volatilidad de margen operativo (CV bajo = consistente)
      - % de años con FCF positivo
      - % de años con crecimiento de revenue positivo
    """
    prof = mets.get("profitability", {})
    hist = raw.get("historical_data", {})

    # Volatilidad del margen operativo
    opm_hist   = prof.get("operating_margin_history", [])
    opm_values = [e.get("operating_margin_pct") for e in opm_hist if e.get("operating_margin_pct") is not None]
    opm_cv     = _coefficient_of_variation(opm_values)
    # CV bajo = consistente = mejor score
    # CV < 10% → 100, CV < 25% → 70, CV > 60% → 0
    opm_cv_score = None
    if opm_cv is not None:
        opm_cv_score, _ = _score_metric(opm_cv, excellent=5, good=25, poor=60,
                                         higher_is_better=False)

    # % años con FCF positivo
    fcf_hist   = hist.get("free_cash_flow_history", [])
    fcf_values = [e.get("free_cash_flow") for e in fcf_hist if e.get("free_cash_flow") is not None]
    pct_fcf_positive = _pct_positive(fcf_values)
    # 100% positivo → 100, 80% → 70, 50% → 30, 0% → 0
    fcf_pos_score = None
    if pct_fcf_positive is not None:
        fcf_pos_score, _ = _score_metric(pct_fcf_positive, excellent=100, good=80, poor=50)

    # % años con crecimiento de revenue positivo
    rev_hist   = hist.get("revenue_history", [])
    rev_values = [e.get("revenue") for e in rev_hist if e.get("revenue") is not None]
    rev_yoy    = [rev_values[i] - rev_values[i-1] for i in range(1, len(rev_values))]
    pct_rev_positive = _pct_positive(rev_yoy)
    rev_pos_score = None
    if pct_rev_positive is not None:
        rev_pos_score, _ = _score_metric(pct_rev_positive, excellent=100, good=80, poor=50)

    scores = [
        (opm_cv_score,    0.40),
        (fcf_pos_score,   0.35),
        (rev_pos_score,   0.25),
    ]
    score = _weighted_avg(scores)

    detail = {
        "operating_margin_cv_pct":   round(opm_cv, 2) if opm_cv is not None else None,
        "pct_years_fcf_positive":    round(pct_fcf_positive, 1) if pct_fcf_positive is not None else None,
        "pct_years_revenue_growth":  round(pct_rev_positive, 1) if pct_rev_positive is not None else None,
        "sub_scores": {
            "margin_stability": opm_cv_score,
            "fcf_positive":     fcf_pos_score,
            "revenue_growth":   rev_pos_score,
        },
    }
    return score, detail


# ──────────────────────────────────────────────────────────────────────────────
# Motor principal
# ──────────────────────────────────────────────────────────────────────────────

class ScoringEngine:
    """
    Motor de calificación. Instanciar una vez y reusar.

    Parámetros:
        sector_medians_db : dict[sector → {"pe", "ps", "pfcf"}]
            Medianas de valoración por sector. Se construye desde los tickers
            ya en DB (ver build_sector_medians). Si es None, se usan umbrales genéricos.
    """

    def __init__(self, sector_medians_db: Optional[dict] = None):
        self.sector_medians_db = sector_medians_db or {}

    def score(
        self,
        raw: dict,
        mets: dict,
        custom_weights: Optional[dict] = None,
        market_cap: Optional[float] = None,
    ) -> dict:
        """
        Calcula el score completo para un ticker.

        Parámetros:
            raw            : output de collect_financial_data()
            mets           : output de calculate_all_metrics()
            custom_weights : pesos personalizados desde el dashboard
                             {"profitability": 0.3, "growth": 0.2, ..., "momentum": 0.1}
                             Si None usa los pesos por defecto del sector/cap_tier.
            market_cap     : market cap en USD (para ajuste de cap tier).
                             Si None se intenta leer de raw.current_data.

        Retorna:
            {
                "ticker":    str,
                "score":     float 0-100,
                "grade":     str ("A+", "A", "B", "C", "D"),
                "pillar":    {"profitability": float, ..., "momentum": float},
                "detail":    {"profitability": {...}, ..., "momentum": {...}},
                "weights":   {"profitability": float, ..., "momentum": float},
                "data_quality": float,
                "cap_tier":  str  ("large_cap", "small_cap", "micro_cap")
            }
        """
        company = raw.get("company_info", {})
        sector  = company.get("sector")
        ticker  = raw.get("ticker", "?")

        # Detectar cap tier
        mc = market_cap or raw.get("current_data", {}).get("market_cap")
        cap_tier = get_cap_tier(mc)

        weights = get_weights(sector, custom_weights, cap_tier)

        # Medianas del sector para valoración
        sector_medians = self.sector_medians_db.get(sector) if sector else None

        # ── Calcular cada pilar ───────────────────────────────────────────────
        p_prof,  d_prof  = _score_profitability(mets, sector, cap_tier)
        p_grow,  d_grow  = _score_growth(mets)
        p_bal,   d_bal   = _score_balance(mets, raw, sector, cap_tier)
        p_val,   d_val   = _score_valuation(mets, raw, sector_medians, sector, cap_tier)
        p_cons,  d_cons  = _score_consistency(mets, raw)

        # ── Momentum (6° pilar) ───────────────────────────────────────────────
        p_mom = None
        d_mom = {}
        if _MOMENTUM_AVAILABLE:
            try:
                mom_result = _calc_momentum(raw)
                if mom_result:
                    p_mom = mom_result.get("momentum_score")
                    d_mom = {
                        "ret_12_1":    mom_result.get("ret_12_1"),
                        "ret_6_1":     mom_result.get("ret_6_1"),
                        "ret_1m":      mom_result.get("ret_1m"),
                        "sharpe_mom":  mom_result.get("sharpe_mom"),
                        "volatility":  mom_result.get("volatility"),
                    }
            except Exception:
                pass

        pillar_scores = {
            "profitability": p_prof,
            "growth":        p_grow,
            "balance":       p_bal,
            "valuation":     p_val,
            "consistency":   p_cons,
            "momentum":      p_mom,
        }

        # ── Score final ponderado ─────────────────────────────────────────────
        final_scores = [
            (pillar_scores[k], weights[k])
            for k in weights
        ]
        final_score = _weighted_avg(final_scores)
        final_score = _clamp(final_score) if final_score is not None else 0.0

        # ── Calidad de datos (% de pilares con score disponible) ─────────────
        available = sum(1 for v in pillar_scores.values() if v is not None)
        data_quality = round(available / len(pillar_scores) * 100, 0)

        # Penalizar score si faltan pilares clave
        if data_quality < 60:
            final_score *= (data_quality / 100)

        final_score = round(final_score, 1)

        return {
            "ticker":       ticker,
            "score":        final_score,
            "grade":        score_to_grade(final_score),
            "pillar":       {k: round(v, 1) if v is not None else None
                             for k, v in pillar_scores.items()},
            "detail": {
                "profitability": d_prof,
                "growth":        d_grow,
                "balance":       d_bal,
                "valuation":     d_val,
                "consistency":   d_cons,
                "momentum":      d_mom,
            },
            "weights":      {k: round(v, 3) for k, v in weights.items()},
            "sector":       sector,
            "cap_tier":     cap_tier,
            "data_quality": data_quality,
        }

    def score_batch(
        self,
        ticker_data: list[tuple[dict, dict]],
        custom_weights: Optional[dict] = None,
        verbose: bool = False,
    ) -> list[dict]:
        """
        Calcula scores para una lista de (raw, mets).
        Retorna lista ordenada de mayor a menor score.
        """
        results = []
        for raw, mets in ticker_data:
            try:
                r = self.score(raw, mets, custom_weights)
                results.append(r)
                if verbose:
                    print(f"  {r['ticker']:<10} {r['score']:>6.1f}  {r['grade']}")
            except Exception as e:
                ticker = raw.get("ticker", "?")
                print(f"  [ERROR] {ticker}: {e}")
        results.sort(key=lambda x: x["score"], reverse=True)
        return results


# ──────────────────────────────────────────────────────────────────────────────
# Construcción de medianas sectoriales
# ──────────────────────────────────────────────────────────────────────────────

def build_sector_medians(ticker_data: list[tuple[dict, dict]]) -> dict:
    """
    Construye medianas de P/E, P/S y P/FCF por sector
    a partir de los tickers ya disponibles en DB.

    Llamar después de descargar el universo o al arrancar el dashboard.
    Retorna: {"Technology": {"pe": 28.5, "ps": 5.2, "pfcf": 30.1}, ...}
    """
    from collections import defaultdict

    sector_data: dict[str, dict[str, list]] = defaultdict(lambda: {"pe": [], "ps": [], "pfcf": []})

    for raw, mets in ticker_data:
        company = raw.get("company_info", {})
        sector  = company.get("sector")
        if not sector:
            continue

        cur    = raw.get("current_data", {})
        summ   = mets.get("summary", {}) if mets else {}

        pe = summ.get("pe_trailing") or summ.get("pe_forward")
        ps = cur.get("price_to_sales_ttm")

        fcf    = cur.get("free_cash_flow_ttm")
        mktcap = cur.get("market_cap")
        pfcf   = (mktcap / fcf) if (fcf and fcf > 0 and mktcap) else None

        if pe   and 0 < pe   < 300:  sector_data[sector]["pe"].append(pe)
        if ps   and 0 < ps   < 100:  sector_data[sector]["ps"].append(ps)
        if pfcf and 0 < pfcf < 500:  sector_data[sector]["pfcf"].append(pfcf)

    def _median(lst):
        if not lst: return None
        s = sorted(lst)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    result = {}
    for sector, vals in sector_data.items():
        result[sector] = {
            "pe":   _median(vals["pe"]),
            "ps":   _median(vals["ps"]),
            "pfcf": _median(vals["pfcf"]),
            "n":    max(len(vals["pe"]), len(vals["ps"]), len(vals["pfcf"])),
        }

    return result


# ──────────────────────────────────────────────────────────────────────────────
# CLI rápido para testing
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import json
    from pathlib import Path

    if len(sys.argv) < 2:
        print("Uso: python scoring_engine.py <path_to_json>")
        sys.exit(1)

    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    # Intentar cargar métricas del mismo directorio
    mets_path = path.parent / path.name.replace("financial_data", "metrics")
    if mets_path.exists():
        with open(mets_path, encoding="utf-8") as f:
            mets = json.load(f)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from financial_metrics import calculate_all_metrics
        mets = calculate_all_metrics(raw)

    engine = ScoringEngine()
    result = engine.score(raw, mets)

    print(f"\n{'='*55}")
    print(f"  ORION SCORE — {result['ticker']}")
    print(f"{'='*55}")
    print(f"  Score:    {result['score']:>6.1f} / 100   [{result['grade']}]")
    print(f"  Sector:   {result['sector'] or 'N/A'}")
    print(f"  Calidad:  {result['data_quality']:.0f}% de pilares disponibles")
    print(f"\n  Pilares (pesos):")
    labels = {
        "profitability": "Rentabilidad",
        "growth":        "Crecimiento",
        "balance":       "Balance",
        "valuation":     "Valoración",
        "consistency":   "Consistencia",
    }
    for key, label in labels.items():
        s = result["pillar"][key]
        w = result["weights"][key]
        bar = "█" * int((s or 0) / 5) if s is not None else "—"
        print(f"  {label:<15} {s:>6.1f}  (w={w:.0%})  {bar}")
    print(f"{'='*55}\n")