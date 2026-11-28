# ORION — Plataforma de análisis y selección de acciones

Aplicación en Python que automatiza el proceso de análisis fundamental de acciones:
obtiene estados financieros, valida la calidad de los datos, calcula métricas y modelos
de valuación, y califica cada empresa de 0 a 100 para priorizar decisiones de inversión.

> **Versión demo:** incluye una base de datos con 30 empresas del S&P 500 (11 sectores),
> lista para usarse sin configuración. La versión completa trabaja con más de 3,000 empresas
> de 8 mercados.

![Screener](docs/screener.png)

---

## El proceso que automatiza

Sin la herramienta, analizar una empresa implica consultar varias fuentes, copiar datos a
hojas de cálculo, calcular ratios y valuaciones a mano, y repetirlo para cada comparación.
ORION convierte ese proceso en un flujo estandarizado:

```mermaid
flowchart LR
    A[Yahoo Finance] --> B[Descarga de estados<br/>financieros y precios]
    B --> C{Validación de<br/>calidad de datos}
    C -- datos vacíos o<br/>ticker deslistado --> D[Se descarta y se<br/>registra el fallo]
    C -- datos válidos --> E[(SQLite)]
    E --> F[Métricas y modelos<br/>DCF · WACC · Z-Score · Monte Carlo]
    F --> G[Score 0-100<br/>6 pilares con ajuste sectorial]
    G --> H[Screener · Top Picks · Watchlist]
    H --> I[Análisis individual<br/>de la empresa]
```

**Controles del proceso**
- Detección de datos desactualizados (comparando el año fiscal disponible contra el almacenado).
- Detección de empresas deslistadas: tras 3 días sin precio se excluyen de las consultas
  automáticas y se revisan periódicamente por si vuelven a cotizar.
- Una descarga incompleta nunca sobrescribe datos buenos ya almacenados.
- Protección ante caídas de red: si falla la mayoría de las consultas, no se penaliza a las empresas.

---

## Funcionalidades

| Vista | Qué hace |
|---|---|
| **Screener** | Ranking de empresas por score, con filtros por grado, sector y tamaño. Click en una empresa para ver su análisis. |
| **Top Picks** | Selección de las mejores empresas con límite de concentración por sector. |
| **Watchlist** | Empresas en seguimiento con notas. |
| **Comparación** | Tabla y gráficos comparativos entre varias empresas. |
| **Análisis individual** | 11 pestañas: métricas, series históricas, crecimiento, DCF, WACC, Z-Score, Monte Carlo, técnico, calidad de utilidades, momentum y punto de entrada. |

**Modelos implementados**
- **Score 0-100** en 6 pilares: rentabilidad, crecimiento, balance, valuación, consistencia y momentum.
- **DCF** con 3 escenarios (madurez, hipercrecimiento, recuperación) y DCF inverso.
- **WACC** detallado (CAPM, costo de deuda, estructura de capital).
- **Monte Carlo** de 50,000 simulaciones sobre la valuación, con VaR y CVaR.
- **Calidad de utilidades:** Altman Z-Score, Piotroski F-Score, Beneish M-Score, ratio de accruals.
- **Indicadores técnicos:** RSI, MACD, Bandas de Bollinger, volumen relativo.

---

## Capturas

**Análisis individual** — score por pilares y métricas con percentil frente a su sector.

![Análisis individual](docs/analisis_individual.png)

**Valuación DCF** — escenarios bear / base / bull y perfil de crecimiento por fase.

![DCF](docs/dcf.png)

**Monte Carlo** — 50,000 simulaciones con parámetros ajustables, VaR y CVaR.

![Monte Carlo](docs/monte_carlo.png)

---

## Cómo ejecutarlo

Requiere Python 3.11 o superior.

```bash
git clone <url-de-este-repo>
cd orion-demo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python orion_dash.py
```

Abre <http://127.0.0.1:8050> en el navegador.

La demo funciona con los datos incluidos en `Data/orion.db`. Con conexión a internet también
puedes escribir cualquier ticker en la barra superior (ej. `AMD`) para descargarlo y analizarlo.

---

## Stack

- **Python** · Dash / Plotly (interfaz) · Pandas / NumPy (cálculo)
- **SQLite** (almacenamiento y bitácora de actualizaciones)
- **yfinance** (datos de mercado)

## Estructura

```
orion_dash.py              Interfaz y callbacks del dashboard
financial_dcf.py           Motor de valuación DCF
Data/
  data_manager.py          Ciclo de vida de los datos: descarga, validación, almacenamiento
  financial_data_collector.py  Obtención de estados financieros
  financial_metrics.py     Cálculo de métricas financieras
  scoring_engine.py        Score 0-100 por pilares con ajuste sectorial
  monte_carlo.py           Simulación Monte Carlo
  earnings_quality.py      Piotroski, Beneish, accruals
  technical_indicators.py  RSI, MACD, Bollinger
  price_momentum.py        Momentum ajustado por riesgo
  sector_comparables.py    Percentiles sectoriales
  orion.db                 Base de datos demo (30 empresas)
```

---

*Proyecto personal con fines educativos. No constituye recomendación de inversión.*
