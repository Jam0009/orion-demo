"""
ORION — Data Manager
====================
Gestión centralizada de datos financieros con SQLite.

Responsabilidades:
  1. Almacenamiento en SQLite (precio diario + snapshots de métricas)
  2. Detección inteligente de staleness (sin depender de fechas de earnings)
  3. Refresh automático en capas (precio / fundamentals)
  4. Migración de JSONs existentes a la DB
  5. Integración con financial_data_collector + financial_metrics

Uso standalone:
    # Migrar JSONs existentes
    python data_manager.py migrate

    # Verificar estado de todos los tickers
    python data_manager.py status

    # Refresh de tickers stale
    python data_manager.py refresh

    # Forzar refresh de un ticker específico
    python data_manager.py refresh AAPL --force

Uso como módulo (desde orion_dash.py al arrancar):
    from Data.data_manager import DataManager
    dm = DataManager()
    dm.startup_refresh(["AAPL", "NU", "MELI"])
"""

import json
import os
import sqlite3
import threading
import time
import sys
import logging
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional

try:
    from symbols import yf_symbol
except ImportError:  # importado como paquete (Data.xxx)
    from Data.symbols import yf_symbol

logger = logging.getLogger("orion.data_manager")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

# ──────────────────────────────────────────────────────────────────────────────
# Rutas
# ──────────────────────────────────────────────────────────────────────────────

_HERE       = Path(os.environ.get("ORION_ROOT", Path(__file__).resolve().parent.parent)) / "Data"
_DB_PATH    = _HERE / "orion.db"
_STOCK_DIR  = _HERE / "Stock_data"

# Buffer de días tras earnings antes de considerar que Yahoo ya actualizó
_EARNINGS_BUFFER_INTL = 3   # ADRs / internacionales (NU, MELI, BYDDF...)
_EARNINGS_BUFFER_US   = 2   # Empresas US
# Considerar datos stale si no hubo full refresh en N días (aunque no haya earnings)
_MAX_AGE_DAYS = 95          # ~1 trimestre + margen

# Detección de deslistados
_DELIST_FAIL_DAYS     = 3   # fallos en días distintos para marcar 'delisted'
_DELIST_RECHECK_DAYS  = 30  # cada cuánto reintentar un deslistado (por si vuelve)
_MASS_FAIL_RATIO      = 0.5 # si falla >50% en un arranque → problema de red, no contar


# ──────────────────────────────────────────────────────────────────────────────
# Schema SQL
# ──────────────────────────────────────────────────────────────────────────────

_DDL = """
-- Metadatos de actualización por ticker
CREATE TABLE IF NOT EXISTS ticker_meta (
    ticker                  TEXT PRIMARY KEY,
    name                    TEXT,
    sector                  TEXT,
    industry                TEXT,
    exchange                TEXT,
    currency                TEXT,
    country                 TEXT,
    is_international        INTEGER DEFAULT 0,   -- 1 si no es US

    -- Seguimiento de actualizaciones
    last_full_update        TEXT,   -- ISO datetime del último full download
    last_price_update       TEXT,   -- ISO datetime del último precio
    last_quarterly_period   TEXT,   -- Fecha del trimestre más reciente que tenemos
                                    -- ej. "2024-12-31" — clave para staleness check

    -- Earnings scheduling
    next_earnings_date      TEXT,   -- Próximos earnings (puede ser NULL si yfinance falla)
    last_earnings_date      TEXT,   -- Último earnings conocido
    fiscal_year_end_month   INTEGER,-- Mes de cierre fiscal (12=Diciembre, 9=Septiembre)

    -- Flags de estado
    is_stale                INTEGER DEFAULT 0,   -- 1 = necesita full refresh
    refresh_in_progress     INTEGER DEFAULT 0,   -- 1 = refresh corriendo ahora
    last_error              TEXT,                -- último error al intentar refresh
    created_at              TEXT DEFAULT (datetime('now')),
    updated_at              TEXT DEFAULT (datetime('now'))
);

-- Precios diarios (actualización en startup, ligera)
CREATE TABLE IF NOT EXISTS price_daily (
    ticker          TEXT NOT NULL,
    date            TEXT NOT NULL,          -- YYYY-MM-DD
    price           REAL,
    market_cap      REAL,
    pe_trailing     REAL,
    pe_forward      REAL,
    volume          REAL,
    PRIMARY KEY (ticker, date)
);

-- Snapshots de métricas calculadas (post full-refresh)
CREATE TABLE IF NOT EXISTS metrics_snapshot (
    ticker              TEXT NOT NULL,
    snapshot_date       TEXT NOT NULL,      -- YYYY-MM-DD del día del refresh
    quarterly_period    TEXT,               -- Período trimestral cubierto

    -- Métricas clave (para comparación rápida sin leer el JSON)
    revenue_ttm         REAL,
    net_income_ttm      REAL,
    ebit_ttm            REAL,
    free_cash_flow_ttm  REAL,
    market_cap          REAL,
    pe_trailing         REAL,
    roic_pct            REAL,
    wacc_pct            REAL,
    roe_pct             REAL,
    revenue_cagr_pct    REAL,

    -- Raw data completo (el JSON entero del collector)
    raw_json            TEXT,
    -- Métricas calculadas completas
    metrics_json        TEXT,

    PRIMARY KEY (ticker, snapshot_date)
);

-- Log de operaciones (para debugging y auditoría)
CREATE TABLE IF NOT EXISTS refresh_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker          TEXT,
    operation       TEXT,   -- 'startup_price', 'full_refresh', 'staleness_check', 'migrate'
    status          TEXT,   -- 'ok', 'skipped', 'error'
    detail          TEXT,
    duration_sec    REAL,
    created_at      TEXT DEFAULT (datetime('now'))
);

-- Scores históricos (permite detectar cambios de categoría)
CREATE TABLE IF NOT EXISTS scores_history (
    ticker          TEXT NOT NULL,
    score_date      TEXT NOT NULL,      -- YYYY-MM-DD
    score           REAL,               -- 0-100
    grade           TEXT,               -- A+, A, B, C, D
    pillar_profitability  REAL,
    pillar_growth         REAL,
    pillar_balance        REAL,
    pillar_valuation      REAL,
    pillar_consistency    REAL,
    pillar_momentum       REAL,
    data_quality          REAL,
    weights_json          TEXT,         -- pesos usados (para reproducibilidad)
    PRIMARY KEY (ticker, score_date)
);

-- Índices
CREATE INDEX IF NOT EXISTS idx_price_daily_ticker   ON price_daily(ticker);
CREATE INDEX IF NOT EXISTS idx_metrics_ticker_date  ON metrics_snapshot(ticker, snapshot_date DESC);
CREATE INDEX IF NOT EXISTS idx_log_ticker           ON refresh_log(ticker, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scores_ticker_date   ON scores_history(ticker, score_date DESC);

-- Watchlist
CREATE TABLE IF NOT EXISTS watchlist (
    ticker      TEXT PRIMARY KEY,
    added_at    TEXT DEFAULT (datetime('now')),
    notes       TEXT DEFAULT ''
);
"""


# ──────────────────────────────────────────────────────────────────────────────
# DataManager
# ──────────────────────────────────────────────────────────────────────────────

class DataManager:
    """
    Gestión centralizada del ciclo de vida de los datos en ORION.

    Thread-safe: usa conexiones SQLite por-hilo para operaciones en background.
    """

    def __init__(self, db_path: Path = _DB_PATH, stock_dir: Path = _STOCK_DIR):
        self.db_path   = db_path
        self.stock_dir = stock_dir
        self._local    = threading.local()   # conexión por hilo
        self._init_db()

    # ── Conexión ──────────────────────────────────────────────────────────────

    @property
    def conn(self) -> sqlite3.Connection:
        """Conexión SQLite por-hilo (thread-safe)."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES,
                check_same_thread=False,
            )
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")   # escrituras concurrentes
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def _init_db(self):
        """Crea el schema si no existe y aplica migraciones incrementales."""
        self.conn.executescript(_DDL)
        # Migración: pillar_momentum (añadido cuando se integró el 6° pilar)
        try:
            self.conn.execute(
                "ALTER TABLE scores_history ADD COLUMN pillar_momentum REAL"
            )
            self.conn.commit()
            logger.info("Migración aplicada: scores_history.pillar_momentum")
        except Exception:
            pass  # Columna ya existe — ignorar
        # Migración: estado de listado (active / suspect / delisted)
        for col, ddl in [
            ("status",       "TEXT DEFAULT 'active'"),
            ("fail_count",   "INTEGER DEFAULT 0"),
            ("last_fail_at", "TEXT"),
            ("delisted_at",  "TEXT"),
        ]:
            try:
                self.conn.execute(f"ALTER TABLE ticker_meta ADD COLUMN {col} {ddl}")
                logger.info(f"Migración aplicada: ticker_meta.{col}")
            except Exception:
                pass
        self.conn.commit()
        logger.info(f"DB inicializada en {self.db_path}")

    # ── Estado de listado ─────────────────────────────────────────────────────

    def record_failure(self, ticker: str, reason: str = ""):
        """
        Registra un fallo de descarga. Solo cuenta un fallo por día, para que
        varios arranques el mismo día no marquen como deslistado por error.
        Con _DELIST_FAIL_DAYS fallos en días distintos → status='delisted'.
        """
        today = date.today().isoformat()
        row = self.conn.execute(
            "SELECT fail_count, last_fail_at, status FROM ticker_meta WHERE ticker=?",
            (ticker,),
        ).fetchone()
        if not row:
            return
        count = row["fail_count"] or 0
        if (row["last_fail_at"] or "")[:10] != today:
            count += 1
        if count >= _DELIST_FAIL_DAYS:
            status = "delisted"
        else:
            status = "suspect"
        newly_delisted = status == "delisted" and row["status"] != "delisted"
        self.conn.execute(
            """UPDATE ticker_meta SET
                   fail_count=?, last_fail_at=?, status=?,
                   delisted_at=CASE WHEN ? THEN ? ELSE delisted_at END,
                   last_error=COALESCE(?, last_error),
                   updated_at=datetime('now')
               WHERE ticker=?""",
            (count, datetime.now().isoformat(), status,
             int(newly_delisted), datetime.now().isoformat(),
             reason[:500] or None, ticker),
        )
        self.conn.commit()
        if newly_delisted:
            logger.warning(f"  {ticker}: marcado como DESLISTADO ({count} días sin datos)")

    def record_success(self, ticker: str):
        """Resetea el contador de fallos; reactiva el ticker si estaba deslistado."""
        row = self.conn.execute(
            "SELECT status, fail_count FROM ticker_meta WHERE ticker=?", (ticker,)
        ).fetchone()
        if not row or (row["status"] in (None, "active") and not row["fail_count"]):
            return
        if row["status"] == "delisted":
            logger.info(f"  {ticker}: volvió a tener datos — reactivado")
        self.conn.execute(
            """UPDATE ticker_meta SET status='active', fail_count=0,
                   delisted_at=NULL, updated_at=datetime('now')
               WHERE ticker=?""",
            (ticker,),
        )
        self.conn.commit()

    def get_refresh_tickers(self, skip_failed_today: bool = False) -> list[str]:
        """
        Tickers que vale la pena consultar en Yahoo:
          - activos y sospechosos siempre
          - deslistados solo si su último intento fue hace > _DELIST_RECHECK_DAYS
        skip_failed_today=True excluye los que ya fallaron hoy (evita reintentar
        un full refresh justo después de que el precio falló).
        """
        cutoff = (datetime.now() - timedelta(days=_DELIST_RECHECK_DAYS)).isoformat()
        sql = """SELECT ticker FROM ticker_meta
                 WHERE (COALESCE(status,'active') != 'delisted'
                        OR COALESCE(last_fail_at,'') < ?)"""
        params = [cutoff]
        if skip_failed_today:
            sql += " AND COALESCE(substr(last_fail_at,1,10),'') != ?"
            params.append(date.today().isoformat())
        rows = self.conn.execute(sql + " ORDER BY ticker", params).fetchall()
        return [r["ticker"] for r in rows]

    def backfill_status_from_log(self) -> list[str]:
        """
        Inicializa status/fail_count a partir de refresh_log: cuenta los días
        distintos con 'startup_price' sin precio desde el último éxito.
        Pensado para correr una vez tras la migración.
        """
        rows = self.conn.execute(
            """WITH last_ok AS (
                   SELECT ticker, MAX(created_at) ts FROM refresh_log
                   WHERE operation='startup_price' AND status='ok' GROUP BY ticker)
               SELECT r.ticker, COUNT(DISTINCT date(r.created_at)) days,
                      MAX(r.created_at) last_fail
               FROM refresh_log r LEFT JOIN last_ok o ON o.ticker=r.ticker
               WHERE r.operation='startup_price' AND r.status IN ('skip','error')
                 AND (o.ts IS NULL OR r.created_at > o.ts)
               GROUP BY r.ticker"""
        ).fetchall()
        marked = []
        for r in rows:
            days   = r["days"]
            status = "delisted" if days >= _DELIST_FAIL_DAYS else "suspect"
            self.conn.execute(
                """UPDATE ticker_meta SET fail_count=?, last_fail_at=?, status=?,
                       delisted_at=CASE WHEN ?='delisted' THEN COALESCE(delisted_at, datetime('now'))
                                        ELSE NULL END
                   WHERE ticker=?""",
                (days, r["last_fail"], status, status, r["ticker"]),
            )
            if status == "delisted":
                marked.append(r["ticker"])
        self.conn.commit()
        return marked

    def get_delisted(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT ticker, name, delisted_at, last_fail_at, fail_count, last_error
               FROM ticker_meta WHERE status='delisted' ORDER BY ticker"""
        ).fetchall()
        return [dict(r) for r in rows]

    def set_status(self, ticker: str, status: str):
        """Cambio manual de estado ('active' o 'delisted')."""
        assert status in ("active", "delisted")
        self.conn.execute(
            """UPDATE ticker_meta SET status=?, fail_count=?,
                   delisted_at=CASE WHEN ?='delisted' THEN datetime('now') ELSE NULL END,
                   updated_at=datetime('now')
               WHERE ticker=?""",
            (status, _DELIST_FAIL_DAYS if status == "delisted" else 0, status, ticker),
        )
        self.conn.commit()

    # ── Helpers internos ──────────────────────────────────────────────────────

    def _log(self, ticker: str, operation: str, status: str,
             detail: str = "", duration: float = 0.0):
        self.conn.execute(
            "INSERT INTO refresh_log(ticker, operation, status, detail, duration_sec) "
            "VALUES (?,?,?,?,?)",
            (ticker, operation, status, detail[:500], round(duration, 3)),
        )
        self.conn.commit()

    def _is_international(self, ticker_meta: dict) -> bool:
        exchange = (ticker_meta.get("exchange") or "").upper()
        country  = (ticker_meta.get("country")  or "").upper()
        us_exchanges = {"NMS", "NYQ", "NGM", "NCM", "NYS", "NASDAQ", "NYSE", "BATS", "PCX"}
        return exchange not in us_exchanges or country not in ("UNITED STATES", "US", "")

    def _earnings_buffer(self, ticker: str) -> int:
        row = self.conn.execute(
            "SELECT is_international FROM ticker_meta WHERE ticker=?", (ticker,)
        ).fetchone()
        if row and row["is_international"]:
            return _EARNINGS_BUFFER_INTL
        return _EARNINGS_BUFFER_US

    # ─────────────────────────────────────────────────────────────────────────
    # CAPA 1 — Startup refresh (precio ligero)
    # ─────────────────────────────────────────────────────────────────────────

    def startup_refresh(self, tickers: list, callback=None):
        """
        Actualiza precio + métricas de mercado al lanzar el programa.
        Usa yfinance.fast_info — muy rápido (~15-20s para 100 tickers).

        callback(ticker, status, message) — opcional, para actualizar UI.
        """
        try:
            import yfinance as yf
        except ImportError:
            logger.error("yfinance no instalado — pip install yfinance")
            return

        logger.info(f"Startup refresh para {len(tickers)} tickers...")
        today = date.today().isoformat()
        failed: list[str] = []

        for tk in tickers:
            t0 = time.time()
            try:
                price, mktcap, pe_trail = None, None, None

                # Intento 1: fast_info — sin session (yfinance >=0.2.50 usa curl_cffi)
                try:
                    info   = yf.Ticker(yf_symbol(tk)).fast_info
                    price  = getattr(info, "last_price", None)
                    mktcap = getattr(info, "market_cap", None)
                    if price  is not None: price  = float(price)
                    if mktcap is not None: mktcap = float(mktcap)
                except (TypeError, KeyError, AttributeError):
                    price, mktcap = None, None

                # Intento 2: history(2d) como fallback si fast_info no dio precio
                if price is None:
                    try:
                        hist = yf.Ticker(yf_symbol(tk)).history(
                            period="2d", interval="1d", auto_adjust=True)
                        if hist is not None and not hist.empty:
                            price = float(hist["Close"].iloc[-1])
                    except Exception:
                        pass

                # Sin precio → skip silencioso (no loguear como error)
                if price is None:
                    dur = time.time() - t0
                    self._log(tk, "startup_price", "skip", "sin precio", dur)
                    failed.append(tk)
                    continue

                # Guardar precio del día
                self.conn.execute(
                    """INSERT OR REPLACE INTO price_daily
                       (ticker, date, price, market_cap, pe_trailing)
                       VALUES (?,?,?,?,?)""",
                    (tk, today, price, mktcap, pe_trail),
                )
                # Actualizar timestamp en meta
                self.conn.execute(
                    """INSERT INTO ticker_meta(ticker, last_price_update)
                       VALUES (?,?)
                       ON CONFLICT(ticker) DO UPDATE SET
                           last_price_update=excluded.last_price_update,
                           updated_at=datetime('now')""",
                    (tk, datetime.now().isoformat()),
                )
                self.conn.commit()
                self.record_success(tk)
                dur = time.time() - t0
                self._log(tk, "startup_price", "ok", f"price={price:.2f}", dur)
                if callback:
                    callback(tk, "ok", f"${price:.2f}")

            except Exception as e:
                self._log(tk, "startup_price", "error", str(e))
                logger.warning(f"  {tk}: error en startup_price — {e}")
                failed.append(tk)
                if callback:
                    callback(tk, "error", str(e))

        # Si falla la mayoría, casi seguro es la red o Yahoo caído — no penalizar
        if len(tickers) >= 10 and len(failed) / len(tickers) > _MASS_FAIL_RATIO:
            logger.warning(
                f"Startup: {len(failed)}/{len(tickers)} sin precio — probable problema "
                f"de red/Yahoo; no se cuentan como fallos de listado."
            )
        else:
            for tk in failed:
                self.record_failure(tk, "sin precio en Yahoo")
            if failed:
                logger.info(f"Startup: {len(failed)} tickers sin precio: {failed}")

        logger.info("Startup refresh completado.")

    # ─────────────────────────────────────────────────────────────────────────
    # CAPA 2 — Detección de staleness
    # ─────────────────────────────────────────────────────────────────────────

    def check_staleness(self, ticker: str) -> tuple[bool, str]:
        """
        Determina si un ticker necesita full refresh.

        Usa DOS señales independientes:
        1. Contenido: ¿Yahoo tiene un año fiscal más reciente que el nuestro?
           Compara el año más reciente en tk.financials (annual income stmt),
           que es exactamente lo que usa el collector. No depende de earnings dates.
        2. Edad: ¿Pasaron más de _MAX_AGE_DAYS sin full refresh?
           Señal de respaldo para cubrir el caso de que el programa no se haya
           lanzado durante un ciclo completo de earnings.

        Retorna (is_stale: bool, reason: str)
        """
        try:
            import yfinance as yf
        except ImportError:
            return False, "yfinance no disponible"

        meta = self.conn.execute(
            "SELECT * FROM ticker_meta WHERE ticker=?", (ticker,)
        ).fetchone()

        # ── Sin datos en DB → siempre stale ─────────────────────────────────
        if not meta or not meta["last_full_update"]:
            return True, "sin datos en DB — primer download necesario"

        # ── Señal 2: edad máxima (~1 trimestre + margen) ─────────────────────
        last_update = datetime.fromisoformat(meta["last_full_update"])
        age_days    = (datetime.now() - last_update).days
        if age_days > _MAX_AGE_DAYS:
            return True, f"datos con {age_days} días de antigüedad (máx {_MAX_AGE_DAYS})"

        # ── Señal 1: comparar año fiscal más reciente en Yahoo ───────────────
        # Usamos tk.financials (annual income stmt) porque es exactamente
        # lo que consume el collector — misma fuente, sin discrepancias.
        # Solo descargamos las columnas (headers/fechas), no los valores,
        # para mantener la llamada ligera.
        try:
            tk_obj = yf.Ticker(yf_symbol(ticker))
            annual = tk_obj.financials   # annual income statement

            if annual is not None and not annual.empty:
                # La columna más reciente es el año fiscal más nuevo en Yahoo
                latest_col      = annual.columns[0]   # pd.Timestamp
                latest_yr_yahoo = latest_col.year     # int, ej. 2024

                # Nuestro año guardado (guardamos "2024-12-01" → extraer año)
                our_period = meta["last_quarterly_period"]
                if our_period is None:
                    return True, "período anual desconocido — refresh necesario"

                our_yr = int(our_period[:4])   # "2024-12-01" → 2024

                if latest_yr_yahoo > our_yr:
                    # Yahoo tiene un año fiscal nuevo — aplicar buffer para
                    # asegurar que todos los campos ya están actualizados
                    buffer = self._earnings_buffer(ticker)
                    # Referencia temporal: fin del año fiscal en Yahoo
                    latest_dt   = latest_col.to_pydatetime()
                    stable_from = latest_dt + timedelta(days=buffer)

                    if datetime.now() >= stable_from:
                        return True, (
                            f"nuevo año fiscal en Yahoo: {latest_yr_yahoo} "
                            f"(nuestro: {our_yr}, buffer {buffer}d cumplido)"
                        )
                    else:
                        days_left = (stable_from - datetime.now()).days + 1
                        return False, (
                            f"nuevo año fiscal detectado ({latest_yr_yahoo}) "
                            f"pero en buffer post-release — esperar {days_left}d más"
                        )
                else:
                    return False, f"datos vigentes (año fiscal: {our_yr})"

        except Exception as e:
            logger.warning(f"  {ticker}: error en staleness check — {e}")
            # Si falla la señal 1, la señal 2 ya fue verificada arriba

        return False, "datos vigentes"

    def check_staleness_all(self, tickers: list) -> dict:
        """
        Verifica staleness para múltiples tickers.
        Retorna {ticker: (is_stale, reason)}
        """
        results = {}
        for tk in tickers:
            is_stale, reason = self.check_staleness(tk)
            results[tk] = (is_stale, reason)
            if is_stale:
                # Marcar en DB para que el dashboard lo sepa
                self.conn.execute(
                    "UPDATE ticker_meta SET is_stale=1 WHERE ticker=?", (tk,)
                )
            self.conn.commit()
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # CAPA 3 — Full refresh inteligente
    # ─────────────────────────────────────────────────────────────────────────

    def full_refresh(self, ticker: str, force: bool = False) -> bool:
        """
        Descarga datos completos para un ticker y los guarda en DB + JSON.

        Si force=False solo refresca si check_staleness() lo indica.
        Retorna True si se ejecutó el refresh.
        """
        if not force:
            is_stale, reason = self.check_staleness(ticker)
            if not is_stale:
                logger.info(f"  {ticker}: sin cambios — {reason}")
                self._log(ticker, "full_refresh", "skipped", reason)
                return False

        # Marcar como en progreso
        self.conn.execute(
            "UPDATE ticker_meta SET refresh_in_progress=1 WHERE ticker=?", (ticker,)
        )
        self.conn.commit()

        t0 = time.time()
        try:
            # Importar el collector y metrics del proyecto
            from financial_data_collector import collect_financial_data, export_to_json
            from financial_metrics import calculate_all_metrics

            logger.info(f"  {ticker}: iniciando full refresh...")
            raw  = collect_financial_data(ticker)

            # Descarga vacía (típico de deslistados) → no sobrescribir datos buenos
            rev_hist = (raw.get("historical_data") or {}).get("revenue_history") or []
            price    = (raw.get("current_data") or {}).get("share_price")
            if not rev_hist or not price:
                dur = time.time() - t0
                why = "sin precio" if not price else "sin históricos de revenue"
                logger.warning(f"  {ticker}: descarga vacía ({why}) — no se guarda")
                self._log(ticker, "full_refresh", "empty", why, dur)
                # Solo la falta de precio indica deslistado; sin financials pero
                # cotizando (ej. listados recientes) no se penaliza.
                if not price:
                    self.record_failure(ticker, f"descarga vacía: {why}")
                return False

            mets = calculate_all_metrics(raw)

            # Guardar en DB
            self._save_to_db(ticker, raw, mets)
            # El collector ya guarda el JSON vía export_to_json — no duplicar
            export_to_json(raw)

            # Calcular y guardar score
            try:
                from scoring_engine import ScoringEngine
                score_result = ScoringEngine().score(raw, mets)
                self._save_score(ticker, score_result)
            except Exception as se:
                logger.warning(f"  {ticker}: score no calculado — {se}")

            dur = time.time() - t0
            logger.info(f"  {ticker}: refresh completado en {dur:.1f}s")
            self.record_success(ticker)
            self._log(ticker, "full_refresh", "ok", f"año: {rev_hist[-1].get('year', '?')}", dur)

            # Actualizar earnings scheduling
            self._update_earnings_meta(ticker)
            return True

        except Exception as e:
            dur = time.time() - t0
            logger.error(f"  {ticker}: ERROR en full_refresh — {e}")
            self._log(ticker, "full_refresh", "error", str(e), dur)
            self.conn.execute(
                "UPDATE ticker_meta SET last_error=?, refresh_in_progress=0 WHERE ticker=?",
                (str(e)[:500], ticker),
            )
            self.conn.commit()
            return False
        finally:
            self.conn.execute(
                "UPDATE ticker_meta SET refresh_in_progress=0 WHERE ticker=?", (ticker,)
            )
            self.conn.commit()

    def smart_refresh(self, tickers: list, force: bool = False,
                      background: bool = True) -> dict:
        """
        Refresh inteligente para una lista de tickers.
        Solo refresca los que check_staleness() marca como stale.

        background=True → corre en un hilo aparte (no bloquea el dashboard).
        Retorna {ticker: 'refreshed'|'skipped'|'error'}
        """
        def _run():
            results = {}
            stale = []
            if force:
                stale = tickers
            else:
                logger.info("Verificando staleness...")
                for tk in tickers:
                    is_stale, reason = self.check_staleness(tk)
                    if is_stale:
                        stale.append(tk)
                        logger.info(f"  {tk}: STALE — {reason}")
                    else:
                        results[tk] = "skipped"

            if not stale:
                logger.info("Todos los tickers vigentes — sin refreshes necesarios.")
                return results

            logger.info(f"Refrescando {len(stale)} tickers: {stale}")
            for tk in stale:
                ok = self.full_refresh(tk, force=True)
                results[tk] = "refreshed" if ok else "error"

            return results

        if background:
            thread = threading.Thread(target=_run, daemon=True, name="orion-refresh")
            thread.start()
            return {}   # resultados disponibles en DB cuando termine
        else:
            return _run()

    # ─────────────────────────────────────────────────────────────────────────
    # Persistencia
    # ─────────────────────────────────────────────────────────────────────────

    def _save_to_db(self, ticker: str, raw: dict, mets: dict):
        """Guarda raw + métricas en SQLite."""
        today       = date.today().isoformat()
        company     = raw.get("company_info", {})
        cur         = raw.get("current_data", {})
        summ        = mets.get("summary", {})

        # Determinar el período trimestral más reciente en el JSON
        # Buscar la fecha más reciente en los históricos anuales
        rev_hist = raw.get("historical_data", {}).get("revenue_history", [])
        latest_period = None
        if rev_hist:
            latest_yr = max(e["year"] for e in rev_hist if e.get("year"))
            # Inferir fecha de cierre fiscal desde fiscal_year_end_month si está disponible
            fiscal_month = self._get_fiscal_month(ticker)
            latest_period = f"{latest_yr}-{fiscal_month:02d}-01"

        # Upsert en ticker_meta
        is_intl = int(self._is_international(company))
        self.conn.execute(
            """INSERT INTO ticker_meta (
                ticker, name, sector, industry, exchange, currency, country,
                is_international, last_full_update, last_quarterly_period,
                is_stale, refresh_in_progress, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,0,0,datetime('now'))
            ON CONFLICT(ticker) DO UPDATE SET
                name=excluded.name,
                sector=excluded.sector,
                industry=excluded.industry,
                exchange=excluded.exchange,
                currency=excluded.currency,
                country=excluded.country,
                is_international=excluded.is_international,
                last_full_update=excluded.last_full_update,
                last_quarterly_period=excluded.last_quarterly_period,
                is_stale=0,
                refresh_in_progress=0,
                last_error=NULL,
                updated_at=datetime('now')""",
            (
                ticker,
                company.get("name"),
                company.get("sector"),
                company.get("industry"),
                company.get("exchange"),
                company.get("currency"),
                company.get("country"),
                is_intl,
                datetime.now().isoformat(),
                latest_period,
            ),
        )

        # Insertar snapshot (permite histórico de snapshots)
        self.conn.execute(
            """INSERT OR REPLACE INTO metrics_snapshot (
                ticker, snapshot_date, quarterly_period,
                revenue_ttm, net_income_ttm, ebit_ttm, free_cash_flow_ttm,
                market_cap, pe_trailing, roic_pct, wacc_pct, roe_pct, revenue_cagr_pct,
                raw_json, metrics_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ticker, today, latest_period,
                cur.get("revenue_ttm"),
                cur.get("net_income_ttm"),
                cur.get("ebit_ttm"),
                cur.get("free_cash_flow_ttm"),
                cur.get("market_cap"),
                cur.get("pe_ratio_trailing"),
                mets.get("roic", {}).get("roic_pct"),
                raw.get("wacc", {}).get("wacc"),
                mets.get("profitability", {}).get("roe_ttm_pct"),
                mets.get("growth", {}).get("revenue_cagr_pct"),
                json.dumps(raw,  ensure_ascii=False),
                json.dumps(mets, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def _save_json_backup(self, ticker: str, raw: dict):
        """
        Guarda JSON backup en Stock_data/ con el formato del collector.
        NOTA: en full_refresh() se usa export_to_json() del collector directamente.
        Este método queda como utilidad para casos externos (ej. migración).
        """
        date_str = datetime.now().strftime("%Y%m%d")
        out_dir  = self.stock_dir / ticker
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{ticker}_financial_data_{date_str}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"  {ticker}: JSON backup → {out_path.name}")

    def _save_score(self, ticker: str, score_result: dict):
        """
        Guarda el score en scores_history.
        Detecta automáticamente si hubo cambio de categoría y lo loguea.
        """
        today   = date.today().isoformat()
        pillar  = score_result.get("pillar", {})

        # Verificar si hubo cambio de grade respecto al anterior
        prev = self.conn.execute(
            """SELECT grade FROM scores_history
               WHERE ticker=? ORDER BY score_date DESC LIMIT 1""",
            (ticker,)
        ).fetchone()

        new_grade = score_result.get("grade")
        if prev and prev["grade"] and prev["grade"] != new_grade:
            logger.info(
                f"  {ticker}: cambio de categoría {prev['grade']} → {new_grade} "
                f"(score={score_result.get('score'):.1f})"
            )

        self.conn.execute(
            """INSERT OR REPLACE INTO scores_history (
                ticker, score_date, score, grade,
                pillar_profitability, pillar_growth, pillar_balance,
                pillar_valuation, pillar_consistency, pillar_momentum,
                data_quality, weights_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ticker, today,
                score_result.get("score"),
                new_grade,
                pillar.get("profitability"),
                pillar.get("growth"),
                pillar.get("balance"),
                pillar.get("valuation"),
                pillar.get("consistency"),
                pillar.get("momentum"),
                score_result.get("data_quality"),
                json.dumps(score_result.get("weights", {})),
            ),
        )
        self.conn.commit()
        logger.info(
            f"  {ticker}: score guardado — "
            f"{score_result.get('score'):.1f} [{new_grade}]"
        )

    def get_scores(self, *tickers: str) -> list[dict]:
        """
        Retorna el score más reciente para uno o varios tickers.
        Si no se pasan tickers, retorna todos los que tienen score.
        """
        if tickers:
            placeholders = ",".join("?" * len(tickers))
            rows = self.conn.execute(
                f"""SELECT s.ticker, s.score, s.grade, s.score_date,
                           s.pillar_profitability, s.pillar_growth,
                           s.pillar_balance, s.pillar_valuation,
                           s.pillar_consistency, s.pillar_momentum, s.data_quality,
                           m.name, m.sector, COALESCE(m.status,'active') AS status,
                           pd.market_cap
                    FROM scores_history s
                    JOIN (
                        SELECT ticker, MAX(score_date) AS latest
                        FROM scores_history GROUP BY ticker
                    ) latest ON s.ticker=latest.ticker AND s.score_date=latest.latest
                    LEFT JOIN ticker_meta m ON s.ticker=m.ticker
                    LEFT JOIN (
                        SELECT ticker, market_cap
                        FROM price_daily pd2
                        WHERE date = (SELECT MAX(date) FROM price_daily WHERE ticker=pd2.ticker)
                    ) pd ON s.ticker=pd.ticker
                    WHERE s.ticker IN ({placeholders})
                    ORDER BY s.score DESC""",
                tickers,
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT s.ticker, s.score, s.grade, s.score_date,
                          s.pillar_profitability, s.pillar_growth,
                          s.pillar_balance, s.pillar_valuation,
                          s.pillar_consistency, s.pillar_momentum, s.data_quality,
                          m.name, m.sector, COALESCE(m.status,'active') AS status,
                          pd.market_cap
                   FROM scores_history s
                   JOIN (
                       SELECT ticker, MAX(score_date) AS latest
                       FROM scores_history GROUP BY ticker
                   ) latest ON s.ticker=latest.ticker AND s.score_date=latest.latest
                   LEFT JOIN ticker_meta m ON s.ticker=m.ticker
                   LEFT JOIN (
                       SELECT ticker, market_cap
                       FROM price_daily pd2
                       WHERE date = (SELECT MAX(date) FROM price_daily WHERE ticker=pd2.ticker)
                   ) pd ON s.ticker=pd.ticker
                   ORDER BY s.score DESC"""
            ).fetchall()

        return [dict(r) for r in rows]

    def _get_fiscal_month(self, ticker: str) -> int:
        """Devuelve el mes de cierre fiscal (default 12=Diciembre)."""
        row = self.conn.execute(
            "SELECT fiscal_year_end_month FROM ticker_meta WHERE ticker=?", (ticker,)
        ).fetchone()
        if row and row["fiscal_year_end_month"]:
            return row["fiscal_year_end_month"]
        return 12

    def _update_earnings_meta(self, ticker: str):
        """Actualiza next_earnings_date y fiscal_year_end_month desde yfinance."""
        try:
            import yfinance as yf
            tk_obj   = yf.Ticker(yf_symbol(ticker))
            calendar = tk_obj.calendar or {}

            # Próximos earnings
            earnings_dates = calendar.get("Earnings Date", [])
            next_ed = None
            if earnings_dates:
                # Puede ser lista de Timestamps
                next_ed = str(earnings_dates[0].date()) if hasattr(earnings_dates[0], "date") else str(earnings_dates[0])

            # Cierre fiscal
            fiscal_end = tk_obj.info.get("fiscalYearEnd", "December")
            month_map  = {
                "January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
                "July":7,"August":8,"September":9,"October":10,"November":11,"December":12
            }
            fiscal_month = month_map.get(fiscal_end, 12)

            self.conn.execute(
                """UPDATE ticker_meta SET
                    next_earnings_date=?,
                    fiscal_year_end_month=?,
                    updated_at=datetime('now')
                   WHERE ticker=?""",
                (next_ed, fiscal_month, ticker),
            )
            self.conn.commit()
            logger.info(f"  {ticker}: próximos earnings={next_ed}, fiscal_month={fiscal_month}")

        except Exception as e:
            logger.warning(f"  {ticker}: no se pudo obtener earnings meta — {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Lectura para el dashboard
    # ─────────────────────────────────────────────────────────────────────────

    def get_latest_prices(self, tickers: list) -> dict:
        """
        Retorna {ticker: {"price": float, "market_cap": float}} con el precio
        y market cap más reciente para cada ticker de la lista.
        Tickers sin datos quedan ausentes del dict resultado.
        """
        if not tickers:
            return {}
        placeholders = ",".join("?" * len(tickers))
        rows = self.conn.execute(
            f"""SELECT p.ticker, p.price, p.market_cap
                FROM price_daily p
                JOIN (SELECT ticker, MAX(date) d FROM price_daily GROUP BY ticker) lp
                  ON p.ticker=lp.ticker AND p.date=lp.d
                WHERE p.ticker IN ({placeholders})""",
            tickers,
        ).fetchall()
        return {r["ticker"]: {"price": r["price"], "market_cap": r["market_cap"]}
                for r in rows}

    def load(self, ticker: str) -> tuple[Optional[dict], Optional[dict]]:
        """
        Carga raw + métricas desde DB.
        Retorna (raw, metrics) o (None, None) si no existe.

        Fallback automático a JSON más reciente si no está en DB.
        """
        # Intentar desde DB: snapshot más reciente CON datos (descargas vacías
        # de deslistados no deben tapar el último snapshot bueno)
        row = self.conn.execute(
            """SELECT raw_json, metrics_json FROM metrics_snapshot
               WHERE ticker=?
               ORDER BY COALESCE(json_array_length(
                            json_extract(raw_json,'$.historical_data.revenue_history')),0) > 0 DESC,
                        snapshot_date DESC
               LIMIT 1""",
            (ticker,),
        ).fetchone()

        if row and row["raw_json"]:
            try:
                return json.loads(row["raw_json"]), json.loads(row["metrics_json"])
            except Exception as e:
                logger.warning(f"  {ticker}: error leyendo DB — {e}, intentando JSON")

        # Fallback: JSON más reciente en disco
        return self._load_from_json(ticker)

    def _load_from_json(self, ticker: str) -> tuple[Optional[dict], Optional[dict]]:
        """Carga el JSON más reciente del disco (comportamiento original)."""
        ticker_dir = self.stock_dir / ticker
        if not ticker_dir.exists():
            return None, None

        # Raw data
        candidates = sorted(
                ticker_dir.glob(f"{ticker}_financial_data_*.json") or
                ticker_dir.glob(f"{ticker}_data_*.json"),
                key=lambda p: p.name, reverse=True
            )
        if not candidates:
            return None, None
        with open(candidates[0]) as f:
            raw = json.load(f)

        # Métricas (si existen)
        mets_candidates = sorted(ticker_dir.glob(f"{ticker}_metrics_*.json"), reverse=True)
        mets = None
        if mets_candidates:
            with open(mets_candidates[0]) as f:
                mets = json.load(f)

        return raw, mets

    def get_status(self, tickers: list) -> list[dict]:
        """
        Retorna el estado actual de todos los tickers para mostrar en el dashboard.

        Cada entry: {ticker, name, last_update, quarterly_period,
                     next_earnings, is_stale, price, price_date}
        """
        result = []
        today  = date.today().isoformat()

        for tk in tickers:
            meta = self.conn.execute(
                "SELECT * FROM ticker_meta WHERE ticker=?", (tk,)
            ).fetchone()

            price_row = self.conn.execute(
                """SELECT price, date FROM price_daily
                   WHERE ticker=? ORDER BY date DESC LIMIT 1""", (tk,)
            ).fetchone()

            entry = {
                "ticker":            tk,
                "name":              meta["name"]                  if meta else None,
                "last_full_update":  meta["last_full_update"]      if meta else None,
                "quarterly_period":  meta["last_quarterly_period"] if meta else None,
                "next_earnings":     meta["next_earnings_date"]    if meta else None,
                "is_stale":          bool(meta["is_stale"])        if meta else True,
                "in_progress":       bool(meta["refresh_in_progress"]) if meta else False,
                "last_error":        meta["last_error"]            if meta else None,
                "price":             price_row["price"]            if price_row else None,
                "price_date":        price_row["date"]             if price_row else None,
                "price_is_today":    (price_row["date"] == today)  if price_row else False,
            }
            result.append(entry)

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Migración de JSONs existentes
    # ─────────────────────────────────────────────────────────────────────────

    def migrate_from_json(self, force: bool = False):
        """
        Migra todos los JSONs existentes en Stock_data/ a la DB.
        Toma el archivo más reciente por ticker.

        force=False: solo migra tickers que no estén en la DB.
        """
        if not self.stock_dir.exists():
            logger.warning(f"Stock_data no encontrado en {self.stock_dir}")
            return

        ticker_dirs = [d for d in self.stock_dir.iterdir() if d.is_dir()]
        logger.info(f"Migrando {len(ticker_dirs)} tickers desde JSONs...")

        migrated = 0
        skipped  = 0
        errors   = 0

        for ticker_dir in sorted(ticker_dirs):
            ticker = ticker_dir.name
            t0     = time.time()

            # Verificar si ya existe en DB
            if not force:
                exists = self.conn.execute(
                    "SELECT 1 FROM ticker_meta WHERE ticker=? AND last_full_update IS NOT NULL",
                    (ticker,)
                ).fetchone()
                if exists:
                    logger.info(f"  {ticker}: ya en DB — skip (usa --force para reimportar)")
                    skipped += 1
                    continue

            # Buscar JSON más reciente
            candidates = sorted(
                list(ticker_dir.glob(f"{ticker}_financial_data_*.json")) or
                list(ticker_dir.glob(f"{ticker}_data_*.json")),
                key=lambda p: p.name, reverse=True
            )
            if not candidates:
                logger.warning(f"  {ticker}: sin JSONs encontrados")
                errors += 1
                continue

            try:
                with open(candidates[0]) as f:
                    raw = json.load(f)

                # Intentar cargar métricas precalculadas
                mets_candidates = sorted(
                    ticker_dir.glob(f"{ticker}_metrics_*.json"), reverse=True
                )
                if mets_candidates:
                    with open(mets_candidates[0]) as f:
                        mets = json.load(f)
                else:
                    # Calcular métricas si no existen
                    try:
                        from financial_metrics import calculate_all_metrics
                        mets = calculate_all_metrics(raw)
                    except Exception as e:
                        logger.warning(f"  {ticker}: no se pudo calcular métricas — {e}")
                        mets = {}

                self._save_to_db(ticker, raw, mets)
                self._update_earnings_meta(ticker)

                dur = time.time() - t0
                logger.info(f"  {ticker}: migrado desde {candidates[0].name} ({dur:.1f}s)")
                self._log(ticker, "migrate", "ok", candidates[0].name, dur)
                migrated += 1

            except Exception as e:
                dur = time.time() - t0
                logger.error(f"  {ticker}: ERROR en migración — {e}")
                self._log(ticker, "migrate", "error", str(e), dur)
                errors += 1

        logger.info(
            f"\nMigración completada: {migrated} migrados, "
            f"{skipped} saltados, {errors} errores."
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Lista de tickers conocidos
    # ─────────────────────────────────────────────────────────────────────────

    def get_last_refresh(self, ticker: str) -> str | None:
        """Retorna el timestamp del último full_refresh exitoso del ticker, o None."""
        row = self.conn.execute(
            """SELECT created_at FROM refresh_log
               WHERE ticker=? AND operation='full_refresh' AND status='ok'
               ORDER BY created_at DESC LIMIT 1""",
            (ticker,),
        ).fetchone()
        return row["created_at"] if row else None

    def get_known_tickers(self) -> list[str]:
        """Retorna todos los tickers en la DB."""
        rows = self.conn.execute(
            "SELECT ticker FROM ticker_meta ORDER BY ticker"
        ).fetchall()
        return [r["ticker"] for r in rows]

    def print_status_table(self, tickers: list = None):
        """Imprime tabla de estado en consola."""
        tickers = tickers or self.get_known_tickers()
        if not tickers:
            print("  Sin tickers en la DB. Ejecuta: python data_manager.py migrate")
            return

        statuses = self.get_status(tickers)

        col = {"tk": 8, "name": 28, "update": 12, "period": 12, "earnings": 12, "status": 12}
        sep = "─" * (sum(col.values()) + len(col) * 3 + 2)

        print(f"\n{'='*70}")
        print("  ESTADO DE DATOS — ORION")
        print(f"{'='*70}")
        print(f"  {'TICKER':<{col['tk']}} {'NOMBRE':<{col['name']}} "
              f"{'ACTUALIZ.':<{col['update']}} {'PERÍODO':<{col['period']}} "
              f"{'PRÓX.EARN':<{col['earnings']}} {'ESTADO':<{col['status']}}")
        print(f"  {sep}")

        for s in statuses:
            last_upd = s["last_full_update"][:10] if s["last_full_update"] else "—"
            period   = s["quarterly_period"][:7]  if s["quarterly_period"]  else "—"
            earnings = s["next_earnings"][:10]     if s["next_earnings"]     else "—"

            if s["in_progress"]:
                status_str = "⟳ actualizando"
            elif s["last_error"]:
                status_str = "✗ error"
            elif s["is_stale"]:
                status_str = "⚠ stale"
            elif s["price_is_today"]:
                status_str = "✓ live"
            else:
                status_str = "✓ ok"

            name = (s["name"] or s["ticker"])[:col["name"]]
            print(f"  {s['ticker']:<{col['tk']}} {name:<{col['name']}} "
                  f"{last_upd:<{col['update']}} {period:<{col['period']}} "
                  f"{earnings:<{col['earnings']}} {status_str:<{col['status']}}")

        print(f"  {sep}\n")

    # ──────────────────────────────────────────────────────────────────────────
    # Watchlist
    # ──────────────────────────────────────────────────────────────────────────

    def watchlist_add(self, ticker: str) -> None:
        """Agrega un ticker a la watchlist (ignora si ya existe)."""
        self.conn.execute(
            "INSERT OR IGNORE INTO watchlist (ticker) VALUES (?)", (ticker.upper(),)
        )
        self.conn.commit()

    def delete_ticker(self, ticker: str) -> None:
        """Elimina completamente un ticker de todas las tablas de la DB."""
        tk = ticker.upper()
        for table in ("scores_history", "metrics_snapshot", "price_daily",
                      "refresh_log", "watchlist", "ticker_meta"):
            self.conn.execute(f"DELETE FROM {table} WHERE ticker = ?", (tk,))
        self.conn.commit()

    def watchlist_remove(self, ticker: str) -> None:
        """Elimina un ticker de la watchlist."""
        self.conn.execute(
            "DELETE FROM watchlist WHERE ticker = ?", (ticker.upper(),)
        )
        self.conn.commit()

    def watchlist_set_note(self, ticker: str, note: str) -> None:
        """Actualiza la nota de un ticker en la watchlist."""
        self.conn.execute(
            "UPDATE watchlist SET notes = ? WHERE ticker = ?", (note, ticker.upper())
        )
        self.conn.commit()

    def watchlist_get(self) -> list[dict]:
        """Retorna todos los tickers de la watchlist con sus notas, ordenados por fecha."""
        rows = self.conn.execute(
            "SELECT ticker, added_at, notes FROM watchlist ORDER BY added_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def watchlist_tickers(self) -> set[str]:
        """Retorna el conjunto de tickers actualmente en la watchlist."""
        rows = self.conn.execute("SELECT ticker FROM watchlist").fetchall()
        return {r["ticker"] for r in rows}




def main():
    """
    Modos de uso:
      python data_manager.py migrate               # migrar JSONs existentes a DB
      python data_manager.py migrate --force       # reimportar aunque ya estén
      python data_manager.py status                # ver estado de todos los tickers
      python data_manager.py status AAPL NU        # estado de tickers específicos
      python data_manager.py refresh               # refresh de tickers stale
      python data_manager.py refresh AAPL --force  # forzar refresh de un ticker
      python data_manager.py check AAPL            # verificar staleness de un ticker
      python data_manager.py delisted              # listar deslistados
      python data_manager.py delisted --backfill   # inicializar estado desde refresh_log
      python data_manager.py reactivate CMA        # volver a marcar como activo
      python data_manager.py delist XYZ            # marcar manualmente como deslistado
    """
    args   = sys.argv[1:]
    force  = "--force" in args
    args   = [a for a in args if not a.startswith("--")]

    if not args:
        print(main.__doc__)
        sys.exit(0)

    dm      = DataManager()
    command = args[0]
    if command in ("reactivate", "delist"):
        for tk in args[1:]:
            dm.set_status(tk.upper(), "active" if command == "reactivate" else "delisted")
            print(f"  {tk.upper()}: {'activo' if command == 'reactivate' else 'deslistado'}")
        return
    if command == "delisted":
        if "--backfill" in sys.argv:
            print(f"Backfill: marcados {dm.backfill_status_from_log()}")
        for d in dm.get_delisted():
            print(f"  {d['ticker']:8} desde {(d['delisted_at'] or '')[:10]}  "
                  f"fallos={d['fail_count']}  {d['name'] or ''}")
        return

    tickers = args[1:] or dm.get_known_tickers()

    if command == "migrate":
        dm.migrate_from_json(force=force)

    elif command == "status":
        dm.print_status_table(tickers or None)

    elif command == "check":
        for tk in tickers:
            is_stale, reason = dm.check_staleness(tk)
            icon = "⚠ STALE" if is_stale else "✓ OK"
            print(f"  {tk}: {icon} — {reason}")

    elif command == "refresh":
        if tickers:
            for tk in tickers:
                dm.full_refresh(tk, force=force)
        else:
            dm.smart_refresh(dm.get_known_tickers(), force=force, background=False)
        dm.print_status_table()

    elif command == "startup":
        dm.startup_refresh(tickers)

    else:
        print(f"Comando desconocido: {command}")
        print(main.__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()