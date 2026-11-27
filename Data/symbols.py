"""
ORION — Normalización de símbolos para Yahoo Finance.

En la DB los tickers se guardan en su forma "canónica" (ej. BRK.B, BF.B),
pero Yahoo usa guion para las clases de acciones US (BRK-B, BF-B).
Los sufijos de bolsa internacional (.AX, .TO, .L, .MX...) se dejan igual.
"""
import re

# Clase de acción US: base solo letras + "." + una letra de clase (A-C)
_US_SHARE_CLASS = re.compile(r"^([A-Z]{1,5})\.([A-C])$")

# Sufijos que EODHD usa y Yahoo nombra distinto
_SUFFIX_MAP = {".AU": ".AX"}


def yf_symbol(ticker: str) -> str:
    """Convierte un ticker de la DB al símbolo que espera Yahoo Finance."""
    tk = (ticker or "").strip().upper()
    m = _US_SHARE_CLASS.match(tk)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    for src, dst in _SUFFIX_MAP.items():
        if tk.endswith(src):
            return tk[: -len(src)] + dst
    return tk
