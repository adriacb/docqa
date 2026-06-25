"""
Map free text to a PostgreSQL full-text `regconfig` so BM25 uses the right
stemmer/stopwords per document language. Postgres ships 'spanish' and 'english'
(among others) but no Catalan, so anything outside the supported set falls back
to 'simple' (no stemming, language-agnostic exact-token matching).
"""
from __future__ import annotations

from loguru import logger

# ISO 639-1 (langdetect) → Postgres regconfig
_LANG_TO_CONFIG = {
    "en": "english",
    "es": "spanish",
}
_DEFAULT = "simple"


def detect_ts_config(text: str) -> str:
    """Best-effort language → regconfig. 'simple' when unknown/unsupported/short."""
    sample = (text or "").strip()
    if len(sample) < 20:
        return _DEFAULT
    try:
        from langdetect import detect  # pure-python, lazy import

        code = detect(sample[:4000])
    except Exception as exc:  # noqa: BLE001
        logger.debug("Language detection falló ({}) — usando '{}'.", exc, _DEFAULT)
        return _DEFAULT
    return _LANG_TO_CONFIG.get(code, _DEFAULT)
