"""Free Google Translate client with automatic multi-endpoint fallback (no API key)."""

from __future__ import annotations

import logging
from typing import List, Optional

import httpx

from .base import BaseTranslator

logger = logging.getLogger(__name__)

CLIENTS5_URL = "https://clients5.google.com/translate_a/t"
GTX_URL = "https://translate.googleapis.com/translate_a/single"


class GoogleFreeTranslator(BaseTranslator):
    """Fast, zero-key translator using Google Translate endpoints with automatic fallback."""

    def __init__(self, timeout: float = 6.0) -> None:
        super().__init__()
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )

    def _translate_clients5(self, text: str, target_lang: str, source_lang: str) -> str:
        params = {
            "client": "dict-chrome-ex",
            "sl": source_lang if source_lang else "auto",
            "tl": target_lang,
            "q": text,
        }
        resp = self._client.get(CLIENTS5_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
        # Response format: ["translated text"] or [["translated text", "detected_lang"]]
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, str):
                return first.strip()
            if isinstance(first, list) and first and isinstance(first[0], str):
                return first[0].strip()
        return ""

    def _translate_gtx(self, text: str, target_lang: str, source_lang: str) -> str:
        params = {
            "client": "gtx",
            "sl": source_lang if source_lang else "auto",
            "tl": target_lang,
            "dt": "t",
            "q": text,
        }
        resp = self._client.get(GTX_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            return ""
        parts = [seg[0] for seg in data[0] if isinstance(seg, list) and seg and seg[0]]
        return "".join(parts).strip()

    def _translate_impl(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        last_exc: Optional[Exception] = None
        for fn in (self._translate_clients5, self._translate_gtx):
            try:
                result = fn(text, target_lang, source_lang)
                if result:
                    return result
            except Exception as exc:
                last_exc = exc
                logger.debug("Google translate endpoint %s failed: %s", fn.__name__, exc)

        if last_exc is not None:
            raise last_exc
        return ""

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
