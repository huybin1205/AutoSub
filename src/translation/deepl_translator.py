"""DeepL API translator (supports both Free and Pro API keys)."""

from __future__ import annotations

from typing import List, Optional

import httpx

from .base import BaseTranslator

_DEEPL_TARGET_MAP = {
    "vi": "VI",
    "en": "EN-US",
    "ja": "JA",
    "zh": "ZH-HANS",
    "zh-cn": "ZH-HANS",
    "ko": "KO",
    "fr": "FR",
    "de": "DE",
    "es": "ES",
    "ru": "RU",
}


class DeepLTranslator(BaseTranslator):
    def __init__(self, api_key: str, timeout: float = 8.0) -> None:
        super().__init__()
        self.api_key = api_key.strip()
        if not self.api_key:
            raise ValueError("Chưa nhập DeepL API Key trong Cài đặt.")
        self._endpoint = (
            "https://api-free.deepl.com/v2/translate"
            if self.api_key.endswith(":fx")
            else "https://api.deepl.com/v2/translate"
        )
        self._client = httpx.Client(timeout=timeout)

    def _translate_impl(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        tgt = _DEEPL_TARGET_MAP.get(target_lang.lower(), target_lang.upper())
        payload: dict = {"text": [text], "target_lang": tgt}
        if source_lang and source_lang != "auto":
            payload["source_lang"] = source_lang.split("-")[0].upper()

        resp = self._client.post(
            self._endpoint,
            headers={"Authorization": f"DeepL-Auth-Key {self.api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        translations = resp.json().get("translations", [])
        if not translations:
            return ""
        return str(translations[0].get("text", "")).strip()

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
