"""Context-aware LLM translators (Google Gemini & OpenAI-compatible APIs)."""

from __future__ import annotations

from typing import List, Optional

import httpx

from .base import BaseTranslator

_LANG_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
    "ja": "Japanese",
    "zh-cn": "Simplified Chinese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
}


def _build_prompt(text: str, target_lang: str, context: Optional[List[str]] = None) -> str:
    lang_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    ctx_block = ""
    if context:
        recent = "\n".join(f"- {line}" for line in context[-2:] if line.strip())
        if recent:
            ctx_block = f"Previous subtitle lines for context only (do not translate these):\n{recent}\n\n"
    return (
        f"You are a real-time subtitle translator. Translate the following spoken line into natural, "
        f"concise {lang_name}. Output ONLY the translated text with no quotes, labels, or explanations.\n\n"
        f"{ctx_block}Line to translate:\n{text}"
    )


class GeminiTranslator(BaseTranslator):
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 10.0) -> None:
        super().__init__()
        self.api_key = api_key.strip()
        if not self.api_key:
            raise ValueError("Chưa nhập Gemini API Key trong Cài đặt.")
        self.model = model.strip() or "gemini-2.5-flash"
        self._client = httpx.Client(timeout=timeout)

    def _translate_impl(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        prompt = _build_prompt(text, target_lang, context)
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256},
        }
        resp = self._client.post(url, json=payload)
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(str(p.get("text", "")) for p in parts).strip()

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


class OpenAITranslator(BaseTranslator):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 10.0,
    ) -> None:
        super().__init__()
        self.api_key = api_key.strip()
        self.model = model.strip() or "gpt-4o-mini"
        self.base_url = base_url.rstrip("/") or "https://api.openai.com/v1"
        if not self.api_key and "openai.com" in self.base_url:
            raise ValueError("Chưa nhập OpenAI API Key trong Cài đặt.")
        self._client = httpx.Client(timeout=timeout)

    def _translate_impl(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        prompt = _build_prompt(text, target_lang, context)
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = self._client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "temperature": 0.1,
                "max_tokens": 256,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        resp.raise_for_status()
        choices = resp.json().get("choices", [])
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content", "")).strip()

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
