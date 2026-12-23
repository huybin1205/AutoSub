"""Base translation interface with thread-safe LRU cache."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import List, Optional


class BaseTranslator(ABC):
    """Abstract base class for subtitle translators."""

    def __init__(self, cache_size: int = 512) -> None:
        self._cache: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._cache_size = cache_size
        self._cache_lock = threading.Lock()

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""

        # Skip translation when source and target language match
        norm_src = (source_lang or "auto").lower().split("-")[0]
        norm_tgt = (target_lang or "vi").lower().split("-")[0]
        if norm_src != "auto" and norm_src == norm_tgt:
            return cleaned

        cache_key = (cleaned, norm_src, target_lang.lower())
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached

        result = self._translate_impl(cleaned, target_lang, source_lang, context)
        if result:
            with self._cache_lock:
                self._cache[cache_key] = result
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return result

    @abstractmethod
    def _translate_impl(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        """Perform actual translation call."""

    def close(self) -> None:
        """Clean up HTTP clients."""
