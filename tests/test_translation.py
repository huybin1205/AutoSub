from typing import List, Optional

from src.translation.base import BaseTranslator
from src.translation.google_free import GoogleFreeTranslator


class _DummyTranslator(BaseTranslator):
    def __init__(self) -> None:
        super().__init__(cache_size=4)
        self.calls = 0

    def _translate_impl(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        context: Optional[List[str]] = None,
    ) -> str:
        self.calls += 1
        return f"[{target_lang}] {text}"


def test_translator_cache_and_same_language_skip() -> None:
    tr = _DummyTranslator()
    assert tr.translate("Hello", "vi", "en") == "[vi] Hello"
    assert tr.translate("Hello", "vi", "en") == "[vi] Hello"
    assert tr.calls == 1

    # Same source & target language skips API call
    assert tr.translate("Xin chào", "vi", "vi") == "Xin chào"
    assert tr.calls == 1


def test_google_free_translator_live() -> None:
    tr = GoogleFreeTranslator(timeout=8.0)
    try:
        res = tr.translate("Hello world", target_lang="vi", source_lang="en")
        assert isinstance(res, str)
        assert len(res) > 0
    finally:
        tr.close()
