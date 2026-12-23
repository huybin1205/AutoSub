"""Base STT interface, event types, and hallucination filtering."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class TranscriptEvent:
    """Represents an interim or final speech recognition result."""

    segment_id: int
    text: str
    is_final: bool
    language: str = ""
    start_ts: float = 0.0
    end_ts: float = 0.0


# Common Whisper phantom phrases emitted on pure background music / noise
_HALLUCINATION_PATTERNS = {
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching!",
    "thanks for watching",
    "thank you for watching.",
    "thank you for watching!",
    "please subscribe",
    "subscribe",
    "subtitles by",
    "amara.org",
    "you",
    "...",
    "mbc",
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録お願いします",
    "字幕由",
    "谢谢观看",
    "感謝收看",
    "cảm ơn các bạn đã xem",
    "hãy đăng ký kênh",
}

_BRACKETED_NOISE_RE = re.compile(r"^[\[\(\*♪♫\s].*[\]\)\*♪♫\s]$")


def is_hallucination(text: str) -> bool:
    """Filter common Whisper hallucination artifacts on silence/music."""
    cleaned = text.strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    if lower in _HALLUCINATION_PATTERNS:
        return True
    if _BRACKETED_NOISE_RE.match(cleaned) and len(cleaned) < 40:
        return True
    # Filter pure punctuation/symbols
    if all(not ch.isalnum() for ch in cleaned):
        return True
    return False


class BaseSTTEngine(ABC):
    """Abstract base class for batch/segment and streaming STT engines."""

    is_streaming: bool = False

    @abstractmethod
    def load(self, status_callback: Optional[Callable[[str], None]] = None) -> None:
        """Initialize model or verify API configuration."""

    def transcribe_segment(
        self,
        audio: np.ndarray,
        is_final: bool,
        segment_id: int,
        start_ts: float,
        end_ts: float,
    ) -> Optional[TranscriptEvent]:
        """Transcribe a 16kHz mono float32 audio buffer (used by non-streaming engines)."""
        raise NotImplementedError

    def start_stream(
        self,
        on_event: Callable[[TranscriptEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        """Start continuous streaming session (used by streaming engines like Deepgram)."""
        raise NotImplementedError

    def push_audio_frame(self, frame_16k: np.ndarray) -> None:
        """Push a 16kHz float32 audio frame into an active stream."""
        raise NotImplementedError

    def stop(self) -> None:
        """Release resources / close active connections."""
