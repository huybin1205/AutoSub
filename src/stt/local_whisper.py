"""Local CPU-optimized STT engine using faster-whisper (CTranslate2 INT8)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

from src.config.settings import STTConfig
from .base import BaseSTTEngine, TranscriptEvent, is_hallucination

logger = logging.getLogger(__name__)


class LocalWhisperSTTEngine(BaseSTTEngine):
    """Runs faster-whisper INT8 on CPU tuned for minimal real-time latency."""

    is_streaming = False

    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._model = None
        self._loaded_model_name: Optional[str] = None
        self._lock = threading.Lock()
        self.last_inference_s: float = 0.0
        # Soft language cache to avoid re-running language detection on every short chunk
        self._cached_lang: Optional[str] = None
        self._cached_lang_uses: int = 0

    def load(self, status_callback: Optional[Callable[[str], None]] = None) -> None:
        with self._lock:
            self._cached_lang = None
            self._cached_lang_uses = 0
            if self._model is not None and self._loaded_model_name == self.config.local_model:
                return
            if status_callback:
                status_callback(
                    f"Đang tải model Whisper '{self.config.local_model}' (lần đầu có thể mất 15-60s)..."
                )
            from faster_whisper import WhisperModel

            logger.info(
                "Loading faster-whisper model '%s' on CPU (int8, threads=%d)",
                self.config.local_model,
                self.config.cpu_threads,
            )
            self._model = WhisperModel(
                self.config.local_model,
                device="cpu",
                compute_type="int8",
                cpu_threads=max(2, int(self.config.cpu_threads)),
            )
            self._loaded_model_name = self.config.local_model
            if status_callback:
                status_callback(f"Đã sẵn sàng model Local '{self.config.local_model}'")

    def transcribe_segment(
        self,
        audio: np.ndarray,
        is_final: bool,
        segment_id: int,
        start_ts: float,
        end_ts: float,
    ) -> Optional[TranscriptEvent]:
        if self._model is None or audio.size < 3200:  # < 0.2s
            return None

        if self.config.language not in ("", "auto"):
            language = self.config.language
        elif self._cached_lang and self._cached_lang_uses < 8:
            language = self._cached_lang
            self._cached_lang_uses += 1
        else:
            language = None
            self._cached_lang_uses = 0

        t0 = time.monotonic()
        with self._lock:
            if self._model is None:
                return None
            segments, info = self._model.transcribe(
                audio,
                language=language,
                beam_size=1,  # Greedy decode for maximum real-time speed on CPU
                best_of=1,
                temperature=0.0,
                vad_filter=False,  # Already gated by streaming Silero VAD
                condition_on_previous_text=False,
                without_timestamps=True,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.2,
            )
            parts = []
            for seg in segments:
                if getattr(seg, "no_speech_prob", 0.0) > 0.75:
                    continue
                t = seg.text.strip()
                if t:
                    parts.append(t)

        self.last_inference_s = time.monotonic() - t0
        detected_lang = getattr(info, "language", "") or (language or "")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        if language is None and detected_lang and lang_prob >= 0.85:
            self._cached_lang = detected_lang
            self._cached_lang_uses = 1

        text = " ".join(parts).strip()
        if not text or is_hallucination(text):
            return None

        return TranscriptEvent(
            segment_id=segment_id,
            text=text,
            is_final=is_final,
            language=detected_lang,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def stop(self) -> None:
        pass
