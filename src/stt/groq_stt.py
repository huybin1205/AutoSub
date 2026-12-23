"""Groq Cloud Whisper STT engine (whisper-large-v3-turbo)."""

from __future__ import annotations

import io
import logging
import wave
from typing import Callable, Optional

import httpx
import numpy as np

from src.config.settings import STTConfig
from .base import BaseSTTEngine, TranscriptEvent, is_hallucination

logger = logging.getLogger(__name__)

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class GroqSTTEngine(BaseSTTEngine):
    """Fast cloud Whisper inference via Groq API."""

    is_streaming = False

    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._client = httpx.Client(timeout=15.0)

    def load(self, status_callback: Optional[Callable[[str], None]] = None) -> None:
        if not self.config.groq_api_key.strip():
            raise ValueError("Chưa nhập Groq API Key trong Cài đặt.")
        if status_callback:
            status_callback(f"Sẵn sàng kết nối Groq ({self.config.groq_model})")

    def transcribe_segment(
        self,
        audio: np.ndarray,
        is_final: bool,
        segment_id: int,
        start_ts: float,
        end_ts: float,
    ) -> Optional[TranscriptEvent]:
        if audio.size < 3200:
            return None

        wav_bytes = _float32_to_wav_bytes(audio, 16000)
        data = {
            "model": self.config.groq_model or "whisper-large-v3-turbo",
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if self.config.language not in ("", "auto"):
            data["language"] = self.config.language

        resp = self._client.post(
            GROQ_TRANSCRIPTION_URL,
            headers={"Authorization": f"Bearer {self.config.groq_api_key.strip()}"},
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        )
        resp.raise_for_status()
        payload = resp.json()
        text = str(payload.get("text", "")).strip()
        if not text or is_hallucination(text):
            return None

        detected_lang = str(payload.get("language", ""))
        return TranscriptEvent(
            segment_id=segment_id,
            text=text,
            is_final=is_final,
            language=detected_lang,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def stop(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
