"""Silero VAD (ONNX via faster-whisper) with RMS energy fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .preprocess import normalize_speech_audio

logger = logging.getLogger(__name__)


@dataclass
class SpeechSegment:
    """Audio segment emitted by VoiceActivityDetector."""

    audio: np.ndarray
    is_final: bool
    duration_s: float


class VoiceActivityDetector:
    """Streaming frame-by-frame VAD for 16kHz 512-sample (32ms) frames.

    Uses faster-whisper's bundled Silero VAD ONNX model (zero PyTorch overhead)
    and falls back to an RMS energy detector if ONNX initialization fails.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.45,
        silence_duration_ms: int = 500,
        max_speech_duration_s: float = 10.0,
        pre_speech_pad_frames: int = 8,  # ~256ms lead-in pad
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.silence_duration_ms = silence_duration_ms
        self.max_speech_duration_s = max_speech_duration_s
        self.pre_speech_pad_frames = pre_speech_pad_frames

        self._session = None
        self._onnx_version: int = 0  # 4: (input, h, c) | 5: (input, state)
        self._onnx_needs_sr: bool = False
        self._onnx_needs_context: bool = False
        self._h: Optional[np.ndarray] = None
        self._c: Optional[np.ndarray] = None
        self._state: Optional[np.ndarray] = None
        self._context: Optional[np.ndarray] = None
        self._use_onnx = False
        self._init_onnx_vad()

        # Streaming state
        self._ring_buffer: list[np.ndarray] = []
        self._speech_frames: list[np.ndarray] = []
        self._in_speech = False
        self._silence_frames = 0
        self._frame_ms = 32.0

    def _init_onnx_vad(self) -> None:
        try:
            from faster_whisper.vad import get_vad_model

            vad_model = get_vad_model()
            if hasattr(vad_model, "session"):
                self._session = vad_model.session
                inputs = self._session.get_inputs()
                input_names = {inp.name for inp in inputs}
                self._onnx_needs_sr = "sr" in input_names
                if "h" in input_names and "c" in input_names:
                    self._onnx_version = 4
                elif "state" in input_names:
                    self._onnx_version = 5
                else:
                    raise RuntimeError(f"Unknown Silero ONNX inputs: {input_names}")
                for inp in inputs:
                    if inp.name == "input" and len(inp.shape) >= 2 and inp.shape[1] == 576:
                        self._onnx_needs_context = True
                if self._onnx_version == 5:
                    self._onnx_needs_context = True
                self._reset_onnx_state()
                self._use_onnx = True
                logger.info(
                    "Silero VAD ONNX v%d initialized (ctx=%s, sr=%s).",
                    self._onnx_version,
                    self._onnx_needs_context,
                    self._onnx_needs_sr,
                )
        except Exception as exc:
            logger.warning("Silero VAD ONNX unavailable (%s); using RMS fallback.", exc)
            self._use_onnx = False

    def _reset_onnx_state(self) -> None:
        h_shape = (1, 1, 128)
        c_shape = (1, 1, 128)
        state_shape = (2, 1, 128)
        if self._session is not None:
            for inp in self._session.get_inputs():
                shape = tuple(d if isinstance(d, int) and d > 0 else 1 for d in inp.shape)
                if inp.name == "h":
                    h_shape = shape
                elif inp.name == "c":
                    c_shape = shape
                elif inp.name == "state":
                    state_shape = shape
        self._h = np.zeros(h_shape, dtype=np.float32)
        self._c = np.zeros(c_shape, dtype=np.float32)
        self._state = np.zeros(state_shape, dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def reset(self) -> None:
        self._ring_buffer.clear()
        self._speech_frames.clear()
        self._in_speech = False
        self._silence_frames = 0
        if self._use_onnx:
            self._reset_onnx_state()

    def speech_probability(self, frame_512: np.ndarray) -> float:
        """Return probability [0.0, 1.0] that a 512-sample 16kHz frame contains speech."""
        if frame_512.size == 0:
            return 0.0

        # Quick silence gate to avoid unnecessary ONNX inference on dead silence
        rms = float(np.sqrt(np.mean(frame_512 * frame_512)))
        if rms < 0.002:
            return 0.0

        if self._use_onnx and self._session is not None and frame_512.size == 512:
            try:
                x = frame_512.astype(np.float32).reshape(1, 512)
                x_in = np.concatenate((self._context, x), axis=1) if self._onnx_needs_context else x
                ort_inputs: dict = {"input": x_in}
                if self._onnx_needs_sr:
                    ort_inputs["sr"] = np.array(self.sample_rate, dtype=np.int64)
                if self._onnx_version == 4:
                    ort_inputs["h"] = self._h
                    ort_inputs["c"] = self._c
                    out, self._h, self._c = self._session.run(None, ort_inputs)
                else:
                    ort_inputs["state"] = self._state
                    out, self._state = self._session.run(None, ort_inputs)
                if self._onnx_needs_context:
                    self._context = x[:, -64:]
                return float(np.asarray(out).reshape(-1)[0])
            except Exception as exc:
                logger.warning("Silero ONNX frame inference failed (%s); falling back to RMS.", exc)
                self._use_onnx = False

        # Fallback: smooth RMS-to-probability mapping
        return min(1.0, rms / 0.03)

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def get_current_audio(self) -> Optional[np.ndarray]:
        """Return normalized speech audio collected so far (for interim decoding)."""
        if not self._speech_frames:
            return None
        return normalize_speech_audio(np.concatenate(self._speech_frames))

    def process_frame(self, frame_512: np.ndarray) -> Optional[SpeechSegment]:
        """Feed one 512-sample frame with 2-stage smart endpointing (avoids mid-word cuts)."""
        prob = self.speech_probability(frame_512)
        is_speech = prob >= self.threshold

        if not self._in_speech:
            self._ring_buffer.append(frame_512)
            if len(self._ring_buffer) > self.pre_speech_pad_frames:
                self._ring_buffer.pop(0)

            if is_speech:
                self._in_speech = True
                self._silence_frames = 0
                self._speech_frames = list(self._ring_buffer)
                self._ring_buffer.clear()
            return None

        # Currently inside a speech segment
        self._speech_frames.append(frame_512)
        if is_speech:
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        silence_ms = self._silence_frames * self._frame_ms
        total_duration_s = (len(self._speech_frames) * len(frame_512)) / self.sample_rate

        # Smart endpointing:
        # 1) Normal pause >= silence_duration_ms
        # 2) Past soft max_speech_duration_s -> cut cleanly on any brief micro-pause (>= 128ms)
        # 3) Hard ceiling at max_speech_duration_s + 2.2s if speaker never pauses at all
        hard_max_s = self.max_speech_duration_s + 2.2
        hit_normal_pause = silence_ms >= self.silence_duration_ms
        hit_smart_pause = total_duration_s >= self.max_speech_duration_s and silence_ms >= 128.0
        hit_hard_limit = total_duration_s >= hard_max_s

        if hit_normal_pause or hit_smart_pause or hit_hard_limit:
            raw_audio = np.concatenate(self._speech_frames)
            self._speech_frames.clear()
            self._in_speech = False
            self._silence_frames = 0

            # Keep a small overlap tail only if force-cut mid-speech at hard ceiling
            if hit_hard_limit and is_speech:
                self._in_speech = True
                tail_samples = int(0.35 * self.sample_rate)
                self._speech_frames = [raw_audio[-tail_samples:]]

            audio = normalize_speech_audio(raw_audio)
            return SpeechSegment(audio=audio, is_final=True, duration_s=total_duration_s)

        return None

    def flush(self) -> Optional[SpeechSegment]:
        """Flush any remaining buffered speech when stopping capture."""
        if not self._speech_frames:
            return None
        audio = np.concatenate(self._speech_frames)
        duration_s = audio.size / self.sample_rate
        self.reset()
        if duration_s < 0.25:
            return None
        return SpeechSegment(audio=audio, is_final=True, duration_s=duration_s)
