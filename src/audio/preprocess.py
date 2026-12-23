"""Lightweight CPU audio pre-processing: 80 Hz High-Pass Filter & Soft Speech AGC."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


class HighPassFilter:
    """Stateful 2nd-order Butterworth high-pass filter to remove sub-80Hz rumble/bass."""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = 16000) -> None:
        self._sos = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
        self._zi = sosfilt_zi(self._sos) * 0.0

    def reset(self) -> None:
        self._zi = sosfilt_zi(self._sos) * 0.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return audio
        filtered, self._zi = sosfilt(self._sos, audio.astype(np.float64, copy=False), zi=self._zi)
        return np.clip(filtered, -1.0, 1.0).astype(np.float32)


def normalize_speech_audio(
    audio: np.ndarray,
    target_rms: float = 0.09,
    max_gain: float = 4.5,
    min_rms: float = 0.004,
) -> np.ndarray:
    """Gently normalize speech volume (Soft AGC + peak protection) for clearer ASR."""
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(audio * audio)))
    if rms < min_rms:
        return audio.astype(np.float32, copy=False)

    gain = min(max_gain, target_rms / rms)
    if 0.85 <= gain <= 1.15:
        return audio.astype(np.float32, copy=False)

    boosted = audio.astype(np.float32, copy=False) * gain
    peak = float(np.max(np.abs(boosted)))
    if peak > 0.95:
        boosted = boosted * (0.95 / peak)
    return boosted
