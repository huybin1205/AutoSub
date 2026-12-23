"""Low-latency Windows WASAPI Loopback / Microphone audio capture."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
from scipy.signal import resample_poly

from .devices import get_default_loopback_device
from .preprocess import HighPassFilter

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32ms at 16kHz (native Silero VAD frame size)


def resample_to_16k_mono(
    audio: np.ndarray,
    orig_sr: int,
    channels: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert interleaved float32 audio to 16kHz mono float32 in [-1.0, 1.0]."""
    if audio.size == 0:
        return np.empty(0, dtype=np.float32)

    if channels > 1:
        usable = (audio.size // channels) * channels
        mono = audio[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)
    else:
        mono = audio.astype(np.float32, copy=False)

    if orig_sr == target_sr or mono.size == 0:
        return mono

    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    resampled = resample_poly(mono, up, down).astype(np.float32)
    return np.clip(resampled, -1.0, 1.0)


class AudioCapture:
    """Captures system loopback or microphone audio into fixed 512-sample 16kHz frames.

    The PortAudio C callback only enqueues raw PCM bytes (no NumPy/SciPy/Qt calls)
    to prevent native heap corruption or GIL/thread deadlocks on Windows.
    """

    def __init__(
        self,
        device_index: Optional[int] = None,
        target_sr: int = TARGET_SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES,
        max_queue_frames: int = 250,
        level_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.device_index = device_index
        self.target_sr = target_sr
        self.frame_samples = frame_samples
        self.level_callback = level_callback

        self._raw_queue: queue.Queue[bytes] = queue.Queue(maxsize=max_queue_frames)
        self._frame_buffer: list[np.ndarray] = []
        self._pa = None
        self._stream = None
        self._running = False
        self._lock = threading.Lock()
        self._native_sr = target_sr
        self._channels = 1
        self._residual = np.empty(0, dtype=np.float32)
        self._hp_filter = HighPassFilter(cutoff_hz=80.0, sample_rate=target_sr)
        self._last_level_ts = 0.0
        self.active_device_name: str = ""

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> str:
        """Open WASAPI stream and start capturing. Returns active device name."""
        import pyaudiowpatch as pyaudio

        with self._lock:
            if self._running:
                return self.active_device_name

            self._pa = pyaudio.PyAudio()
            try:
                if self.device_index is not None:
                    dev_info = self._pa.get_device_info_by_index(self.device_index)
                else:
                    dev_info = get_default_loopback_device(self._pa)
                    if dev_info is None:
                        raise RuntimeError(
                            "Không tìm thấy thiết bị loa WASAPI Loopback nào trên Windows."
                        )

                self._native_sr = int(dev_info["defaultSampleRate"])
                self._channels = max(1, int(dev_info["maxInputChannels"]))
                self.active_device_name = str(dev_info["name"])
                self._residual = np.empty(0, dtype=np.float32)
                self._hp_filter.reset()
                self._frame_buffer.clear()

                while not self._raw_queue.empty():
                    try:
                        self._raw_queue.get_nowait()
                    except queue.Empty:
                        break

                frames_per_buffer = max(256, int(self._native_sr * 0.032))
                self._running = True
                self._stream = self._pa.open(
                    format=pyaudio.paFloat32,
                    channels=self._channels,
                    rate=self._native_sr,
                    input=True,
                    input_device_index=int(dev_info["index"]),
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=self._on_audio_callback,
                )
                self._stream.start_stream()
                logger.info(
                    "AudioCapture started on '%s' (%d Hz, %d ch)",
                    self.active_device_name,
                    self._native_sr,
                    self._channels,
                )
                return self.active_device_name
            except Exception:
                self._running = False
                self._cleanup_locked()
                raise

    def _on_audio_callback(self, in_data, frame_count, time_info, status_flags):
        # Keep this C-thread callback strictly minimal: copy raw bytes only.
        if not self._running or not in_data:
            return (None, 1)  # paComplete = 1

        try:
            self._raw_queue.put_nowait(bytes(in_data))
        except queue.Full:
            try:
                self._raw_queue.get_nowait()
                self._raw_queue.put_nowait(bytes(in_data))
            except queue.Empty:
                pass
        return (None, 0)  # paContinue = 0

    def read_frame(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """Read next 512-sample 16kHz float32 frame on the Python worker thread."""
        if self._frame_buffer:
            return self._frame_buffer.pop(0)

        try:
            raw_bytes = self._raw_queue.get(timeout=timeout)
        except queue.Empty:
            return None

        raw = np.frombuffer(raw_bytes, dtype=np.float32)
        mono_16k = resample_to_16k_mono(raw, self._native_sr, self._channels, self.target_sr)
        if mono_16k.size == 0:
            return None
        mono_16k = self._hp_filter.process(mono_16k)

        if self.level_callback is not None:
            now = time.monotonic()
            if now - self._last_level_ts >= 0.08:
                self._last_level_ts = now
                rms = float(np.sqrt(np.mean(mono_16k * mono_16k)))
                self.level_callback(min(1.0, rms * 4.0))

        if self._residual.size > 0:
            buf = np.concatenate((self._residual, mono_16k))
        else:
            buf = mono_16k

        offset = 0
        n = buf.size
        while offset + self.frame_samples <= n:
            self._frame_buffer.append(buf[offset : offset + self.frame_samples].copy())
            offset += self.frame_samples
        self._residual = buf[offset:]

        if self._frame_buffer:
            return self._frame_buffer.pop(0)
        return None

    def stop(self) -> None:
        with self._lock:
            if not self._running and self._stream is None and self._pa is None:
                return
            self._running = False
            # Give PortAudio callback a brief moment to observe _running=False and return paComplete
            time.sleep(0.05)
            self._cleanup_locked()

    def _cleanup_locked(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
