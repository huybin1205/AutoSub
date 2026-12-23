"""Real-time crystal-clear TTS playback with FFmpeg atempo speed-up, int16 buffering, and Auto-Ducking."""

from __future__ import annotations

import asyncio
import io
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx
import numpy as np

from src.config.settings import TTSConfig
from .ducking import AudioDucker

logger = logging.getLogger(__name__)

TTS_VOICES = [
    ("google:vi", "Google TTS — Tiếng Việt (Ổn định, có tăng tốc atempo)"),
    ("google:en", "Google TTS — English"),
    ("edge:vi-VN-HoaiMyNeural", "Edge Neural — Hoài My (Nữ, tự động fallback Google)"),
    ("edge:vi-VN-NamMinhNeural", "Edge Neural — Nam Minh (Nam, tự động fallback Google)"),
]


@dataclass
class OutputDeviceInfo:
    index: int
    name: str
    is_default: bool
    sample_rate: int
    channels: int

    @property
    def display_name(self) -> str:
        tag = " (Mặc định)" if self.is_default else ""
        return f"{self.name}{tag}"


def list_output_devices() -> List[OutputDeviceInfo]:
    """List Windows WASAPI output (speaker/headphone) devices for TTS playback."""
    import pyaudiowpatch as pyaudio

    devices: List[OutputDeviceInfo] = []
    pa = pyaudio.PyAudio()
    try:
        default_out_idx: Optional[int] = None
        wasapi_host_idx: Optional[int] = None
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_host_idx = int(wasapi_info["index"])
            default_out_idx = int(wasapi_info["defaultOutputDevice"])
        except Exception:
            try:
                default_out_idx = int(pa.get_default_output_device_info()["index"])
            except Exception:
                pass

        for i in range(pa.get_device_count()):
            try:
                dev = pa.get_device_info_by_index(i)
            except Exception:
                continue
            if dev.get("isLoopbackDevice", False):
                continue
            if int(dev.get("maxOutputChannels", 0)) <= 0:
                continue
            if wasapi_host_idx is not None and int(dev.get("hostApi", -1)) != wasapi_host_idx:
                continue
            devices.append(
                OutputDeviceInfo(
                    index=i,
                    name=str(dev["name"]),
                    is_default=(i == default_out_idx),
                    sample_rate=int(dev["defaultSampleRate"]),
                    channels=min(2, max(1, int(dev["maxOutputChannels"]))),
                )
            )
    finally:
        pa.terminate()

    devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return devices


def _decode_mp3_to_int16(
    mp3_bytes: bytes,
    target_sr: int,
    channels: int,
    tempo: float = 1.0,
    volume: float = 1.0,
) -> np.ndarray:
    """Decode MP3 with pitch-preserving FFmpeg atempo + clean s16 conversion."""
    import av

    tempo = max(0.75, min(1.8, float(tempo)))
    layout = "stereo" if channels >= 2 else "mono"

    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        stream = container.streams.audio[0]
        graph = av.filter.Graph()
        src = graph.add_abuffer(template=stream)
        node = src

        if abs(tempo - 1.0) > 0.02:
            atempo = graph.add("atempo", f"{tempo:.2f}")
            node.link_to(atempo)
            node = atempo

        if abs(volume - 1.0) > 0.02:
            vol = graph.add("volume", f"{max(0.05, min(1.8, volume)):.2f}")
            node.link_to(vol)
            node = vol

        aformat = graph.add(
            "aformat",
            f"sample_fmts=s16:channel_layouts={layout}:sample_rates={target_sr}",
        )
        sink = graph.add("abuffersink")
        node.link_to(aformat)
        aformat.link_to(sink)
        graph.configure()

        for frame in container.decode(stream):
            src.push(frame)
        src.push(None)

        chunks: List[np.ndarray] = []
        while True:
            try:
                out_frame = sink.pull()
            except Exception:
                break
            arr = out_frame.to_ndarray().reshape(-1).astype(np.int16, copy=False)
            if arr.size:
                chunks.append(arr)

    if not chunks:
        return np.empty(0, dtype=np.int16)

    pcm = np.concatenate(chunks)
    # 20ms silent lead-in/out so DisplayPort/HDMI DACs never pop or crackle
    pad = np.zeros(int(target_sr * 0.02) * channels, dtype=np.int16)
    return np.concatenate((pad, pcm, pad))


async def _synthesize_edge_tts(text: str, voice: str, rate_pct: int) -> bytes:
    import edge_tts

    sign = "+" if rate_pct >= 0 else ""
    comm = edge_tts.Communicate(text=text, voice=voice, rate=f"{sign}{rate_pct}%")
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


class RealtimeTTSSpeaker:
    """Asynchronous real-time TTS queue with persistent int16 output, atempo, and Auto-Ducking."""

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ducker = AudioDucker(duck_ratio=config.duck_volume)
        self._http = httpx.Client(
            timeout=6.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        self._speaking = False
        self._last_speak_end_ts = 0.0

    @property
    def is_speaking(self) -> bool:
        if self._speaking:
            return True
        return (time.monotonic() - self._last_speak_end_ts) < 0.15

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ducker.duck_ratio = self.config.duck_volume
        self._thread = threading.Thread(target=self._worker_loop, name="TTSWorker", daemon=True)
        self._thread.start()

    def enqueue(self, text: str) -> None:
        if not self.config.enabled or self._stop_event.is_set():
            return
        cleaned = text.strip()
        if len(cleaned) < 4 or len(cleaned.split()) < 2:
            return
        try:
            self._queue.put_nowait(cleaned)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(cleaned)
            except queue.Empty:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        self._speaking = False
        self._ducker.restore()

    def _fetch_google_mp3(self, text: str, lang: str) -> bytes:
        chunk_text = text[:195].strip()
        resp = self._http.get(
            "https://translate.google.com/translate_tts",
            params={"ie": "UTF-8", "client": "tw-ob", "tl": lang, "q": chunk_text},
        )
        resp.raise_for_status()
        return resp.content if len(resp.content) >= 256 else b""

    def _get_output_device_spec(self, pa) -> tuple[int, int, int]:
        import pyaudiowpatch as pyaudio

        if self.config.output_device_index is not None:
            dev = pa.get_device_info_by_index(int(self.config.output_device_index))
        else:
            try:
                wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                dev = pa.get_device_info_by_index(int(wasapi_info["defaultOutputDevice"]))
            except Exception:
                dev = pa.get_default_output_device_info()
        return (
            int(dev["index"]),
            int(dev["defaultSampleRate"]),
            min(2, max(1, int(dev["maxOutputChannels"]))),
        )

    def _worker_loop(self) -> None:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        try:
            dev_idx, out_sr, out_ch = self._get_output_device_spec(pa)
            while not self._stop_event.is_set():
                try:
                    text = self._queue.get(timeout=0.15)
                except queue.Empty:
                    continue
                if text is None:
                    break
                if not self.config.enabled:
                    continue

                stream = None
                try:
                    voice_spec = self.config.voice or "google:vi"
                    tempo = 1.0 + (int(self.config.rate_percent) / 100.0)
                    mp3_bytes = b""

                    if voice_spec.startswith("edge:"):
                        edge_voice = voice_spec.split(":", 1)[1]
                        try:
                            mp3_bytes = asyncio.run(
                                _synthesize_edge_tts(text, edge_voice, int(self.config.rate_percent))
                            )
                            tempo = 1.0  # Already sped up natively by Edge
                        except Exception as edge_exc:
                            logger.warning("Edge TTS failed (%s); falling back to Google TTS.", edge_exc)
                            lang = "en" if edge_voice.startswith("en-") else "vi"
                            mp3_bytes = self._fetch_google_mp3(text, lang=lang)
                    else:
                        lang = voice_spec.split(":", 1)[1] if ":" in voice_spec else "vi"
                        mp3_bytes = self._fetch_google_mp3(text, lang=lang)

                    if not mp3_bytes or self._stop_event.is_set():
                        continue

                    pcm16 = _decode_mp3_to_int16(
                        mp3_bytes,
                        target_sr=out_sr,
                        channels=out_ch,
                        tempo=tempo,
                        volume=float(self.config.volume),
                    )
                    if pcm16.size == 0 or self._stop_event.is_set():
                        continue

                    stream = pa.open(
                        format=pyaudio.paInt16,
                        channels=out_ch,
                        rate=out_sr,
                        output=True,
                        output_device_index=dev_idx,
                        frames_per_buffer=4096,
                    )

                    self._speaking = True
                    if self.config.auto_duck:
                        self._ducker.duck_ratio = self.config.duck_volume
                        self._ducker.duck()

                    block_samples = 4096 * out_ch
                    for offset in range(0, pcm16.size, block_samples):
                        if self._stop_event.is_set() or not self.config.enabled:
                            break
                        stream.write(pcm16[offset : offset + block_samples].tobytes())
                except Exception as exc:
                    logger.warning("TTS synthesis/playback error: %s", exc)
                finally:
                    self._last_speak_end_ts = time.monotonic()
                    self._speaking = False
                    if self.config.auto_duck:
                        self._ducker.restore()
                    if stream is not None:
                        try:
                            stream.stop_stream()
                            stream.close()
                        except Exception:
                            pass
        finally:
            try:
                pa.terminate()
            except Exception:
                pass
