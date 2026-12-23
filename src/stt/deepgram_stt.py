"""Deepgram real-time WebSocket streaming STT engine (~300ms latency)."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from typing import Callable, Optional
from urllib.parse import urlencode

import numpy as np

from src.config.settings import STTConfig
from .base import BaseSTTEngine, TranscriptEvent

logger = logging.getLogger(__name__)


class DeepgramSTTEngine(BaseSTTEngine):
    """True real-time streaming STT via Deepgram Live WebSocket API."""

    is_streaming = True

    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._thread: Optional[threading.Thread] = None
        self._pcm_queue: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=300)
        self._stop_event = threading.Event()
        self._segment_id = 0
        self._session_start = 0.0

    def load(self, status_callback: Optional[Callable[[str], None]] = None) -> None:
        if not self.config.deepgram_api_key.strip():
            raise ValueError("Chưa nhập Deepgram API Key trong Cài đặt.")
        if status_callback:
            status_callback(f"Sẵn sàng kết nối Deepgram ({self.config.deepgram_model})")

    def start_stream(
        self,
        on_event: Callable[[TranscriptEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._stop_event.clear()
        self._segment_id = 1
        self._session_start = time.monotonic()
        while not self._pcm_queue.empty():
            try:
                self._pcm_queue.get_nowait()
            except queue.Empty:
                break

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(on_event, on_error),
            name="DeepgramSTTThread",
            daemon=True,
        )
        self._thread.start()

    def push_audio_frame(self, frame_16k: np.ndarray) -> None:
        if self._stop_event.is_set():
            return
        pcm16 = (np.clip(frame_16k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        try:
            self._pcm_queue.put_nowait(pcm16)
        except queue.Full:
            try:
                self._pcm_queue.get_nowait()
                self._pcm_queue.put_nowait(pcm16)
            except queue.Empty:
                pass

    def _build_url(self) -> str:
        params = {
            "model": self.config.deepgram_model or "nova-2",
            "encoding": "linear16",
            "sample_rate": "16000",
            "channels": "1",
            "interim_results": "true",
            "smart_format": "true",
            "punctuate": "true",
            "endpointing": "350",
        }
        if self.config.language in ("", "auto"):
            params["detect_language"] = "true"
        else:
            params["language"] = self.config.language
        return f"wss://api.deepgram.com/v1/listen?{urlencode(params)}"

    def _run_loop(
        self,
        on_event: Callable[[TranscriptEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        try:
            asyncio.run(self._ws_session(on_event))
        except Exception as exc:
            if not self._stop_event.is_set():
                logger.error("Deepgram stream error: %s", exc)
                on_error(f"Lỗi Deepgram WebSocket: {exc}")

    async def _ws_session(self, on_event: Callable[[TranscriptEvent], None]) -> None:
        import websockets

        url = self._build_url()
        headers = {"Authorization": f"Token {self.config.deepgram_api_key.strip()}"}

        async with websockets.connect(
            url,
            additional_headers=headers,
            ping_interval=15,
            ping_timeout=10,
        ) as ws:
            sender = asyncio.create_task(self._sender_task(ws))
            receiver = asyncio.create_task(self._receiver_task(ws, on_event))
            done, pending = await asyncio.wait(
                [sender, receiver], return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc and not self._stop_event.is_set():
                    raise exc

    async def _sender_task(self, ws) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = await asyncio.to_thread(self._pcm_queue.get, True, 0.1)
            except queue.Empty:
                continue
            if chunk is None:
                break
            await ws.send(chunk)
        try:
            await ws.send(json.dumps({"type": "CloseStream"}))
        except Exception:
            pass

    async def _receiver_task(self, ws, on_event: Callable[[TranscriptEvent], None]) -> None:
        async for raw_msg in ws:
            if self._stop_event.is_set():
                break
            try:
                data = json.loads(raw_msg)
            except Exception:
                continue
            if data.get("type") != "Results":
                continue

            channel = data.get("channel", {})
            alts = channel.get("alternatives", [])
            if not alts:
                continue
            transcript = str(alts[0].get("transcript", "")).strip()
            if not transcript:
                continue

            is_final = bool(data.get("is_final", False))
            detected_lang = str(
                channel.get("detected_language")
                or ("" if self.config.language == "auto" else self.config.language)
            )
            now = time.monotonic() - self._session_start
            duration = float(data.get("duration", 0.0))

            event = TranscriptEvent(
                segment_id=self._segment_id,
                text=transcript,
                is_final=is_final,
                language=detected_lang,
                start_ts=max(0.0, now - duration),
                end_ts=now,
            )
            on_event(event)
            if is_final:
                self._segment_id += 1

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._pcm_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
