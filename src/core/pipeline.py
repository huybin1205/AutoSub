"""Real-time audio -> VAD -> STT -> Translation pipeline coordinator."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal

from src.audio import AudioCapture, VoiceActivityDetector
from src.config import AppConfig
from src.core.exporter import TranscriptRecord
from src.stt import (
    BaseSTTEngine,
    DeepgramSTTEngine,
    GroqSTTEngine,
    LocalWhisperSTTEngine,
    SherpaOnnxSTTEngine,
    TranscriptEvent,
)
from src.translation import (
    BaseTranslator,
    DeepLTranslator,
    GeminiTranslator,
    GoogleFreeTranslator,
    OpenAITranslator,
)
from src.tts import RealtimeTTSSpeaker

logger = logging.getLogger(__name__)


@dataclass
class SubtitlePayload:
    segment_id: int
    original_text: str
    translated_text: str
    is_final: bool
    language: str = ""


def create_stt_engine(config: AppConfig) -> BaseSTTEngine:
    engine = config.stt.engine.lower()
    if engine == "sherpa":
        return SherpaOnnxSTTEngine(config.stt)
    if engine == "deepgram":
        return DeepgramSTTEngine(config.stt)
    if engine == "groq":
        return GroqSTTEngine(config.stt)
    return LocalWhisperSTTEngine(config.stt)


def create_translator(config: AppConfig) -> BaseTranslator:
    provider = config.translation.provider.lower()
    if provider == "gemini":
        return GeminiTranslator(
            api_key=config.translation.gemini_api_key,
            model=config.translation.gemini_model,
        )
    if provider == "openai":
        return OpenAITranslator(
            api_key=config.translation.openai_api_key,
            model=config.translation.openai_model,
            base_url=config.translation.openai_base_url,
        )
    if provider == "deepl":
        return DeepLTranslator(api_key=config.translation.deepl_api_key)
    return GoogleFreeTranslator()


class AutoSubPipeline(QObject):
    """Coordinates background capture, VAD, STT, and translation threads with Qt Signals."""

    subtitle_updated = Signal(object)  # SubtitlePayload
    history_added = Signal(object)  # TranscriptRecord
    status_changed = Signal(str)
    running_changed = Signal(bool)
    audio_level_changed = Signal(float)
    error_occurred = Signal(str)

    def __init__(self, config: AppConfig, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.config = config
        self._running = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._capture: Optional[AudioCapture] = None
        self._vad: Optional[VoiceActivityDetector] = None
        self._stt_engine: Optional[BaseSTTEngine] = None
        self._translator: Optional[BaseTranslator] = None
        self._tts: Optional[RealtimeTTSSpeaker] = None

        self._threads: List[threading.Thread] = []
        # Keep maxsize=2 so live subtitles never build up a multi-second backlog on CPU
        self._final_stt_queue: queue.Queue[Optional[tuple[int, np.ndarray, float, float]]] = (
            queue.Queue(maxsize=2)
        )
        self._stt_busy = False
        self._interim_slot_lock = threading.Lock()
        self._pending_interim: Optional[tuple[int, np.ndarray, float, float]] = None
        self._interim_event = threading.Event()

        # Translation queues
        self._final_trans_queue: queue.Queue[Optional[TranscriptEvent]] = queue.Queue(maxsize=32)
        self._interim_trans_lock = threading.Lock()
        self._pending_interim_trans: Optional[TranscriptEvent] = None
        self._interim_trans_event = threading.Event()
        self._last_interim_trans_ts: float = 0.0
        self._last_interim_translations: dict[int, str] = {}

        # History & context
        self.history: List[TranscriptRecord] = []
        self._history_lock = threading.Lock()
        self._session_start_ts: float = 0.0
        self._segment_counter: int = 1

    @property
    def is_running(self) -> bool:
        return self._running

    def update_config(self, config: AppConfig) -> None:
        was_running = self._running
        if was_running:
            self.stop()
        self.config = config
        if was_running:
            self.start()

    def clear_history(self) -> None:
        with self._history_lock:
            self.history.clear()

    def get_history(self) -> List[TranscriptRecord]:
        with self._history_lock:
            return list(self.history)

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self.running_changed.emit(True)

        # Start initialization in a worker thread so the UI never freezes while loading Whisper
        init_thread = threading.Thread(target=self._start_worker, name="PipelineInit", daemon=True)
        init_thread.start()

    def _start_worker(self) -> None:
        try:
            self.status_changed.emit("Đang khởi tạo engine...")
            self._session_start_ts = time.monotonic()

            # Reuse warm local STT engine if model & settings match
            if (
                self.config.stt.engine == "local"
                and isinstance(self._stt_engine, LocalWhisperSTTEngine)
                and self._stt_engine.config.local_model == self.config.stt.local_model
            ):
                self._stt_engine.config = self.config.stt
            elif (
                self.config.stt.engine == "sherpa"
                and isinstance(self._stt_engine, SherpaOnnxSTTEngine)
                and self._stt_engine.preset == self.config.stt.sherpa_model
                and self._stt_engine.config.language == self.config.stt.language
                and self._stt_engine.config.hotwords == self.config.stt.hotwords
            ):
                self._stt_engine.config = self.config.stt
            else:
                if self._stt_engine is not None:
                    self._stt_engine.stop()
                self._stt_engine = create_stt_engine(self.config)

            self._stt_engine.load(status_callback=lambda msg: self.status_changed.emit(msg))

            if self._stop_event.is_set():
                return

            if self._translator is not None:
                self._translator.close()
            if self.config.translation.enabled:
                self._translator = create_translator(self.config)
            else:
                self._translator = None

            if self._tts is not None:
                self._tts.stop()
            self._tts = RealtimeTTSSpeaker(self.config.tts)
            if self.config.tts.enabled:
                self._tts.start()

            self._vad = VoiceActivityDetector(
                sample_rate=self.config.audio.sample_rate,
                threshold=self.config.audio.vad_threshold,
                silence_duration_ms=self.config.audio.silence_duration_ms,
                max_speech_duration_s=self.config.audio.max_speech_duration_s,
            )

            self._capture = AudioCapture(
                device_index=self.config.audio.device_index,
                target_sr=self.config.audio.sample_rate,
                level_callback=lambda lvl: self.audio_level_changed.emit(lvl),
            )
            device_name = self._capture.start()

            if self._stop_event.is_set():
                self._capture.stop()
                return

            # Drain queues
            self._drain_queues()

            # Launch workers
            self._threads = []
            if self._stt_engine.is_streaming:
                self._stt_engine.start_stream(
                    on_event=self._on_stt_event,
                    on_error=self._on_engine_error,
                )
                t_audio = threading.Thread(
                    target=self._streaming_audio_loop, name="StreamAudioLoop", daemon=True
                )
                self._threads.append(t_audio)
            else:
                t_audio = threading.Thread(
                    target=self._vad_audio_loop, name="VADAudioLoop", daemon=True
                )
                t_stt = threading.Thread(
                    target=self._batch_stt_loop, name="BatchSTTLoop", daemon=True
                )
                self._threads.extend([t_audio, t_stt])

            t_trans_final = threading.Thread(
                target=self._final_translation_loop, name="FinalTransLoop", daemon=True
            )
            t_trans_interim = threading.Thread(
                target=self._interim_translation_loop, name="InterimTransLoop", daemon=True
            )
            self._threads.extend([t_trans_final, t_trans_interim])

            for t in self._threads:
                t.start()

            short_dev = device_name[:38] + ("..." if len(device_name) > 38 else "")
            self.status_changed.emit(f"Đang nghe: {short_dev}")
        except Exception as exc:
            logger.exception("Failed to start pipeline")
            self.error_occurred.emit(str(exc))
            self.stop()

    def set_tts_enabled(self, enabled: bool) -> None:
        self.config.tts.enabled = enabled
        if self._tts is not None:
            self._tts.config.enabled = enabled
            if enabled and self._running:
                self._tts.start()
            elif not enabled:
                self._tts.stop()

    def stop(self) -> None:
        with self._lock:
            if not self._running and not self._threads:
                return
            self._running = False
            self._stop_event.set()

        if self._tts is not None:
            self._tts.stop()
            self._tts = None

        if self._capture is not None:
            self._capture.stop()
            self._capture = None

        if self._stt_engine is not None and self._stt_engine.is_streaming:
            self._stt_engine.stop()

        # Wake worker threads
        try:
            self._final_stt_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._final_trans_queue.put_nowait(None)
        except queue.Full:
            pass
        self._interim_event.set()
        self._interim_trans_event.set()

        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads.clear()

        self.audio_level_changed.emit(0.0)
        self.running_changed.emit(False)
        self.status_changed.emit("Đã dừng")

    def _drain_queues(self) -> None:
        for q in (self._final_stt_queue, self._final_trans_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        with self._interim_slot_lock:
            self._pending_interim = None
        with self._interim_trans_lock:
            self._pending_interim_trans = None
        self._interim_event.clear()
        self._interim_trans_event.clear()

    def _streaming_audio_loop(self) -> None:
        assert self._capture is not None and self._stt_engine is not None
        while not self._stop_event.is_set():
            frame = self._capture.read_frame(timeout=0.1)
            if frame is None:
                continue
            if self._tts is not None and self.config.tts.echo_guard and self._tts.is_speaking:
                # Skip frames during TTS playback without forcing premature 1-word endpoints
                continue
            self._stt_engine.push_audio_frame(frame)

    def _vad_audio_loop(self) -> None:
        assert self._capture is not None and self._vad is not None
        speech_start_ts: Optional[float] = None
        last_interim_ts = 0.0

        while not self._stop_event.is_set():
            frame = self._capture.read_frame(timeout=0.1)
            if frame is None:
                continue
            if self._tts is not None and self.config.tts.echo_guard and self._tts.is_speaking:
                continue

            now = time.monotonic() - self._session_start_ts
            was_speaking = self._vad.is_speaking
            segment = self._vad.process_frame(frame)

            if not was_speaking and self._vad.is_speaking:
                speech_start_ts = max(0.0, now - 0.25)
                last_interim_ts = now

            if segment is not None:
                seg_id = self._segment_counter
                self._segment_counter += 1
                start_ts = speech_start_ts if speech_start_ts is not None else max(0.0, now - segment.duration_s)
                speech_start_ts = now if self._vad.is_speaking else None

                # Clear stale interim for this segment
                with self._interim_slot_lock:
                    self._pending_interim = None

                try:
                    self._final_stt_queue.put_nowait((seg_id, segment.audio, start_ts, now))
                except queue.Full:
                    logger.warning("Final STT queue full; dropping oldest segment.")
                    try:
                        self._final_stt_queue.get_nowait()
                        self._final_stt_queue.put_nowait((seg_id, segment.audio, start_ts, now))
                    except queue.Empty:
                        pass
                self._interim_event.set()
            elif self._vad.is_speaking:
                # Always emit interim updates whenever the STT worker is idle (true near-realtime)
                if not self._stt_busy:
                    interval = max(0.30, float(self.config.stt.interim_interval_s))
                    if now - last_interim_ts >= interval:
                        cur_audio = self._vad.get_current_audio()
                        if cur_audio is not None and cur_audio.size >= 6400:  # >= 0.4s
                            last_interim_ts = now
                            start_ts = speech_start_ts if speech_start_ts is not None else now
                            with self._interim_slot_lock:
                                self._pending_interim = (
                                    self._segment_counter,
                                    cur_audio,
                                    start_ts,
                                    now,
                                )
                            self._interim_event.set()

        # Flush residual speech on stop
        residual = self._vad.flush()
        if residual is not None:
            now = time.monotonic() - self._session_start_ts
            try:
                self._final_stt_queue.put_nowait(
                    (self._segment_counter, residual.audio, max(0.0, now - residual.duration_s), now)
                )
            except queue.Full:
                pass

    def _batch_stt_loop(self) -> None:
        assert self._stt_engine is not None
        while not self._stop_event.is_set():
            # Prioritize final segments over interim snapshots
            final_item = None
            try:
                final_item = self._final_stt_queue.get_nowait()
            except queue.Empty:
                pass

            if final_item is not None:
                seg_id, audio, start_ts, end_ts = final_item
                self._stt_busy = True
                try:
                    ev = self._stt_engine.transcribe_segment(
                        audio, is_final=True, segment_id=seg_id, start_ts=start_ts, end_ts=end_ts
                    )
                    if ev is not None:
                        self._on_stt_event(ev)
                except Exception as exc:
                    logger.warning("STT final error: %s", exc)
                    self.error_occurred.emit(f"Lỗi STT: {exc}")
                finally:
                    self._stt_busy = False
                continue

            # Otherwise process latest interim snapshot if available
            interim_item = None
            with self._interim_slot_lock:
                interim_item = self._pending_interim
                self._pending_interim = None

            if interim_item is not None:
                seg_id, audio, start_ts, end_ts = interim_item
                self._stt_busy = True
                try:
                    ev = self._stt_engine.transcribe_segment(
                        audio, is_final=False, segment_id=seg_id, start_ts=start_ts, end_ts=end_ts
                    )
                    if ev is not None:
                        self._on_stt_event(ev)
                except Exception as exc:
                    logger.debug("STT interim error: %s", exc)
                finally:
                    self._stt_busy = False
                continue

            self._interim_event.wait(timeout=0.08)
            self._interim_event.clear()

    def _on_stt_event(self, event: TranscriptEvent) -> None:
        if self._stop_event.is_set():
            return

        # Emit original text immediately for zero-latency display
        cached_trans = self._last_interim_translations.get(event.segment_id, "")
        self.subtitle_updated.emit(
            SubtitlePayload(
                segment_id=event.segment_id,
                original_text=event.text,
                translated_text=cached_trans if self.config.translation.enabled else "",
                is_final=event.is_final,
                language=event.language,
            )
        )

        if not self.config.translation.enabled or self._translator is None:
            if event.is_final:
                self._record_history(event, "")
            return

        if event.is_final:
            try:
                self._final_trans_queue.put_nowait(event)
            except queue.Full:
                try:
                    self._final_trans_queue.get_nowait()
                    self._final_trans_queue.put_nowait(event)
                except queue.Empty:
                    pass
        elif self.config.translation.translate_interim:
            with self._interim_trans_lock:
                self._pending_interim_trans = event
            self._interim_trans_event.set()

    def _recent_context(self) -> List[str]:
        with self._history_lock:
            return [r.original_text for r in self.history[-2:]]

    def _final_translation_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event = self._final_trans_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if event is None:
                break

            translated = ""
            if self._translator is not None and self.config.translation.enabled:
                try:
                    translated = self._translator.translate(
                        event.text,
                        target_lang=self.config.translation.target_language,
                        source_lang=event.language or "auto",
                        context=self._recent_context(),
                    )
                except Exception as exc:
                    logger.warning("Translation error: %s", exc)
                    self.error_occurred.emit(f"Lỗi dịch thuật: {exc}")

            self._last_interim_translations.pop(event.segment_id, None)
            self.subtitle_updated.emit(
                SubtitlePayload(
                    segment_id=event.segment_id,
                    original_text=event.text,
                    translated_text=translated,
                    is_final=True,
                    language=event.language,
                )
            )
            self._record_history(event, translated)

    def _interim_translation_loop(self) -> None:
        while not self._stop_event.is_set():
            self._interim_trans_event.wait(timeout=0.15)
            self._interim_trans_event.clear()
            if self._stop_event.is_set():
                break

            now = time.monotonic()
            throttle = max(0.25, float(self.config.translation.interim_throttle_s))
            if now - self._last_interim_trans_ts < throttle:
                continue

            with self._interim_trans_lock:
                event = self._pending_interim_trans
                self._pending_interim_trans = None

            if event is None or self._translator is None or not self.config.translation.enabled:
                continue

            self._last_interim_trans_ts = now
            try:
                translated = self._translator.translate(
                    event.text,
                    target_lang=self.config.translation.target_language,
                    source_lang=event.language or "auto",
                )
            except Exception as exc:
                logger.debug("Interim translation error: %s", exc)
                continue

            if translated and not self._stop_event.is_set():
                self._last_interim_translations[event.segment_id] = translated
                self.subtitle_updated.emit(
                    SubtitlePayload(
                        segment_id=event.segment_id,
                        original_text=event.text,
                        translated_text=translated,
                        is_final=False,
                        language=event.language,
                    )
                )

    def _record_history(self, event: TranscriptEvent, translated_text: str) -> None:
        rec = TranscriptRecord(
            segment_id=event.segment_id,
            start_ts=event.start_ts,
            end_ts=event.end_ts,
            original_text=event.text,
            translated_text=translated_text,
            language=event.language,
        )
        with self._history_lock:
            self.history.append(rec)
        self.history_added.emit(rec)
        if self.config.tts.enabled and self._tts is not None:
            speak_text = translated_text.strip() or event.text.strip()
            if speak_text:
                self._tts.enqueue(speak_text)

    def _on_engine_error(self, message: str) -> None:
        self.error_occurred.emit(message)
