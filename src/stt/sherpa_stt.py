"""Ultra-fast local CPU STT engines powered by sherpa-onnx (C++ ONNX Runtime).

Supports:
- sensevoice: Multilingual (EN/ZH/JA/KO/YUE) SenseVoice-Small INT8 (~70-150ms on CPU)
- streaming_en: True word-by-word Streaming Zipformer English (~200ms, ultra-low CPU)
- zipformer_vi: Vietnamese Zipformer INT8 (~80-150ms on CPU)
"""

from __future__ import annotations

import logging
import queue
import shutil
import tarfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import httpx
import numpy as np

from src.config.settings import PROJECT_ROOT, STTConfig
from .base import BaseSTTEngine, TranscriptEvent, is_hallucination
from .text_normalizer import normalize_english_asr

logger = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "models" / "sherpa-onnx"

SHERPA_MODELS: Dict[str, Dict[str, str]] = {
    "sensevoice": {
        "label": "SenseVoice-Small INT8 (Đa ngôn ngữ: Anh/Nhật/Trung/Hàn)",
        "dir_name": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
        "streaming": "0",
    },
    "parakeet_v3": {
        "label": "NVIDIA Parakeet-TDT 0.6B v3 INT8 (Siêu chuẩn cho Anh & 25 ngôn ngữ Âu)",
        "dir_name": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        "streaming": "0",
    },
    "streaming_en": {
        "label": "Streaming Zipformer English (Hiện từng chữ real-time ~0.2s)",
        "dir_name": "sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        "streaming": "1",
    },
    "zipformer_vi": {
        "label": "Zipformer Tiếng Việt INT8 (Siêu nhanh trên CPU)",
        "dir_name": "sherpa-onnx-zipformer-vi-int8-2025-04-20",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-vi-int8-2025-04-20.tar.bz2",
        "streaming": "0",
    },
}


def _parse_hotwords_list(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    parts = [p.strip() for chunk in raw.splitlines() for p in chunk.split(",")]
    return [p for p in parts if len(p) >= 2]


def _prepare_bpe_hotwords_files(model_dir: Path, hotwords: list[str]) -> tuple[str, str]:
    """Generate bpe.vocab (from tokens.txt) and hotwords.txt for sherpa-onnx hotword boosting."""
    if not hotwords:
        return ("", "")

    vocab_path = model_dir / "bpe.vocab"
    tokens_path = model_dir / "tokens.txt"
    if not vocab_path.exists() and tokens_path.exists():
        lines = []
        for raw_line in tokens_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if parts:
                lines.append(f"{parts[0]}\t0.0")
        vocab_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    hw_path = model_dir / "autosub_hotwords.txt"
    # Streaming Zipformer EN tokens are uppercase BPE pieces
    hw_lines = [f"{hw.upper()} :2.0" for hw in hotwords]
    hw_path.write_text("\n".join(hw_lines) + "\n", encoding="utf-8")
    return (str(hw_path), str(vocab_path) if vocab_path.exists() else "")


def _find_onnx(model_dir: Path, prefix: str) -> str:
    """Prefer int8 ONNX file matching prefix, fallback to fp32."""
    int8_matches = sorted(model_dir.glob(f"{prefix}*int8*.onnx"))
    if int8_matches:
        return str(int8_matches[0])
    matches = sorted(model_dir.glob(f"{prefix}*.onnx"))
    if matches:
        return str(matches[0])
    raise FileNotFoundError(f"Không tìm thấy file {prefix}*.onnx trong {model_dir}")


def ensure_sherpa_model(
    preset: str,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Download and extract a sherpa-onnx model archive on first use."""
    info = SHERPA_MODELS.get(preset, SHERPA_MODELS["sensevoice"])
    target_dir = MODELS_DIR / info["dir_name"]
    if target_dir.exists() and (target_dir / "tokens.txt").exists():
        return target_dir

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = MODELS_DIR / f"{info['dir_name']}.tar.bz2.tmp"
    url = info["url"]

    if status_callback:
        status_callback(f"Đang tải {info['label']} (chỉ tải 1 lần)...")
    logger.info("Downloading sherpa-onnx model '%s' from %s", preset, url)

    try:
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", "0") or 0)
                downloaded = 0
                last_pct = -1
                with open(archive_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0 and status_callback:
                            pct = int(downloaded * 100 / total)
                            if pct >= last_pct + 5:
                                last_pct = pct
                                mb = downloaded / (1024 * 1024)
                                tot_mb = total / (1024 * 1024)
                                status_callback(
                                    f"Đang tải {info['label']}: {pct}% ({mb:.0f}/{tot_mb:.0f} MB)"
                                )

        if status_callback:
            status_callback(f"Đang giải nén {info['label']}...")

        extract_tmp = MODELS_DIR / f".tmp_{info['dir_name']}"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
        extract_tmp.mkdir(parents=True, exist_ok=True)

        with tarfile.open(archive_path, "r:bz2") as tf:
            tf.extractall(extract_tmp)

        extracted_sub = extract_tmp / info["dir_name"]
        if not extracted_sub.exists():
            # Fallback if archive root folder name differs
            subdirs = [p for p in extract_tmp.iterdir() if p.is_dir()]
            extracted_sub = subdirs[0] if subdirs else extract_tmp

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(str(extracted_sub), str(target_dir))
        shutil.rmtree(extract_tmp, ignore_errors=True)
    finally:
        if archive_path.exists():
            try:
                archive_path.unlink()
            except Exception:
                pass

    return target_dir


class SherpaOnnxSTTEngine(BaseSTTEngine):
    """Ultra-fast local STT using sherpa-onnx (both offline SenseVoice/Zipformer & online streaming)."""

    def __init__(self, config: STTConfig) -> None:
        self.config = config
        preset = config.sherpa_model if config.sherpa_model in SHERPA_MODELS else "sensevoice"
        self.preset = preset
        self.is_streaming = SHERPA_MODELS[preset]["streaming"] == "1"

        self._recognizer = None
        self._lock = threading.Lock()
        self.last_inference_s: float = 0.0

        # Online streaming worker state
        self._frame_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=250)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def load(self, status_callback: Optional[Callable[[str], None]] = None) -> None:
        import sherpa_onnx

        with self._lock:
            if self._recognizer is not None:
                return

            model_dir = ensure_sherpa_model(self.preset, status_callback=status_callback)
            tokens = str(model_dir / "tokens.txt")
            threads = max(2, min(8, int(self.config.cpu_threads)))

            if self.preset == "sensevoice":
                model_file = _find_onnx(model_dir, "model")
                sv_lang = self.config.language if self.config.language in ("zh", "en", "ja", "ko", "yue") else "auto"
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=model_file,
                    tokens=tokens,
                    num_threads=threads,
                    language=sv_lang,
                    use_itn=True,
                    provider="cpu",
                )
            elif self.preset == "streaming_en":
                hw_list = _parse_hotwords_list(self.config.hotwords)
                hw_file, bpe_vocab = _prepare_bpe_hotwords_files(model_dir, hw_list)
                common_kwargs = dict(
                    tokens=tokens,
                    encoder=_find_onnx(model_dir, "encoder"),
                    decoder=_find_onnx(model_dir, "decoder"),
                    joiner=_find_onnx(model_dir, "joiner"),
                    num_threads=threads,
                    sample_rate=16000,
                    feature_dim=80,
                    enable_endpoint_detection=True,
                    rule1_min_trailing_silence=1.4,
                    rule2_min_trailing_silence=0.75,
                    rule3_min_utterance_length=10.0,
                    decoding_method="modified_beam_search",
                    max_active_paths=4,
                    provider="cpu",
                )
                if hw_file and bpe_vocab:
                    try:
                        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                            **common_kwargs,
                            hotwords_file=hw_file,
                            hotwords_score=2.0,
                            modeling_unit="bpe",
                            bpe_vocab=bpe_vocab,
                        )
                    except Exception as exc:
                        logger.warning("Hotwords init failed (%s); falling back without hotwords.", exc)
                        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**common_kwargs)
                else:
                    self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**common_kwargs)
            elif self.preset == "parakeet_v3":
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    tokens=tokens,
                    encoder=_find_onnx(model_dir, "encoder"),
                    decoder=_find_onnx(model_dir, "decoder"),
                    joiner=_find_onnx(model_dir, "joiner"),
                    num_threads=threads,
                    sample_rate=16000,
                    feature_dim=80,
                    decoding_method="greedy_search",
                    model_type="nemo_transducer",
                    provider="cpu",
                )
            elif self.preset == "zipformer_vi":
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    tokens=tokens,
                    encoder=_find_onnx(model_dir, "encoder"),
                    decoder=_find_onnx(model_dir, "decoder"),
                    joiner=_find_onnx(model_dir, "joiner"),
                    num_threads=threads,
                    sample_rate=16000,
                    feature_dim=80,
                    decoding_method="greedy_search",
                    provider="cpu",
                )
            else:
                raise ValueError(f"Unsupported sherpa preset: {self.preset}")

            if status_callback:
                status_callback(f"Đã sẵn sàng {SHERPA_MODELS[self.preset]['label']}")

    # --- Offline / VAD-segmented mode (SenseVoice, Zipformer VI) ---
    def transcribe_segment(
        self,
        audio: np.ndarray,
        is_final: bool,
        segment_id: int,
        start_ts: float,
        end_ts: float,
    ) -> Optional[TranscriptEvent]:
        if self._recognizer is None or audio.size < 3200:
            return None

        t0 = time.monotonic()
        with self._lock:
            if self._recognizer is None:
                return None
            stream = self._recognizer.create_stream()
            stream.accept_waveform(16000, audio.astype(np.float32, copy=False))
            self._recognizer.decode_stream(stream)
            result = stream.result
            raw_text = str(getattr(result, "text", "")).strip()
            detected_lang = str(getattr(result, "lang", "")).strip().lstrip("<|").rstrip("|>")

        self.last_inference_s = time.monotonic() - t0
        if not raw_text or is_hallucination(raw_text):
            return None

        if not detected_lang:
            if self.preset == "zipformer_vi":
                detected_lang = "vi"
            elif self.config.language not in ("", "auto"):
                detected_lang = self.config.language

        return TranscriptEvent(
            segment_id=segment_id,
            text=raw_text,
            is_final=is_final,
            language=detected_lang,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    # --- True online streaming mode (Streaming Zipformer EN) ---
    def start_stream(
        self,
        on_event: Callable[[TranscriptEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._stop_event.clear()
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break
        self._thread = threading.Thread(
            target=self._online_loop,
            args=(on_event, on_error),
            name="SherpaOnlineLoop",
            daemon=True,
        )
        self._thread.start()

    def push_audio_frame(self, frame_16k: np.ndarray) -> None:
        if self._stop_event.is_set():
            return
        try:
            self._frame_queue.put_nowait(frame_16k)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
                self._frame_queue.put_nowait(frame_16k)
            except queue.Empty:
                pass

    def _online_loop(
        self,
        on_event: Callable[[TranscriptEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        if self._recognizer is None:
            return
        try:
            stream = self._recognizer.create_stream()
            segment_id = 1
            session_start = time.monotonic()
            seg_start = 0.0
            last_text = ""

            while not self._stop_event.is_set():
                try:
                    frame = self._frame_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if frame is None:
                    break

                stream.accept_waveform(16000, frame.astype(np.float32, copy=False))
                while self._recognizer.is_ready(stream):
                    self._recognizer.decode_stream(stream)

                raw_text = self._recognizer.get_result(stream).strip()
                text = normalize_english_asr(
                    raw_text,
                    enable_itn=self.config.enable_itn,
                    hotwords=_parse_hotwords_list(self.config.hotwords),
                )
                now = time.monotonic() - session_start
                is_endpoint = self._recognizer.is_endpoint(stream)

                if text and text != last_text:
                    if not last_text:
                        seg_start = max(0.0, now - 0.3)
                    last_text = text
                    if not is_endpoint:
                        on_event(
                            TranscriptEvent(
                                segment_id=segment_id,
                                text=text,
                                is_final=False,
                                language="en",
                                start_ts=seg_start,
                                end_ts=now,
                            )
                        )

                if is_endpoint:
                    if last_text and not is_hallucination(last_text):
                        on_event(
                            TranscriptEvent(
                                segment_id=segment_id,
                                text=last_text,
                                is_final=True,
                                language="en",
                                start_ts=seg_start,
                                end_ts=now,
                            )
                        )
                        segment_id += 1
                    last_text = ""
                    self._recognizer.reset(stream)
        except Exception as exc:
            if not self._stop_event.is_set():
                logger.exception("Sherpa online streaming error")
                on_error(f"Lỗi Sherpa-ONNX: {exc}")

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._frame_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
