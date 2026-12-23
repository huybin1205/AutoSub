"""Application configuration dataclasses and JSON persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

T = TypeVar("T")

SUPPORTED_SOURCE_LANGUAGES = [
    ("auto", "Tự động phát hiện (Auto)"),
    ("en", "English (Tiếng Anh)"),
    ("ja", "Japanese (Tiếng Nhật)"),
    ("zh", "Chinese (Tiếng Trung)"),
    ("ko", "Korean (Tiếng Hàn)"),
    ("vi", "Vietnamese (Tiếng Việt)"),
    ("fr", "French (Tiếng Pháp)"),
    ("de", "German (Tiếng Đức)"),
    ("es", "Spanish (Tiếng Tây Ban Nha)"),
    ("ru", "Russian (Tiếng Nga)"),
    ("th", "Thai (Tiếng Thái)"),
]

SUPPORTED_TARGET_LANGUAGES = [
    ("vi", "Tiếng Việt (Vietnamese)"),
    ("en", "English (Tiếng Anh)"),
    ("ja", "日本語 (Japanese)"),
    ("zh-CN", "中文 简体 (Chinese Simplified)"),
    ("ko", "한국어 (Korean)"),
    ("fr", "Français (French)"),
    ("de", "Deutsch (German)"),
    ("es", "Español (Spanish)"),
]


@dataclass
class AudioConfig:
    device_index: Optional[int] = None
    device_name: str = ""
    is_loopback: bool = True
    sample_rate: int = 16000
    chunk_ms: int = 32
    vad_threshold: float = 0.45
    silence_duration_ms: int = 350
    max_speech_duration_s: float = 3.8


@dataclass
class STTConfig:
    engine: str = "sherpa"  # "sherpa" | "local" | "deepgram" | "groq"
    sherpa_model: str = "sensevoice"  # "sensevoice" | "streaming_en" | "zipformer_vi"
    local_model: str = "base"  # "tiny" | "base" | "small" | "medium" | "large-v3-turbo"
    cpu_threads: int = 8
    language: str = "auto"
    interim_interval_s: float = 0.55
    enable_itn: bool = True
    hotwords: str = ""
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-2"
    groq_api_key: str = ""
    groq_model: str = "whisper-large-v3-turbo"


@dataclass
class TranslationConfig:
    enabled: bool = True
    provider: str = "google_free"  # "google_free" | "gemini" | "openai" | "deepl"
    target_language: str = "vi"
    translate_interim: bool = True
    interim_throttle_s: float = 0.6
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    deepl_api_key: str = ""


@dataclass
class OverlayConfig:
    display_mode: str = "bilingual"  # "bilingual" | "translated_only" | "original_only"
    font_family: str = "Segoe UI"
    original_font_size: int = 14
    translated_font_size: int = 20
    original_color: str = "#CBD5E1"
    translated_color: str = "#FFFFFF"
    interim_color: str = "#94A3B8"
    bg_color: str = "#0F172A"
    bg_opacity: float = 0.72
    max_lines: int = 2
    auto_hide_seconds: float = 8.0
    click_through: bool = False
    x: Optional[int] = None
    y: Optional[int] = None
    width: int = 860
    height: int = 135


@dataclass
class HotkeyConfig:
    toggle_listen: str = "Ctrl+Alt+S"
    toggle_visibility: str = "Ctrl+Alt+H"
    toggle_lock: str = "Ctrl+Alt+L"
    toggle_translation: str = "Ctrl+Alt+T"


@dataclass
class TTSConfig:
    enabled: bool = False
    voice: str = "google:vi"
    rate_percent: int = 15
    volume: float = 1.0
    output_device_index: Optional[int] = None
    output_device_name: str = ""
    auto_duck: bool = True
    duck_volume: float = 0.25  # Lower other apps to 25% while speaking
    echo_guard: bool = True  # Pause capture while speaking if sharing same speaker


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)


def _from_dict(cls: Type[T], data: Any) -> T:
    if not isinstance(data, dict):
        return cls()
    valid_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in data.items() if k in valid_names}
    return cls(**filtered)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load AppConfig from JSON file, falling back to defaults on missing/corrupt files."""
    if not path.exists():
        return AppConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig()
        return AppConfig(
            audio=_from_dict(AudioConfig, raw.get("audio")),
            stt=_from_dict(STTConfig, raw.get("stt")),
            translation=_from_dict(TranslationConfig, raw.get("translation")),
            tts=_from_dict(TTSConfig, raw.get("tts")),
            overlay=_from_dict(OverlayConfig, raw.get("overlay")),
            hotkeys=_from_dict(HotkeyConfig, raw.get("hotkeys")),
        )
    except Exception as exc:
        logger.warning("Failed to load config from %s: %s. Using defaults.", path, exc)
        return AppConfig()


def save_config(config: AppConfig, path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Persist AppConfig to JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)
