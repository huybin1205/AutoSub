"""Windows WASAPI Loopback & Microphone device discovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    is_loopback: bool
    is_default: bool
    sample_rate: int
    channels: int

    @property
    def display_name(self) -> str:
        prefix = "[Loa hệ thống]" if self.is_loopback else "[Micro]"
        default_tag = " (Mặc định)" if self.is_default else ""
        return f"{prefix} {self.name}{default_tag}"


def get_default_loopback_device(pa) -> Optional[dict]:
    """Return the default Windows WASAPI loopback device info dict."""
    try:
        return pa.get_default_wasapi_loopback()
    except Exception as exc:
        logger.warning("get_default_wasapi_loopback failed: %s", exc)
        try:
            for dev in pa.get_loopback_device_info_generator():
                return dev
        except Exception:
            pass
    return None


def list_audio_devices() -> List[AudioDeviceInfo]:
    """List available Windows WASAPI loopback devices and microphones."""
    import pyaudiowpatch as pyaudio

    devices: List[AudioDeviceInfo] = []
    pa = pyaudio.PyAudio()
    try:
        default_loopback_idx: Optional[int] = None
        default_loopback = get_default_loopback_device(pa)
        if default_loopback is not None:
            default_loopback_idx = int(default_loopback["index"])

        default_mic_idx: Optional[int] = None
        try:
            default_in = pa.get_default_input_device_info()
            default_mic_idx = int(default_in["index"])
        except Exception:
            pass

        # 1. WASAPI Loopback devices (system output audio)
        seen_indices = set()
        try:
            for dev in pa.get_loopback_device_info_generator():
                idx = int(dev["index"])
                seen_indices.add(idx)
                devices.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=str(dev["name"]),
                        is_loopback=True,
                        is_default=(idx == default_loopback_idx),
                        sample_rate=int(dev["defaultSampleRate"]),
                        channels=max(1, int(dev["maxInputChannels"])),
                    )
                )
        except Exception as exc:
            logger.warning("Failed enumerating WASAPI loopback devices: %s", exc)

        # 2. Microphones (WASAPI preferred, fallback to default host API)
        wasapi_host_idx: Optional[int] = None
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_host_idx = int(wasapi_info["index"])
        except Exception:
            pass

        for i in range(pa.get_device_count()):
            if i in seen_indices:
                continue
            try:
                dev = pa.get_device_info_by_index(i)
            except Exception:
                continue
            if dev.get("isLoopbackDevice", False):
                continue
            if int(dev.get("maxInputChannels", 0)) <= 0:
                continue
            if wasapi_host_idx is not None and int(dev.get("hostApi", -1)) != wasapi_host_idx:
                continue
            devices.append(
                AudioDeviceInfo(
                    index=i,
                    name=str(dev["name"]),
                    is_loopback=False,
                    is_default=(i == default_mic_idx),
                    sample_rate=int(dev["defaultSampleRate"]),
                    channels=max(1, int(dev["maxInputChannels"])),
                )
            )
    finally:
        pa.terminate()

    # Sort: default loopback first, then other loopbacks, then default mic, then other mics
    devices.sort(key=lambda d: (not d.is_loopback, not d.is_default, d.name.lower()))
    return devices
