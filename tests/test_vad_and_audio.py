import numpy as np

from src.audio.capture import resample_to_16k_mono
from src.audio.devices import list_audio_devices
from src.audio.preprocess import HighPassFilter, normalize_speech_audio
from src.audio.vad import VoiceActivityDetector
from src.stt.base import is_hallucination
from src.ui.hotkeys import parse_hotkey


def test_resample_48k_stereo_to_16k_mono() -> None:
    # 0.1s of 48kHz stereo (4800 frames * 2 channels = 9600 samples)
    t = np.linspace(0, 0.1, 4800, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2 * np.pi * 440 * t)
    stereo = np.column_stack([sine, sine]).reshape(-1)

    mono_16k = resample_to_16k_mono(stereo, orig_sr=48000, channels=2, target_sr=16000)
    assert mono_16k.dtype == np.float32
    assert abs(mono_16k.size - 1600) <= 2
    assert float(np.max(np.abs(mono_16k))) <= 1.0


def test_vad_silence_returns_zero_prob() -> None:
    vad = VoiceActivityDetector(sample_rate=16000, threshold=0.45)
    silence = np.zeros(512, dtype=np.float32)
    assert vad.speech_probability(silence) == 0.0
    assert vad.process_frame(silence) is None
    assert not vad.is_speaking


def test_list_windows_audio_devices() -> None:
    devices = list_audio_devices()
    assert isinstance(devices, list)


def test_hallucination_filter() -> None:
    assert is_hallucination("Thank you.") is True
    assert is_hallucination("   ") is True
    assert is_hallucination("[Music]") is True
    assert is_hallucination("...") is True
    assert is_hallucination("Let's start the meeting now.") is False


def test_parse_hotkey() -> None:
    parsed = parse_hotkey("Ctrl+Alt+S")
    assert parsed is not None
    mods, vk = parsed
    assert vk == ord("S")
    assert mods > 0
    assert parse_hotkey("") is None


def test_highpass_filter_attenuates_low_freq_and_keeps_speech() -> None:
    hpf = HighPassFilter(cutoff_hz=80.0, sample_rate=16000)
    t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
    rumble = 0.5 * np.sin(2 * np.pi * 25.0 * t)
    voice = 0.5 * np.sin(2 * np.pi * 500.0 * t)

    out_rumble = hpf.process(rumble)
    hpf.reset()
    out_voice = hpf.process(voice)

    assert float(np.sqrt(np.mean(out_rumble[2000:] ** 2))) < 0.08
    assert float(np.sqrt(np.mean(out_voice[2000:] ** 2))) > 0.30


def test_normalize_speech_audio_boosts_quiet_speech() -> None:
    quiet = np.full(1600, 0.02, dtype=np.float32)
    norm = normalize_speech_audio(quiet, target_rms=0.09, max_gain=4.5)
    assert float(np.sqrt(np.mean(norm * norm))) > 0.07
    assert float(np.max(np.abs(norm))) <= 0.95

