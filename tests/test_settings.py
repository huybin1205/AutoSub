from pathlib import Path

from src.config import AppConfig, load_config, save_config


def test_load_missing_returns_defaults(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "nonexistent.json")
    assert cfg.stt.engine == "sherpa"
    assert cfg.stt.sherpa_model == "sensevoice"
    assert cfg.stt.local_model == "base"
    assert cfg.translation.provider == "google_free"
    assert cfg.translation.target_language == "vi"
    assert cfg.overlay.display_mode == "bilingual"


def test_save_and_reload_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.stt.engine = "deepgram"
    cfg.stt.local_model = "small"
    cfg.translation.target_language = "en"
    cfg.overlay.bg_opacity = 0.55
    cfg.overlay.click_through = True
    save_config(cfg, path)

    loaded = load_config(path)
    assert loaded.stt.engine == "deepgram"
    assert loaded.stt.local_model == "small"
    assert loaded.translation.target_language == "en"
    assert loaded.overlay.bg_opacity == 0.55
    assert loaded.overlay.click_through is True


def test_corrupt_json_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.json"
    path.write_text("{not valid json", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.stt.engine == "sherpa"
