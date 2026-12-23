"""AutoSub application entry point."""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
from pathlib import Path

# Under pythonw.exe (no console), sys.stdout and sys.stderr are None, which can
# break tqdm/huggingface_hub/logging. Redirect them to autosub.log safely.
_LOG_PATH = Path(__file__).resolve().parent / "autosub.log"
_log_file = None
if sys.stdout is None or sys.stderr is None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    _log_file = open(_LOG_PATH, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_file
    if sys.stderr is None:
        sys.stderr = _log_file

try:
    faulthandler.enable(_log_file if _log_file is not None else sys.stderr)
except Exception:
    pass

from PySide6.QtWidgets import QApplication

from src.config import AppConfig, load_config, save_config
from src.core.pipeline import AutoSubPipeline
from src.ui import (
    GlobalHotkeyManager,
    HistoryWindow,
    OverlayWindow,
    SettingsDialog,
    TrayManager,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(_LOG_PATH, encoding="utf-8"),
    ],
)
logger = logging.getLogger("AutoSub")


class AutoSubApp:
    """Wires together OverlayWindow, TrayManager, GlobalHotkeyManager, and AutoSubPipeline."""

    def __init__(self, qt_app: QApplication) -> None:
        self.qt_app = qt_app
        self.config: AppConfig = load_config()

        self.pipeline = AutoSubPipeline(self.config)
        self.overlay = OverlayWindow(self.config.overlay)
        self.history_win = HistoryWindow()
        self.tray = TrayManager()
        self.hotkeys = GlobalHotkeyManager(qt_app)

        self._connect_signals()
        self._register_hotkeys()

        self.tray.set_locked(self.config.overlay.click_through)
        self.tray.set_translation_enabled(self.config.translation.enabled)
        self.overlay.set_tts_state(self.config.tts.enabled)
        self.tray.show()
        self.overlay.show()

    def _connect_signals(self) -> None:
        # Pipeline -> UI
        self.pipeline.subtitle_updated.connect(self.overlay.update_subtitle)
        self.pipeline.status_changed.connect(self.overlay.set_status)
        self.pipeline.running_changed.connect(self._on_running_changed)
        self.pipeline.audio_level_changed.connect(self.overlay.set_audio_level)
        self.pipeline.history_added.connect(self.history_win.append_record)
        self.pipeline.error_occurred.connect(self._on_error)

        # Overlay -> App
        self.overlay.toggle_listen_requested.connect(self.toggle_listen)
        self.overlay.toggle_tts_requested.connect(self.toggle_tts)
        self.overlay.toggle_lock_requested.connect(self.toggle_lock)
        self.overlay.open_settings_requested.connect(self.open_settings)
        self.overlay.open_history_requested.connect(self.open_history)
        self.overlay.hide_requested.connect(self.toggle_visibility)
        self.overlay.geometry_changed.connect(self._on_overlay_geometry_changed)

        # History -> Pipeline
        self.history_win.clear_requested.connect(self.pipeline.clear_history)

        # Tray -> App
        self.tray.toggle_listen_requested.connect(self.toggle_listen)
        self.tray.toggle_visibility_requested.connect(self.toggle_visibility)
        self.tray.toggle_lock_requested.connect(self.toggle_lock)
        self.tray.toggle_translation_requested.connect(self.toggle_translation)
        self.tray.open_history_requested.connect(self.open_history)
        self.tray.open_settings_requested.connect(self.open_settings)
        self.tray.quit_requested.connect(self.quit)

    def _register_hotkeys(self) -> None:
        self.hotkeys.unregister_all()
        self.hotkeys.register(self.config.hotkeys.toggle_listen, self.toggle_listen)
        self.hotkeys.register(self.config.hotkeys.toggle_visibility, self.toggle_visibility)
        self.hotkeys.register(self.config.hotkeys.toggle_lock, self.toggle_lock)
        self.hotkeys.register(self.config.hotkeys.toggle_translation, self.toggle_translation)

    def toggle_listen(self) -> None:
        if self.pipeline.is_running:
            self.pipeline.stop()
        else:
            if not self.overlay.isVisible():
                self.overlay.show()
            self.pipeline.start()

    def toggle_visibility(self) -> None:
        if self.overlay.isVisible():
            self.overlay.hide()
        else:
            self.overlay.show()
            self.overlay.raise_()

    def toggle_lock(self) -> None:
        locked = not self.overlay.is_click_through
        self.overlay.set_click_through(locked)
        self.tray.set_locked(locked)
        self.config.overlay.click_through = locked
        save_config(self.config)
        self.tray.notify(
            "AutoSub",
            "Đã khóa bấm xuyên qua (nhấn Ctrl+Alt+L để mở khóa)"
            if locked
            else "Đã mở khóa khung phụ đề — bạn có thể kéo thả vị trí",
        )

    def toggle_tts(self) -> None:
        enabled = not self.config.tts.enabled
        self.config.tts.enabled = enabled
        self.overlay.set_tts_state(enabled)
        save_config(self.config)
        self.pipeline.set_tts_enabled(enabled)
        self.overlay.set_status(
            "Đã bật đọc thuyết minh real-time (TTS)" if enabled else "Đã tắt đọc thuyết minh"
        )

    def toggle_translation(self) -> None:
        self.config.translation.enabled = not self.config.translation.enabled
        self.tray.set_translation_enabled(self.config.translation.enabled)
        save_config(self.config)
        self.pipeline.update_config(self.config)
        self.overlay.set_status(
            "Đã bật dịch tự động" if self.config.translation.enabled else "Đã tắt dịch tự động"
        )

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.config, parent=self.overlay)
        dlg.raise_()
        dlg.activateWindow()
        if dlg.exec():
            self.config = dlg.get_config()
            save_config(self.config)
            self.overlay.apply_config(self.config.overlay)
            self.overlay.set_tts_state(self.config.tts.enabled)
            self.tray.set_locked(self.config.overlay.click_through)
            self.tray.set_translation_enabled(self.config.translation.enabled)
            self._register_hotkeys()
            self.pipeline.update_config(self.config)

    def open_history(self) -> None:
        self.history_win.set_records(self.pipeline.get_history())
        self.history_win.show()
        self.history_win.raise_()
        self.history_win.activateWindow()

    def _on_running_changed(self, running: bool) -> None:
        self.overlay.set_running_state(running)
        self.tray.set_running(running)

    def _on_overlay_geometry_changed(self, x: int, y: int, w: int, h: int) -> None:
        self.config.overlay.x = x
        self.config.overlay.y = y
        self.config.overlay.width = w
        self.config.overlay.height = h
        save_config(self.config)

    def _on_error(self, msg: str) -> None:
        logger.error("Pipeline error: %s", msg)
        self.overlay.set_status(f"Lỗi: {msg[:70]}")
        self.tray.notify("Lỗi AutoSub", msg)

    def quit(self) -> None:
        g = self.overlay.geometry()
        self.config.overlay.x = g.x()
        self.config.overlay.y = g.y()
        self.config.overlay.width = g.width()
        self.config.overlay.height = g.height()
        self.hotkeys.cleanup()
        self.pipeline.stop()
        save_config(self.config)
        self.tray.hide()
        self.qt_app.quit()


def main() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("AutoSub")

    controller = AutoSubApp(app)
    app.aboutToQuit.connect(controller.hotkeys.cleanup)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
