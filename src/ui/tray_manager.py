"""Windows System Tray icon and quick-control menu."""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def _create_tray_icon(active: bool = False) -> QIcon:
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    bg = QColor("#22C55E") if active else QColor("#3B82F6")
    painter.setBrush(bg)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)

    painter.setPen(QColor("#FFFFFF"))
    font = QFont("Segoe UI", 22, QFont.Weight.Bold)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "CC")
    painter.end()
    return QIcon(pixmap)


class TrayManager(QObject):
    toggle_listen_requested = Signal()
    toggle_visibility_requested = Signal()
    toggle_lock_requested = Signal()
    toggle_translation_requested = Signal()
    open_history_requested = Signal()
    open_settings_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._icon_idle = _create_tray_icon(active=False)
        self._icon_active = _create_tray_icon(active=True)

        self._tray = QSystemTrayIcon(self._icon_idle, self)
        self._tray.setToolTip("AutoSub — Phụ đề & Dịch Real-time")

        self._menu = QMenu()
        self._act_listen = QAction("▶ Bắt đầu nghe (Ctrl+Alt+S)", self._menu)
        self._act_listen.triggered.connect(self.toggle_listen_requested.emit)
        self._menu.addAction(self._act_listen)

        self._act_vis = QAction("👁 Ẩn / Hiện phụ đề (Ctrl+Alt+H)", self._menu)
        self._act_vis.triggered.connect(self.toggle_visibility_requested.emit)
        self._menu.addAction(self._act_vis)

        self._act_lock = QAction("🔓 Khóa bấm xuyên qua (Ctrl+Alt+L)", self._menu)
        self._act_lock.setCheckable(True)
        self._act_lock.triggered.connect(self.toggle_lock_requested.emit)
        self._menu.addAction(self._act_lock)

        self._act_trans = QAction("🌐 Bật dịch tự động (Ctrl+Alt+T)", self._menu)
        self._act_trans.setCheckable(True)
        self._act_trans.setChecked(True)
        self._act_trans.triggered.connect(self.toggle_translation_requested.emit)
        self._menu.addAction(self._act_trans)

        self._menu.addSeparator()

        act_history = QAction("📜 Lịch sử & Xuất phụ đề...", self._menu)
        act_history.triggered.connect(self.open_history_requested.emit)
        self._menu.addAction(act_history)

        act_settings = QAction("⚙ Cài đặt...", self._menu)
        act_settings.triggered.connect(self.open_settings_requested.emit)
        self._menu.addAction(act_settings)

        self._menu.addSeparator()

        act_quit = QAction("✕ Thoát AutoSub", self._menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(act_quit)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)

    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    def set_running(self, running: bool) -> None:
        self._tray.setIcon(self._icon_active if running else self._icon_idle)
        self._act_listen.setText(
            "⏹ Dừng nghe (Ctrl+Alt+S)" if running else "▶ Bắt đầu nghe (Ctrl+Alt+S)"
        )

    def set_locked(self, locked: bool) -> None:
        self._act_lock.setChecked(locked)
        self._act_lock.setText(
            "🔒 Mở khóa bấm xuyên qua (Ctrl+Alt+L)"
            if locked
            else "🔓 Khóa bấm xuyên qua (Ctrl+Alt+L)"
        )

    def set_translation_enabled(self, enabled: bool) -> None:
        self._act_trans.setChecked(enabled)

    def notify(self, title: str, message: str) -> None:
        if self._tray.isVisible():
            self._tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 3000)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.toggle_visibility_requested.emit()
