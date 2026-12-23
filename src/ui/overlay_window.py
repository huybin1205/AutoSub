"""Modern dark-glass, frameless, always-on-top bilingual subtitle overlay with click-through."""

from __future__ import annotations

import ctypes
import html
import sys
from collections import OrderedDict
from typing import Optional

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)

from src.config import OverlayConfig
from src.core.pipeline import SubtitlePayload
from .icons import make_icon

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


class _AudioWaveWidget(QWidget):
    """Minimal 5-bar real-time audio level equalizer."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(22, 16)
        self._active = False
        self._level = 0.0
        self._bars = [0.22, 0.35, 0.28, 0.40, 0.25]

    def set_active(self, active: bool) -> None:
        self._active = active
        if not active:
            self._level = 0.0
            self._bars = [0.20, 0.20, 0.20, 0.20, 0.20]
        self.update()

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))
        if self._active:
            weights = (0.55, 0.90, 1.0, 0.80, 0.50)
            self._bars = [
                max(0.18, min(1.0, self._bars[i] * 0.45 + self._level * weights[i] * 0.85))
                for i in range(5)
            ]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor("#34D399") if (self._active and self._level > 0.06) else (
            QColor("#10B981") if self._active else QColor("#475569")
        )
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)

        bar_w = 2.6
        gap = 2.0
        total_w = 5 * bar_w + 4 * gap
        x0 = (self.width() - total_w) / 2.0
        max_h = self.height() - 2.0
        for i, h_ratio in enumerate(self._bars):
            bh = max(3.0, max_h * h_ratio)
            y = (self.height() - bh) / 2.0
            p.drawRoundedRect(QRectF(x0 + i * (bar_w + gap), y, bar_w, bh), 1.3, 1.3)


class OverlayWindow(QWidget):
    """Floating dark-glass subtitle bar with vector controls, live wave, and Win32 click-through."""

    toggle_listen_requested = Signal()
    toggle_tts_requested = Signal()
    open_settings_requested = Signal()
    open_history_requested = Signal()
    toggle_lock_requested = Signal()
    hide_requested = Signal()
    geometry_changed = Signal(int, int, int, int)

    def __init__(self, config: OverlayConfig) -> None:
        super().__init__()
        self._cfg = config
        self._is_running = False
        self._tts_enabled = False
        self._click_through = False
        self._hovered = False
        self._drag_offset: Optional[QPoint] = None
        self._segments: OrderedDict[int, SubtitlePayload] = OrderedDict()
        self._status_text = "Sẵn sàng"
        self._is_auto_hidden_text = False

        self._setup_window_flags()
        self._build_ui()
        self._setup_timers()
        self.apply_config(config)

    def _setup_window_flags(self) -> None:
        self.setWindowTitle("AutoSub Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(460, 108)
        self.setMouseTracking(True)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 10)
        root.setSpacing(6)

        # --- Sleek Top Header Bar ---
        self._toolbar = QWidget(self)
        tb_layout = QHBoxLayout(self._toolbar)
        tb_layout.setContentsMargins(2, 0, 2, 0)
        tb_layout.setSpacing(6)

        self._wave = _AudioWaveWidget(self._toolbar)
        tb_layout.addWidget(self._wave)

        self._status_label = QLabel(self._status_text, self._toolbar)
        self._status_label.setStyleSheet(
            "color: #94A3B8; font-size: 11.5px; font-weight: 500; letter-spacing: 0.2px;"
        )
        tb_layout.addWidget(self._status_label, 1)

        icon_btn_style = (
            "QPushButton {"
            "  background: rgba(255, 255, 255, 0.05);"
            "  color: #CBD5E1;"
            "  border: 1px solid rgba(255, 255, 255, 0.07);"
            "  border-radius: 8px;"
            "  padding: 4px;"
            "  min-width: 26px; min-height: 24px;"
            "}"
            "QPushButton:hover {"
            "  background: rgba(255, 255, 255, 0.14);"
            "  border-color: rgba(255, 255, 255, 0.18);"
            "}"
            "QPushButton:pressed { background: rgba(255, 255, 255, 0.20); }"
        )

        # Primary Start / Stop CTA pill
        self._btn_toggle = QPushButton(" Bắt đầu", self._toolbar)
        self._btn_toggle.setIconSize(QSize(13, 13))
        self._btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_toggle.clicked.connect(self.toggle_listen_requested.emit)
        tb_layout.addWidget(self._btn_toggle)

        # TTS Voiceover pill
        self._btn_tts = QPushButton(" Đọc", self._toolbar)
        self._btn_tts.setIconSize(QSize(14, 14))
        self._btn_tts.setToolTip("Bật / Tắt đọc thuyết minh real-time (TTS)")
        self._btn_tts.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_tts.clicked.connect(self.toggle_tts_requested.emit)
        tb_layout.addWidget(self._btn_tts)

        # Compact icon-only ghost actions
        self._btn_clear = QPushButton(self._toolbar)
        self._btn_clear.setIcon(make_icon("clear", "#CBD5E1", 14))
        self._btn_clear.setIconSize(QSize(14, 14))
        self._btn_clear.setToolTip("Xóa phụ đề đang hiển thị")
        self._btn_clear.setStyleSheet(icon_btn_style)
        self._btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear.clicked.connect(self.clear_subtitles)
        tb_layout.addWidget(self._btn_clear)

        self._btn_lock = QPushButton(self._toolbar)
        self._btn_lock.setIcon(make_icon("unlock", "#CBD5E1", 14))
        self._btn_lock.setIconSize(QSize(14, 14))
        self._btn_lock.setToolTip("Khóa bấm xuyên qua (Ctrl+Alt+L)")
        self._btn_lock.setStyleSheet(icon_btn_style)
        self._btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_lock.clicked.connect(self.toggle_lock_requested.emit)
        tb_layout.addWidget(self._btn_lock)

        self._btn_history = QPushButton(self._toolbar)
        self._btn_history.setIcon(make_icon("history", "#CBD5E1", 14))
        self._btn_history.setIconSize(QSize(14, 14))
        self._btn_history.setToolTip("Lịch sử hội thoại & Xuất .SRT/.TXT")
        self._btn_history.setStyleSheet(icon_btn_style)
        self._btn_history.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_history.clicked.connect(self.open_history_requested.emit)
        tb_layout.addWidget(self._btn_history)

        self._btn_settings = QPushButton(self._toolbar)
        self._btn_settings.setIcon(make_icon("settings", "#CBD5E1", 14))
        self._btn_settings.setIconSize(QSize(14, 14))
        self._btn_settings.setToolTip("Cài đặt AutoSub")
        self._btn_settings.setStyleSheet(icon_btn_style)
        self._btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_settings.clicked.connect(self.open_settings_requested.emit)
        tb_layout.addWidget(self._btn_settings)

        self._btn_hide = QPushButton(self._toolbar)
        self._btn_hide.setIcon(make_icon("close", "#94A3B8", 13))
        self._btn_hide.setIconSize(QSize(13, 13))
        self._btn_hide.setToolTip("Ẩn khung phụ đề (Ctrl+Alt+H)")
        self._btn_hide.setStyleSheet(
            icon_btn_style
            + "QPushButton:hover { background: rgba(239, 68, 68, 0.25); border-color: rgba(248, 113, 113, 0.45); }"
        )
        self._btn_hide.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_hide.clicked.connect(self.hide_requested.emit)
        tb_layout.addWidget(self._btn_hide)

        root.addWidget(self._toolbar)

        # Subtle hairline divider
        self._divider = QFrame(self)
        self._divider.setFixedHeight(1)
        self._divider.setStyleSheet("background: rgba(255, 255, 255, 0.06); border: none;")
        root.addWidget(self._divider)

        # --- Subtitle Stage ---
        self._subtitle_label = QLabel(self)
        self._subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._subtitle_label.setWordWrap(True)
        self._subtitle_label.setTextFormat(Qt.TextFormat.RichText)
        self._subtitle_label.setContentsMargins(10, 6, 10, 4)

        shadow = QGraphicsDropShadowEffect(self._subtitle_label)
        shadow.setBlurRadius(8)
        shadow.setOffset(0, 1)
        shadow.setColor(QColor(0, 0, 0, 210))
        self._subtitle_label.setGraphicsEffect(shadow)
        root.addWidget(self._subtitle_label, 1)

        # Minimal bottom-right resize grip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch(1)
        self._size_grip = QSizeGrip(self)
        self._size_grip.setFixedSize(12, 12)
        self._size_grip.setStyleSheet("background: transparent;")
        grip_row.addWidget(self._size_grip)
        root.addLayout(grip_row)

        self.set_running_state(False)
        self.set_tts_state(False)

    def _setup_timers(self) -> None:
        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self._on_auto_hide_timeout)

    def apply_config(self, config: OverlayConfig) -> None:
        self._cfg = config
        self.resize(max(460, config.width), max(108, config.height))
        if config.x is not None and config.y is not None:
            self.move(config.x, config.y)
        else:
            self._position_bottom_center()

        font = QFont(config.font_family or "Segoe UI")
        self._subtitle_label.setFont(font)
        self.set_click_through(config.click_through)
        self._render_subtitles()
        self.update()

    def _position_bottom_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 48
        self.move(x, y)

    def set_click_through(self, enabled: bool) -> None:
        self._click_through = enabled
        self._toolbar.setVisible(not enabled)
        self._divider.setVisible(not enabled)
        self._size_grip.setVisible(not enabled)
        self._btn_lock.setIcon(make_icon("lock" if enabled else "unlock", "#FBBF24" if enabled else "#CBD5E1", 14))

        if sys.platform == "win32":
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if enabled:
                style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                style &= ~WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        self.update()

    @property
    def is_click_through(self) -> bool:
        return self._click_through

    def set_tts_state(self, enabled: bool) -> None:
        self._tts_enabled = enabled
        if enabled:
            self._btn_tts.setText(" Đang đọc")
            self._btn_tts.setIcon(make_icon("volume_on", "#34D399", 14))
            self._btn_tts.setStyleSheet(
                "QPushButton {"
                "  background: rgba(16, 185, 129, 0.16); color: #6EE7B7;"
                "  border: 1px solid rgba(52, 211, 153, 0.35); border-radius: 8px;"
                "  padding: 4px 10px; font-size: 11.5px; font-weight: 600;"
                "}"
                "QPushButton:hover { background: rgba(16, 185, 129, 0.28); }"
            )
        else:
            self._btn_tts.setText(" Đọc")
            self._btn_tts.setIcon(make_icon("volume_off", "#94A3B8", 14))
            self._btn_tts.setStyleSheet(
                "QPushButton {"
                "  background: rgba(255, 255, 255, 0.05); color: #CBD5E1;"
                "  border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px;"
                "  padding: 4px 10px; font-size: 11.5px; font-weight: 500;"
                "}"
                "QPushButton:hover { background: rgba(255, 255, 255, 0.14); }"
            )

    def set_running_state(self, running: bool) -> None:
        self._is_running = running
        self._wave.set_active(running)
        if running:
            self._btn_toggle.setText(" Dừng")
            self._btn_toggle.setIcon(make_icon("stop", "#F87171", 12))
            self._btn_toggle.setStyleSheet(
                "QPushButton {"
                "  background: rgba(239, 68, 68, 0.16); color: #FCA5A5;"
                "  border: 1px solid rgba(248, 113, 113, 0.38); border-radius: 8px;"
                "  padding: 4px 11px; font-size: 11.5px; font-weight: 600;"
                "}"
                "QPushButton:hover { background: rgba(239, 68, 68, 0.28); }"
            )
        else:
            self._btn_toggle.setText(" Bắt đầu")
            self._btn_toggle.setIcon(make_icon("play", "#FFFFFF", 12))
            self._btn_toggle.setStyleSheet(
                "QPushButton {"
                "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:1 #2563EB);"
                "  color: #FFFFFF; border: 1px solid rgba(147, 197, 253, 0.35); border-radius: 8px;"
                "  padding: 4px 12px; font-size: 11.5px; font-weight: 600;"
                "}"
                "QPushButton:hover {"
                "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #60A5FA, stop:1 #3B82F6);"
                "}"
            )
        self._render_subtitles()

    def set_status(self, text: str) -> None:
        self._status_text = text
        self._status_label.setText(text)

    def set_audio_level(self, level: float) -> None:
        self._wave.set_level(level)

    def update_subtitle(self, payload: SubtitlePayload) -> None:
        self._is_auto_hidden_text = False
        self._segments[payload.segment_id] = payload
        self._segments.move_to_end(payload.segment_id)

        max_lines = max(1, int(self._cfg.max_lines))
        while len(self._segments) > max_lines:
            self._segments.popitem(last=False)

        self._render_subtitles()
        self.update()

        if self._cfg.auto_hide_seconds > 0:
            self._auto_hide_timer.start(int(self._cfg.auto_hide_seconds * 1000))

    def clear_subtitles(self) -> None:
        self._segments.clear()
        self._render_subtitles()
        self.update()

    def _on_auto_hide_timeout(self) -> None:
        if self._is_running:
            self._is_auto_hidden_text = True
            self._subtitle_label.setText("")
            self.update()

    def _render_subtitles(self) -> None:
        if not self._segments:
            if not self._is_running:
                self._subtitle_label.setText(
                    "<div style='color:#64748B; font-size:13.5px; font-weight:500;'>"
                    "Nhấn <span style='color:#93C5FD;'>Bắt đầu</span> để nhận diện & dịch âm thanh hệ thống"
                    "</div>"
                )
            else:
                self._subtitle_label.setText(
                    "<div style='color:#475569; font-size:13px;'>Đang lắng nghe âm thanh...</div>"
                )
            return

        mode = self._cfg.display_mode
        orig_sz = max(10, int(self._cfg.original_font_size))
        trans_sz = max(12, int(self._cfg.translated_font_size))
        blocks = []

        for seg in self._segments.values():
            orig = html.escape(seg.original_text.strip())
            trans = html.escape(seg.translated_text.strip())
            is_interim = not seg.is_final

            orig_col = "#93C5FD" if is_interim else self._cfg.original_color
            trans_col = "#BAE6FD" if is_interim else self._cfg.translated_color
            live_cursor = " <span style='color:#38BDF8;'>▍</span>" if is_interim else ""

            if mode == "original_only":
                if orig:
                    blocks.append(
                        f"<div style='color:{trans_col}; font-size:{trans_sz}px; font-weight:600; "
                        f"margin-bottom:4px;'>{orig}{live_cursor}</div>"
                    )
            elif mode == "translated_only":
                text = trans or orig
                if text:
                    blocks.append(
                        f"<div style='color:{trans_col}; font-size:{trans_sz}px; font-weight:600; "
                        f"margin-bottom:4px;'>{text}{live_cursor}</div>"
                    )
            else:  # bilingual
                line_html = ""
                if orig:
                    line_html += (
                        f"<div style='color:{orig_col}; font-size:{orig_sz}px; font-weight:400;'>"
                        f"{orig}{live_cursor if not trans else ''}</div>"
                    )
                if trans and trans != orig:
                    line_html += (
                        f"<div style='color:{trans_col}; font-size:{trans_sz}px; font-weight:600; "
                        f"margin-top:2px; margin-bottom:6px;'>{trans}{live_cursor}</div>"
                    )
                if line_html:
                    blocks.append(line_html)

        self._subtitle_label.setText("<div style='line-height:1.32;'>" + "".join(blocks) + "</div>")

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._click_through and self._is_auto_hidden_text:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        base = QColor(self._cfg.bg_color or "#0B1120")
        top_c = base.lighter(115)
        bot_c = base.darker(110)
        opacity = max(0.0, min(1.0, float(self._cfg.bg_opacity)))
        top_c.setAlphaF(opacity)
        bot_c.setAlphaF(opacity)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 16.0, 16.0)

        grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
        grad.setColorAt(0.0, top_c)
        grad.setColorAt(1.0, bot_c)
        painter.fillPath(path, grad)

        if not self._click_through:
            border_alpha = 55 if self._hovered else 28
            pen = QPen(QColor(255, 255, 255, border_alpha))
            pen.setWidthF(1.0)
            painter.setPen(pen)
            painter.drawPath(path)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._click_through and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and not self._click_through:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None:
            self._drag_offset = None
            g = self.geometry()
            self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())
            event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
