"""Crisp vector QIcon generator (zero external assets, HiDPI-sharp, no OS emojis)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def make_icon(name: str, color: str = "#E2E8F0", size: int = 16) -> QIcon:
    """Draw a crisp 2x-supersampled vector icon for modern dark UI controls."""
    scale = 2
    px = size * scale
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(1.75 * scale)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)

    def s(v: float) -> float:
        return v * (px / 16.0)

    if name == "play":
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        path = QPainterPath()
        path.moveTo(s(4.5), s(3.0))
        path.lineTo(s(13.0), s(8.0))
        path.lineTo(s(4.5), s(13.0))
        path.closeSubpath()
        p.drawPath(path)

    elif name == "stop":
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(s(3.8), s(3.8), s(8.4), s(8.4)), s(2.0), s(2.0))

    elif name in ("volume_on", "volume_off"):
        path = QPainterPath()
        path.moveTo(s(2.5), s(6.2))
        path.lineTo(s(5.5), s(6.2))
        path.lineTo(s(8.8), s(3.4))
        path.lineTo(s(8.8), s(12.6))
        path.lineTo(s(5.5), s(9.8))
        path.lineTo(s(2.5), s(9.8))
        path.closeSubpath()
        p.drawPath(path)
        if name == "volume_on":
            p.drawArc(QRectF(s(9.0), s(5.4), s(3.4), s(5.2)), -50 * 16, 100 * 16)
            p.drawArc(QRectF(s(9.6), s(3.6), s(5.0), s(8.8)), -55 * 16, 110 * 16)
        else:
            p.drawLine(QPointF(s(11.0), s(6.0)), QPointF(s(14.2), s(10.0)))
            p.drawLine(QPointF(s(14.2), s(6.0)), QPointF(s(11.0), s(10.0)))

    elif name == "clear":
        p.drawLine(QPointF(s(3.0), s(4.5)), QPointF(s(13.0), s(4.5)))
        p.drawLine(QPointF(s(6.2), s(2.6)), QPointF(s(9.8), s(2.6)))
        p.drawRoundedRect(QRectF(s(4.2), s(4.5), s(7.6), s(8.8)), s(1.5), s(1.5))
        p.drawLine(QPointF(s(6.7), s(7.0)), QPointF(s(6.7), s(11.0)))
        p.drawLine(QPointF(s(9.3), s(7.0)), QPointF(s(9.3), s(11.0)))

    elif name in ("lock", "unlock"):
        p.drawRoundedRect(QRectF(s(3.5), s(7.2), s(9.0), s(6.4)), s(1.8), s(1.8))
        if name == "lock":
            p.drawArc(QRectF(s(5.2), s(2.6), s(5.6), s(6.5)), 0, 180 * 16)
            p.drawLine(QPointF(s(5.2), s(5.8)), QPointF(s(5.2), s(7.2)))
            p.drawLine(QPointF(s(10.8), s(5.8)), QPointF(s(10.8), s(7.2)))
        else:
            p.drawArc(QRectF(s(5.2), s(2.6), s(5.6), s(6.5)), 25 * 16, 155 * 16)
            p.drawLine(QPointF(s(5.2), s(5.8)), QPointF(s(5.2), s(7.2)))

    elif name == "history":
        p.drawArc(QRectF(s(2.6), s(2.6), s(10.8), s(10.8)), -45 * 16, 300 * 16)
        p.drawLine(QPointF(s(8.0), s(5.0)), QPointF(s(8.0), s(8.2)))
        p.drawLine(QPointF(s(8.0), s(8.2)), QPointF(s(10.4), s(9.6)))

    elif name == "settings":
        # Modern sliders icon (cleaner than complex gear at 14px)
        p.drawLine(QPointF(s(2.5), s(4.5)), QPointF(s(13.5), s(4.5)))
        p.drawLine(QPointF(s(2.5), s(8.0)), QPointF(s(13.5), s(8.0)))
        p.drawLine(QPointF(s(2.5), s(11.5)), QPointF(s(13.5), s(11.5)))
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(s(5.5), s(4.5)), s(1.5), s(1.5))
        p.drawEllipse(QPointF(s(10.5), s(8.0)), s(1.5), s(1.5))
        p.drawEllipse(QPointF(s(6.5), s(11.5)), s(1.5), s(1.5))

    elif name == "close":
        p.drawLine(QPointF(s(4.2), s(4.2)), QPointF(s(11.8), s(11.8)))
        p.drawLine(QPointF(s(11.8), s(4.2)), QPointF(s(4.2), s(11.8)))

    p.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm)
