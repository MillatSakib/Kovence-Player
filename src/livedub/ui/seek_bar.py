"""Custom seek bar with hover timestamp tooltip and ready-dub region highlight."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QSlider, QToolTip, QWidget


def format_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


class SeekBar(QSlider):
    """Horizontal seek slider with click-to-seek, hover tooltip, and dub-ready highlight."""

    seek_requested = Signal(float)  # seconds

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 1000)
        self.setMouseTracking(True)
        self._duration: float = 0.0
        self._dub_window_start: float = 0.0
        self._dub_ready_until: float = 0.0
        self._dub_active: bool = False
        self._dragging: bool = False

    def set_duration(self, duration: float) -> None:
        self._duration = max(0.0, float(duration))
        self.update()

    def set_position(self, pos: float) -> None:
        if self._dragging or self._duration <= 0.0:
            return
        val = int(max(0.0, min(1.0, pos / self._duration)) * 1000)
        self.blockSignals(True)
        self.setValue(val)
        self.blockSignals(False)

    def set_dub_ready_range(self, active: bool, start_s: float, ready_until_s: float) -> None:
        self._dub_active = active
        self._dub_window_start = start_s
        self._dub_ready_until = ready_until_s
        self.update()

    def _x_to_seconds(self, x: float) -> float:
        w = max(1, self.width())
        ratio = max(0.0, min(1.0, x / w))
        return ratio * self._duration

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self._duration > 0.0:
            self._dragging = True
            sec = self._x_to_seconds(ev.position().x())
            self.setValue(int((sec / self._duration) * 1000))
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._duration > 0.0:
            sec = self._x_to_seconds(ev.position().x())
            QToolTip.showText(ev.globalPosition().toPoint(), format_time(sec), self)
            if self._dragging:
                self.setValue(int((sec / self._duration) * 1000))
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if self._dragging and ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            if self._duration > 0.0:
                sec = self._x_to_seconds(ev.position().x())
                self.seek_requested.emit(sec)
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def paintEvent(self, ev: QPaintEvent) -> None:
        super().paintEvent(ev)
        if self._dub_active and self._duration > 0.0 and self._dub_ready_until > self._dub_window_start:
            painter = QPainter(self)
            x1 = int((max(0.0, self._dub_window_start) / self._duration) * self.width())
            x2 = int((min(self._duration, self._dub_ready_until) / self._duration) * self.width())
            if x2 > x1:
                y = self.height() // 2 + 5
                painter.fillRect(x1, y, x2 - x1, 3, QColor(52, 211, 153, 210))
            painter.end()
