"""Custom cinema seek bar with hover timestamp tooltip, smooth scrubbing, and dub-ready track."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QSlider, QToolTip, QWidget

from .theme import is_dark_theme


def format_time(seconds: float) -> str:
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        return "00:00"
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


class SeekBar(QSlider):
    """Horizontal seek slider with click-to-seek, hover tooltip, and integrated dub-ready track."""

    seek_requested = Signal(float)  # seconds
    _PAD_X = 8.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 1000)
        self.setFixedHeight(22)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._duration: float = 0.0
        self._dub_window_start: float = 0.0
        self._dub_ready_until: float = 0.0
        self._dub_ready_ranges: list[tuple[float, float]] = []
        self._dub_translated_ranges: list[tuple[float, float]] = []
        self._dub_asr_ranges: list[tuple[float, float]] = []
        self._dub_active: bool = False
        self._last_dub_range_key: tuple | None = None
        self._dragging: bool = False
        self._hovered: bool = False
        self._dark_override: bool | None = None

    def set_dark_mode(self, is_dark: bool) -> None:
        self._dark_override = bool(is_dark)
        self.update()

    def set_duration(self, duration: float) -> None:
        self._duration = max(0.0, float(duration))
        self.update()

    def set_position(self, pos: float) -> None:
        if self._dragging or self._duration <= 0.0 or not math.isfinite(float(pos)):
            return
        val = int(max(0.0, min(1.0, float(pos) / self._duration)) * 1000)
        if val == self.value():
            return
        self.blockSignals(True)
        self.setValue(val)
        self.blockSignals(False)
        self.update()

    def set_dub_coverage(
        self,
        active: bool,
        ready_ranges: list[tuple[float, float]],
        translated_ranges: list[tuple[float, float]] | None = None,
        asr_ranges: list[tuple[float, float]] | None = None,
    ) -> None:
        r_clean = tuple(
            (round(max(0.0, float(s)), 2), round(max(0.0, float(e)), 2))
            for s, e in ready_ranges
            if float(e) > max(0.0, float(s))
        )
        t_clean = tuple(
            (round(max(0.0, float(s)), 2), round(max(0.0, float(e)), 2))
            for s, e in (translated_ranges or ())
            if float(e) > max(0.0, float(s))
        )
        a_clean = tuple(
            (round(max(0.0, float(s)), 2), round(max(0.0, float(e)), 2))
            for s, e in (asr_ranges or ())
            if float(e) > max(0.0, float(s))
        )
        key = (bool(active), r_clean, t_clean, a_clean)
        if key == self._last_dub_range_key:
            return
        self._last_dub_range_key = key
        self._dub_active = bool(active)
        self._dub_ready_ranges = list(r_clean)
        self._dub_translated_ranges = list(t_clean)
        self._dub_asr_ranges = list(a_clean)
        self._dub_window_start = r_clean[0][0] if r_clean else 0.0
        self._dub_ready_until = r_clean[-1][1] if r_clean else 0.0
        self.update()

    def set_dub_ready_range(self, active: bool, start_s: float, ready_until_s: float) -> None:
        ranges = [(start_s, ready_until_s)] if ready_until_s > start_s else []
        self.set_dub_coverage(active, ranges, [], [])
        self._dub_window_start = start_s
        self._dub_ready_until = ready_until_s

    def _x_to_seconds(self, x: float) -> float:
        usable = max(1.0, float(self.width()) - 2.0 * self._PAD_X)
        ratio = max(0.0, min(1.0, (x - self._PAD_X) / usable))
        return ratio * self._duration

    def enterEvent(self, ev) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(ev)

    def focusOutEvent(self, ev) -> None:
        if self._dragging:
            self._dragging = False
            self.update()
        super().focusOutEvent(ev)

    def hideEvent(self, ev) -> None:
        if self._dragging:
            self._dragging = False
            self.update()
        super().hideEvent(ev)

    def keyPressEvent(self, ev) -> None:
        prev = self.value()
        super().keyPressEvent(ev)
        if self.isEnabled() and self._duration > 0.0 and self.value() != prev:
            self.seek_requested.emit((float(self.value()) / max(1, self.maximum())) * self._duration)

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if not self.isEnabled():
            return
        if ev.button() == Qt.MouseButton.LeftButton and self._duration > 0.0:
            self._dragging = True
            sec = self._x_to_seconds(ev.position().x())
            self.setValue(int((sec / self._duration) * 1000))
            self.update()
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if not self.isEnabled():
            return
        if self._dragging and not (ev.buttons() & Qt.MouseButton.LeftButton):
            self._dragging = False
            self.update()
        if self._duration > 0.0:
            sec = self._x_to_seconds(ev.position().x())
            QToolTip.showText(ev.globalPosition().toPoint(), format_time(sec), self)
            if self._dragging:
                self.setValue(int((sec / self._duration) * 1000))
                self.update()
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if not self.isEnabled():
            self._dragging = False
            return
        if self._dragging and ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            if self._duration > 0.0:
                sec = self._x_to_seconds(ev.position().x())
                self.seek_requested.emit(sec)
            self.update()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def paintEvent(self, ev: QPaintEvent) -> None:
        dark = self._dark_override if self._dark_override is not None else is_dark_theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        track_left = self._PAD_X
        track_w = max(1.0, w - 2.0 * self._PAD_X)
        active = self._hovered or self._dragging
        track_h = 6.5 if active else 4.5
        track_y = (h - track_h) / 2.0
        radius = track_h / 2.0

        # 1. Track groove
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2c3547") if dark else QColor("#e2e8f0"))
        p.drawRoundedRect(QRectF(track_left, track_y, track_w, track_h), radius, radius)

        # 2. Three-stage dubbing progress:
        #    (a) Whisper STT / ASR done -> off-white (dark mode) / crisp slate-gray (light mode)
        #    (b) Translated (pending TTS) -> off-green
        #    (c) Audio ready -> full vibrant green
        if self._dub_active and self._duration > 0.0:
            def _draw_ranges(ranges: list[tuple[float, float]], color: QColor) -> None:
                if not ranges:
                    return
                p.setBrush(color)
                max_x = track_left + track_w
                for s_t, e_t in ranges:
                    if e_t <= s_t:
                        continue
                    r1 = max(0.0, min(1.0, s_t / self._duration))
                    r2 = max(0.0, min(1.0, e_t / self._duration))
                    x1 = track_left + r1 * track_w
                    x2 = min(max_x, max(x1 + 1.5, track_left + r2 * track_w))
                    if x2 > x1:
                        p.drawRoundedRect(QRectF(x1, track_y, x2 - x1, track_h), radius, radius)

            _draw_ranges(
                self._dub_asr_ranges,
                QColor(235, 238, 242, 165) if dark else QColor(100, 116, 139, 225),
            )
            _draw_ranges(
                self._dub_translated_ranges,
                QColor(134, 239, 172, 115) if dark else QColor(52, 211, 153, 180),
            )
            ready_to_draw = self._dub_ready_ranges
            if not ready_to_draw and self._dub_ready_until > self._dub_window_start:
                ready_to_draw = [(self._dub_window_start, self._dub_ready_until)]
            _draw_ranges(
                ready_to_draw,
                QColor(16, 185, 129, 235) if dark else QColor(5, 150, 105, 245),
            )

        # 3. Played progress bar (unified Kovence orange accent)
        frac = max(0.0, min(1.0, float(self.value()) / max(1, self.maximum())))
        fill_w = frac * track_w
        if fill_w > 0.5:
            grad = QLinearGradient(track_left, 0.0, track_left + fill_w, 0.0)
            grad.setColorAt(0.0, QColor("#ea580c"))
            grad.setColorAt(1.0, QColor("#fb923c") if dark else QColor("#f97316"))
            p.setBrush(grad)
            p.drawRoundedRect(QRectF(track_left, track_y, fill_w, track_h), radius, radius)

        # 4. Circular scrubber knob
        knob_x = track_left + fill_w
        knob_y = h / 2.0
        knob_r = 7.2 if active else 5.4
        if active:
            p.setBrush(QColor(249, 115, 22, 65))
            p.drawEllipse(QRectF(knob_x - (knob_r + 3.5), knob_y - (knob_r + 3.5), (knob_r + 3.5) * 2.0, (knob_r + 3.5) * 2.0))

        p.setPen(QPen(QColor("#f97316") if dark else QColor("#ea580c"), 2.0))
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(knob_x - knob_r, knob_y - knob_r, knob_r * 2.0, knob_r * 2.0))
        p.end()
