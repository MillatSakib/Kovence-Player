"""Professional player control bar with crisp SVG vector icons, seek bar, volume, speed, and dubbing pills."""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..constants import SPEED_PRESETS
from .dub_status_chip import DubStatusChip
from .icons import make_icon
from .seek_bar import SeekBar, format_time
from .theme import PreventInputScrollFilter, is_dark_theme


class ClickableTimeLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(ev)


class VolumeSlider(QSlider):
    """Horizontal volume slider with full-track click-and-drag and crisp vector painting."""

    _PAD_X = 8.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 130)
        self.setValue(80)
        self.setFixedSize(96, 28)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dragging = False
        self._hovered = False
        self._dark_override: bool | None = None

    def set_dark_mode(self, is_dark: bool) -> None:
        self._dark_override = bool(is_dark)
        self.update()

    def _x_to_value(self, x: float) -> int:
        usable = max(1.0, float(self.width()) - 2.0 * self._PAD_X)
        ratio = max(0.0, min(1.0, (x - self._PAD_X) / usable))
        return int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))

    def _apply_pos(self, ev: QMouseEvent) -> None:
        val = self._x_to_value(ev.position().x())
        if val != self.value():
            self.setValue(val)
        self.update()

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
            self.setSliderDown(False)
            self.update()
        super().focusOutEvent(ev)

    def hideEvent(self, ev) -> None:
        if self._dragging:
            self._dragging = False
            self.setSliderDown(False)
            self.update()
        super().hideEvent(ev)

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if not self.isEnabled():
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.setSliderDown(True)
            self._apply_pos(ev)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if not self.isEnabled():
            return
        if self._dragging:
            if not (ev.buttons() & Qt.MouseButton.LeftButton):
                self._dragging = False
                self.setSliderDown(False)
                self.update()
                return
            self._apply_pos(ev)
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if not self.isEnabled():
            self._dragging = False
            self.setSliderDown(False)
            return
        if self._dragging and ev.button() == Qt.MouseButton.LeftButton:
            self._apply_pos(ev)
            self._dragging = False
            self.setSliderDown(False)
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
        track_h = 5.5 if active else 4.5
        track_y = (h - track_h) / 2.0
        radius = track_h / 2.0

        # Track groove
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2c3547") if dark else QColor("#cbd5e1"))
        p.drawRoundedRect(QRectF(track_left, track_y, track_w, track_h), radius, radius)

        # Active fill
        enabled = self.isEnabled()
        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, float(self.value() - self.minimum()) / float(span)))
        fill_w = frac * track_w
        if fill_w > 0.5:
            if enabled:
                grad = QLinearGradient(track_left, 0.0, track_left + fill_w, 0.0)
                grad.setColorAt(0.0, QColor("#ea580c"))
                grad.setColorAt(1.0, QColor("#fb923c") if dark else QColor("#f97316"))
                p.setBrush(grad)
            else:
                p.setBrush(QColor("#64748b") if dark else QColor("#94a3b8"))
            p.drawRoundedRect(QRectF(track_left, track_y, fill_w, track_h), radius, radius)

        # Circular knob
        knob_x = track_left + fill_w
        knob_y = h / 2.0
        knob_r = 6.8 if (active and enabled) else 5.6
        if active and enabled:
            p.setBrush(QColor(249, 115, 22, 65))
            halo_r = knob_r + 3.2
            p.drawEllipse(QRectF(knob_x - halo_r, knob_y - halo_r, halo_r * 2.0, halo_r * 2.0))

        ring_col = (
            (QColor("#f97316") if dark else QColor("#ea580c"))
            if enabled
            else (QColor("#64748b") if dark else QColor("#94a3b8"))
        )
        p.setPen(QPen(ring_col, 2.0))
        p.setBrush(QColor("#ffffff") if enabled else QColor("#cbd5e1"))
        p.drawEllipse(QRectF(knob_x - knob_r, knob_y - knob_r, knob_r * 2.0, knob_r * 2.0))
        p.end()


def _make_divider(parent: QWidget) -> QFrame:
    sep = QFrame(parent)
    sep.setObjectName("ControlDivider")
    sep.setFrameShape(QFrame.Shape.VLine)
    sep.setFixedSize(1, 20)
    return sep


class ControlBar(QWidget):
    """Bottom control bar for media playback and live dubbing."""

    play_pause_clicked = Signal()
    stop_clicked = Signal()
    prev_clicked = Signal()
    next_clicked = Signal()
    seek_requested = Signal(float)
    volume_changed = Signal(int)
    mute_toggled = Signal()
    speed_selected = Signal(float)
    subtitles_clicked = Signal()
    subtitle_menu_requested = Signal()
    fullscreen_clicked = Signal()
    playlist_clicked = Signal()
    dub_toggle_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._show_remaining = False
        self._duration = 0.0
        self._pos = 0.0
        self._muted = False
        self._paused = True
        self._has_media = False
        self._volume = 80
        self._fullscreen = False
        self._dub_enabled = False
        self._subs_active = True
        self._is_dark = is_dark_theme()
        self._last_elapsed_str = "00:00"
        self._last_total_str = "00:00"
        self._last_speed_str = "1.0×"
        self._last_play_icon_key: tuple[bool, bool] | None = None
        self._last_vol_icon_key: tuple[str, bool] | None = None
        self._last_vol_lbl_key: tuple[int, bool, bool] | None = None
        self._last_fs_icon_key: tuple[bool, bool] | None = None
        self._last_dub_style_key: tuple[bool, bool] | None = None
        self._wheel_filter = PreventInputScrollFilter(self)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 6, 16, 10)
        root.setSpacing(6)

        self.seek_bar = SeekBar(self)
        self.seek_bar.installEventFilter(self._wheel_filter)
        self.seek_bar.seek_requested.connect(self.seek_requested.emit)
        root.addWidget(self.seek_bar)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        # Left transport cluster
        self.btn_prev = self._make_icon_btn("TransportBtn", 34, 34, 17, "Previous (P)")
        self.btn_prev.clicked.connect(self.prev_clicked.emit)

        self.btn_play = QPushButton()
        self.btn_play.setObjectName("PlayHeroBtn")
        self.btn_play.setFixedSize(40, 40)
        self.btn_play.setIconSize(QSize(20, 20))
        self.btn_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_play.setToolTip("Play / Pause (Space)")
        self.btn_play.clicked.connect(self.play_pause_clicked.emit)

        self.btn_stop = self._make_icon_btn("TransportBtn", 34, 34, 16, "Stop")
        self.btn_stop.clicked.connect(self.stop_clicked.emit)

        self.btn_next = self._make_icon_btn("TransportBtn", 34, 34, 17, "Next (N)")
        self.btn_next.clicked.connect(self.next_clicked.emit)

        self.lbl_elapsed = QLabel("00:00")
        self.lbl_elapsed.setObjectName("TimeElapsedLabel")
        self.lbl_sep = QLabel("/")
        self.lbl_sep.setObjectName("TimeSepLabel")
        self.lbl_total = ClickableTimeLabel("00:00")
        self.lbl_total.setObjectName("TimeTotalLabel")
        self.lbl_total.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_total.setToolTip("Click to toggle remaining time")
        self.lbl_total.clicked.connect(self._toggle_remaining)

        # Right controls cluster
        self.dub_chip = DubStatusChip(self)
        self.btn_dub_toggle = QPushButton("Enable Dubbing")
        self.btn_dub_toggle.setFixedHeight(30)
        self.btn_dub_toggle.setIconSize(QSize(15, 15))
        self.btn_dub_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dub_toggle.clicked.connect(self.dub_toggle_clicked.emit)

        self.btn_speed = QPushButton("1.0×")
        self.btn_speed.setObjectName("SpeedBtn")
        self.btn_speed.setFixedHeight(30)
        self.btn_speed.setMinimumWidth(52)
        self.btn_speed.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_speed.setToolTip("Playback speed")
        self.btn_speed.clicked.connect(self._show_speed_menu)

        self.btn_mute = self._make_icon_btn("TransportBtn", 34, 32, 18, "Mute (M)")
        self.btn_mute.clicked.connect(self.mute_toggled.emit)

        self.vol_slider = VolumeSlider(self)
        self.vol_slider.installEventFilter(self._wheel_filter)
        self.vol_slider.valueChanged.connect(self._on_vol_slider_changed)

        self.lbl_volume = QLabel("80%")
        self.lbl_volume.setObjectName("VolumePercentLabel")
        self.lbl_volume.setFixedWidth(38)
        self.lbl_volume.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.btn_subs = self._make_icon_btn("UtilToggleBtn", 34, 32, 19, "Subtitles (V)", checkable=True)
        self.btn_subs.setChecked(True)
        self.btn_subs.clicked.connect(self._on_subs_btn_clicked)

        self.btn_playlist = self._make_icon_btn("UtilToggleBtn", 34, 32, 18, "Playlist (Ctrl+P)", checkable=True)
        self.btn_playlist.clicked.connect(self.playlist_clicked.emit)

        self.btn_fullscreen = self._make_icon_btn("TransportBtn", 34, 32, 18, "Fullscreen (F)")
        self.btn_fullscreen.clicked.connect(self.fullscreen_clicked.emit)

        for w in (self.btn_prev, self.btn_play, self.btn_stop, self.btn_next):
            row.addWidget(w)
        row.addSpacing(4)
        row.addWidget(_make_divider(self))
        row.addSpacing(4)
        for w in (self.lbl_elapsed, self.lbl_sep, self.lbl_total):
            row.addWidget(w)

        row.addStretch(1)

        row.addWidget(self.dub_chip)
        row.addWidget(self.btn_dub_toggle)
        row.addSpacing(2)
        row.addWidget(_make_divider(self))
        row.addSpacing(2)
        row.addWidget(self.btn_speed)
        row.addWidget(self.btn_mute)
        row.addWidget(self.vol_slider)
        row.addWidget(self.lbl_volume)
        row.addSpacing(2)
        row.addWidget(_make_divider(self))
        row.addSpacing(2)
        for w in (self.btn_subs, self.btn_playlist, self.btn_fullscreen):
            row.addWidget(w)

        root.addLayout(row)

        self.set_media_loaded(False)
        self.refresh_theme(self._is_dark)

    @staticmethod
    def _make_icon_btn(
        obj_name: str,
        width: int,
        height: int,
        icon_px: int,
        tooltip: str,
        checkable: bool = False,
    ) -> QToolButton:
        btn = QToolButton()
        btn.setObjectName(obj_name)
        btn.setFixedSize(width, height)
        btn.setIconSize(QSize(icon_px, icon_px))
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(tooltip)
        btn.setCheckable(checkable)
        return btn

    def _fg_color(self) -> str:
        return "#e2e8f0" if self._is_dark else "#1e293b"

    def _disabled_color(self) -> str:
        return "#64748b" if self._is_dark else "#94a3b8"

    def refresh_theme(self, is_dark: bool) -> None:
        self._is_dark = bool(is_dark)
        fg = self._fg_color()
        dis = self._disabled_color()

        self.seek_bar.set_dark_mode(self._is_dark)
        self.vol_slider.set_dark_mode(self._is_dark)
        self.dub_chip.set_dark_mode(self._is_dark)

        self.btn_prev.setIcon(make_icon("prev", fg, 17, dis))
        self.btn_stop.setIcon(make_icon("stop", fg, 16, dis))
        self.btn_next.setIcon(make_icon("next", fg, 17, dis))
        self.btn_subs.setIcon(make_icon("subtitles", fg, 19, dis))
        self.btn_playlist.setIcon(make_icon("playlist", fg, 18, dis))
        self._refresh_play_icon()
        self._refresh_volume_icon()
        self._refresh_volume_label()
        self._refresh_fullscreen_icon()
        self.set_dub_enabled(self._dub_enabled)

    def _refresh_play_icon(self) -> None:
        key = (self._paused, self._is_dark)
        if key == self._last_play_icon_key:
            return
        self._last_play_icon_key = key
        self.btn_play.setIcon(
            make_icon("play" if self._paused else "pause", "#ffffff", 20, self._disabled_color())
        )

    def _refresh_volume_icon(self) -> None:
        if self._muted or self._volume <= 0:
            name = "volume_muted"
        elif self._volume <= 50:
            name = "volume_low"
        else:
            name = "volume_high"
        key = (name, self._is_dark)
        if key == self._last_vol_icon_key:
            return
        self._last_vol_icon_key = key
        self.btn_mute.setIcon(make_icon(name, self._fg_color(), 18, self._disabled_color()))

    def _refresh_volume_label(self) -> None:
        key = (self._volume, self._muted, self._is_dark)
        if key == self._last_vol_lbl_key:
            return
        self._last_vol_lbl_key = key
        self.lbl_volume.setText(f"{self._volume}%")
        if self._muted or self._volume <= 0:
            col = "#64748b" if self._is_dark else "#94a3b8"
        else:
            col = "#cbd5e1" if self._is_dark else "#475569"
        self.lbl_volume.setStyleSheet(
            f"QLabel#VolumePercentLabel {{ color: {col}; font-size: 11.5px; font-weight: 600; }}"
        )

    def _refresh_fullscreen_icon(self) -> None:
        key = (self._fullscreen, self._is_dark)
        if key == self._last_fs_icon_key:
            return
        self._last_fs_icon_key = key
        name = "fullscreen_exit" if self._fullscreen else "fullscreen"
        self.btn_fullscreen.setIcon(make_icon(name, self._fg_color(), 18, self._disabled_color()))

    def _on_vol_slider_changed(self, val: int) -> None:
        self._volume = val
        self._refresh_volume_icon()
        self._refresh_volume_label()
        self.volume_changed.emit(val)

    def set_media_loaded(self, has_media: bool) -> None:
        self._has_media = bool(has_media)
        self.btn_play.setEnabled(self._has_media)
        self.btn_play.setCursor(
            Qt.CursorShape.PointingHandCursor if self._has_media else Qt.CursorShape.ArrowCursor
        )
        if not self._has_media:
            self._paused = True
            self._refresh_play_icon()

    def set_paused(self, paused: bool) -> None:
        self._paused = True if not self._has_media else bool(paused)
        self._refresh_play_icon()

    def set_dub_enabled(self, enabled: bool) -> None:
        enabled_b = bool(enabled)
        self._dub_enabled = enabled_b
        style_key = (enabled_b, self._is_dark)
        if style_key == self._last_dub_style_key:
            return
        self._last_dub_style_key = style_key
        if enabled_b:
            self.btn_dub_toggle.setText("Disable Dubbing")
            self.btn_dub_toggle.setToolTip("Disable dubbing to listen to original audio (D)")
            if self._is_dark:
                bg, fg, border, h_bg = "#3f1d28", "#fca5a5", "#ef4444", "#5c2535"
            else:
                bg, fg, border, h_bg = "#fee2e2", "#b91c1c", "#ef4444", "#fecaca"
            self.btn_dub_toggle.setIcon(make_icon("dub_wave", fg, 15))
            self.btn_dub_toggle.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
                f"border-radius: 15px; padding: 0 13px; min-height: 28px; font-weight: 600; font-size: 12px; }}"
                f"QPushButton:hover {{ background-color: {h_bg}; }}"
            )
        else:
            self.btn_dub_toggle.setText("Enable Dubbing")
            self.btn_dub_toggle.setToolTip("Enable dubbing (D)")
            if self._is_dark:
                bg, fg, border, h_bg = "#431407", "#fed7aa", "#f97316", "#7c2d12"
            else:
                bg, fg, border, h_bg = "#ea580c", "#ffffff", "#c2410c", "#c2410c"
            self.btn_dub_toggle.setIcon(make_icon("dub_wave", fg, 15))
            self.btn_dub_toggle.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
                f"border-radius: 15px; padding: 0 13px; min-height: 28px; font-weight: 600; font-size: 12px; }}"
                f"QPushButton:hover {{ background-color: {h_bg}; color: #ffffff; }}"
            )

    def _on_subs_btn_clicked(self) -> None:
        # Preserve real active state across QToolButton auto-toggle so cancelling the menu stays accurate.
        self.set_subtitles_active(self._subs_active)
        self.subtitle_menu_requested.emit()
        self.subtitles_clicked.emit()

    def set_subtitles_active(self, visible: bool, tooltip: str | None = None) -> None:
        self._subs_active = bool(visible)
        self.btn_subs.blockSignals(True)
        self.btn_subs.setChecked(self._subs_active)
        self.btn_subs.blockSignals(False)
        if tooltip:
            self.btn_subs.setToolTip(tooltip)

    def set_playlist_visible(self, visible: bool) -> None:
        self.btn_playlist.blockSignals(True)
        self.btn_playlist.setChecked(bool(visible))
        self.btn_playlist.blockSignals(False)

    def set_fullscreen(self, fullscreen: bool) -> None:
        self._fullscreen = bool(fullscreen)
        self._refresh_fullscreen_icon()

    def set_duration(self, dur: float) -> None:
        self._duration = max(0.0, dur)
        self.seek_bar.set_duration(self._duration)
        self._refresh_time_labels()

    def set_position(self, pos: float) -> None:
        self._pos = max(0.0, pos)
        self.seek_bar.set_position(self._pos)
        self._refresh_time_labels()

    def set_volume(self, vol: int) -> None:
        self._volume = max(0, min(130, vol))
        if self.vol_slider.value() != self._volume:
            self.vol_slider.blockSignals(True)
            self.vol_slider.setValue(self._volume)
            self.vol_slider.blockSignals(False)
        self._refresh_volume_icon()
        self._refresh_volume_label()

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        self._refresh_volume_icon()
        self._refresh_volume_label()

    def set_speed(self, spd: float) -> None:
        txt = f"{spd:.2g}×"
        if txt != self._last_speed_str:
            self._last_speed_str = txt
            self.btn_speed.setText(txt)

    def _toggle_remaining(self) -> None:
        self._show_remaining = not self._show_remaining
        self._refresh_time_labels()

    def _refresh_time_labels(self) -> None:
        elapsed_str = format_time(self._pos)
        if elapsed_str != self._last_elapsed_str:
            self._last_elapsed_str = elapsed_str
            self.lbl_elapsed.setText(elapsed_str)
        if self._show_remaining and self._duration > 0:
            rem = max(0.0, self._duration - self._pos)
            total_str = f"-{format_time(rem)}"
        else:
            total_str = format_time(self._duration)
        if total_str != self._last_total_str:
            self._last_total_str = total_str
            self.lbl_total.setText(total_str)

    def _show_speed_menu(self) -> None:
        menu = QMenu(self)
        for spd in SPEED_PRESETS:
            act = menu.addAction(f"{spd:.2g}×")
            act.triggered.connect(lambda _=False, s=spd: self.speed_selected.emit(s))
        try:
            menu.exec(self.btn_speed.mapToGlobal(self.btn_speed.rect().topLeft()))
        finally:
            menu.deleteLater()
