"""Player control bar with transport buttons, seek bar, volume, speed, dub chip, and toggles."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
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
from .seek_bar import SeekBar, format_time


class ClickableTimeLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(ev)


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

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 4, 10, 6)
        root.setSpacing(4)

        self.seek_bar = SeekBar(self)
        self.seek_bar.seek_requested.connect(self.seek_requested.emit)
        root.addWidget(self.seek_bar)

        row = QHBoxLayout()
        row.setSpacing(6)

        self.btn_play = QToolButton()
        self.btn_play.setText("▶")
        self.btn_play.setToolTip("Play / Pause (Space)")
        self.btn_play.clicked.connect(self.play_pause_clicked.emit)

        self.btn_stop = QToolButton()
        self.btn_stop.setText("⏹")
        self.btn_stop.setToolTip("Stop")
        self.btn_stop.clicked.connect(self.stop_clicked.emit)

        self.btn_prev = QToolButton()
        self.btn_prev.setText("⏮")
        self.btn_prev.setToolTip("Previous (P)")
        self.btn_prev.clicked.connect(self.prev_clicked.emit)

        self.btn_next = QToolButton()
        self.btn_next.setText("⏭")
        self.btn_next.setToolTip("Next (N)")
        self.btn_next.clicked.connect(self.next_clicked.emit)

        self.lbl_elapsed = QLabel("00:00")
        self.lbl_sep = QLabel("/")
        self.lbl_total = ClickableTimeLabel("00:00")
        self.lbl_total.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_total.setToolTip("Click to toggle remaining time")
        self.lbl_total.clicked.connect(self._toggle_remaining)

        self.btn_mute = QToolButton()
        self.btn_mute.setText("🔊")
        self.btn_mute.setToolTip("Mute (M)")
        self.btn_mute.clicked.connect(self.mute_toggled.emit)

        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 130)
        self.vol_slider.setValue(80)
        self.vol_slider.setFixedWidth(90)
        self.vol_slider.valueChanged.connect(self.volume_changed.emit)

        self.btn_speed = QPushButton("1.0×")
        self.btn_speed.setToolTip("Playback speed")
        self.btn_speed.clicked.connect(self._show_speed_menu)

        self.dub_chip = DubStatusChip(self)
        self.btn_dub_toggle = QPushButton("Enable Dubbing")
        self.btn_dub_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dub_toggle.clicked.connect(self.dub_toggle_clicked.emit)
        self.set_dub_enabled(False)

        self.btn_subs = QToolButton()
        self.btn_subs.setText("CC")
        self.btn_subs.setToolTip("Subtitles (V)")
        self.btn_subs.clicked.connect(self.subtitles_clicked.emit)

        self.btn_playlist = QToolButton()
        self.btn_playlist.setText("☰")
        self.btn_playlist.setToolTip("Playlist (Ctrl+P)")
        self.btn_playlist.clicked.connect(self.playlist_clicked.emit)

        self.btn_fullscreen = QToolButton()
        self.btn_fullscreen.setText("⛶")
        self.btn_fullscreen.setToolTip("Fullscreen (F)")
        self.btn_fullscreen.clicked.connect(self.fullscreen_clicked.emit)

        for w in (
            self.btn_play, self.btn_stop, self.btn_prev, self.btn_next,
            self.lbl_elapsed, self.lbl_sep, self.lbl_total,
        ):
            row.addWidget(w)

        row.addStretch(1)
        for w in (
            self.dub_chip, self.btn_dub_toggle, self.btn_speed, self.btn_mute, self.vol_slider,
            self.btn_subs, self.btn_playlist, self.btn_fullscreen,
        ):
            row.addWidget(w)

        root.addLayout(row)

    def set_paused(self, paused: bool) -> None:
        self.btn_play.setText("▶" if paused else "⏸")

    def set_dub_enabled(self, enabled: bool) -> None:
        if enabled:
            self.btn_dub_toggle.setText("Disable Dubbing")
            self.btn_dub_toggle.setToolTip("Disable dubbing to listen to original audio (D)")
            self.btn_dub_toggle.setStyleSheet(
                "QPushButton { background-color: #374151; color: #f87171; border: 1px solid #ef4444; "
                "border-radius: 6px; padding: 3px 9px; font-weight: 600; font-size: 11px; }"
                "QPushButton:hover { background-color: #4b5563; color: #fca5a5; }"
            )
        else:
            self.btn_dub_toggle.setText("Enable Dubbing")
            self.btn_dub_toggle.setToolTip("Enable dubbing (D)")
            self.btn_dub_toggle.setStyleSheet(
                "QPushButton { background-color: #1e3a8a; color: #93c5fd; border: 1px solid #3b82f6; "
                "border-radius: 6px; padding: 3px 9px; font-weight: 600; font-size: 11px; }"
                "QPushButton:hover { background-color: #1d4ed8; color: #ffffff; }"
            )

    def set_duration(self, dur: float) -> None:
        self._duration = max(0.0, dur)
        self.seek_bar.set_duration(self._duration)
        self._refresh_time_labels()

    def set_position(self, pos: float) -> None:
        self._pos = max(0.0, pos)
        self.seek_bar.set_position(self._pos)
        self._refresh_time_labels()

    def set_volume(self, vol: int) -> None:
        self.vol_slider.blockSignals(True)
        self.vol_slider.setValue(max(0, min(130, vol)))
        self.vol_slider.blockSignals(False)

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        self.btn_mute.setText("🔇" if muted else "🔊")

    def set_speed(self, spd: float) -> None:
        self.btn_speed.setText(f"{spd:.2g}×")

    def _toggle_remaining(self) -> None:
        self._show_remaining = not self._show_remaining
        self._refresh_time_labels()

    def _refresh_time_labels(self) -> None:
        self.lbl_elapsed.setText(format_time(self._pos))
        if self._show_remaining and self._duration > 0:
            rem = max(0.0, self._duration - self._pos)
            self.lbl_total.setText(f"-{format_time(rem)}")
        else:
            self.lbl_total.setText(format_time(self._duration))

    def _show_speed_menu(self) -> None:
        menu = QMenu(self)
        for spd in SPEED_PRESETS:
            act = menu.addAction(f"{spd:.2g}×")
            act.triggered.connect(lambda _=False, s=spd: self.speed_selected.emit(s))
        menu.exec(self.btn_speed.mapToGlobal(self.btn_speed.rect().topLeft()))
