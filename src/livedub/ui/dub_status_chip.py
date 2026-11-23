"""Control bar Dub status chip with left-click toggle and right-click quick popup."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QMenu, QPushButton, QWidget

from ..constants import LANGUAGE_NAMES, SUPPORTED_LANGUAGES
from ..i18n import tr
from .seek_bar import format_time


class DubStatusChip(QPushButton):
    """Interactive status pill for live dubbing in the control bar."""

    toggle_requested = Signal()
    quick_target_lang_changed = Signal(str)
    quick_buffer_changed = Signal(int)
    quick_strategy_changed = Signal(str)
    open_dub_settings_requested = Signal()
    open_diagnostics_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = "off"
        self._target_lang = "bn"
        self._voice = "bn-BD-NabanitaNeural"
        self._buffer_s = 90
        self._strategy = "pause_video"
        self._ahead_s = 0.0
        self._tempo = 1.0
        self._lag_s = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_state("off")

    def configure_meta(self, target_lang: str, voice: str, buffer_s: int, strategy: str) -> None:
        self._target_lang = target_lang
        self._voice = voice
        self._buffer_s = buffer_s
        self._strategy = strategy
        self._refresh_tooltip()

    def update_detail(self, ahead_s: float, tempo: float, lag_s: float) -> None:
        self._ahead_s = ahead_s
        self._tempo = tempo
        self._lag_s = lag_s
        if self._state == "ready":
            self.setText(tr("dub.chip.ready", ahead=format_time(ahead_s)))
            # Green when 10s+ safe ahead; Amber/Yellow when thin buffer
            bg, fg = ("#15803d", "#f0fdf4") if ahead_s >= 10.0 else ("#b45309", "#fffbeb")
            self.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; border: none; "
                f"border-radius: 11px; padding: 3px 10px; font-weight: 600; font-size: 12px; }}"
            )
        self._refresh_tooltip()

    def set_state(self, state: str) -> None:
        self._state = state
        ready_bg, ready_fg = ("#15803d", "#f0fdf4") if self._ahead_s >= 10.0 else ("#b45309", "#fffbeb")
        colors = {
            "off": ("#2b303b", "#b0b7c3"),
            "loading": ("#2563eb", "#ffffff"),
            "ready": (ready_bg, ready_fg),
            "buffering": ("#b45309", "#fffbeb"),
            "degraded": ("#b45309", "#fffbeb"),
            "error": ("#b91c1c", "#fef2f2"),
        }
        bg, fg = colors.get(state, ("#2b303b", "#ffffff"))
        self.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; color: {fg}; border: none; "
            f"border-radius: 11px; padding: 3px 10px; font-weight: 600; font-size: 12px; }}"
        )
        if state == "ready":
            self.setText(tr("dub.chip.ready", ahead=format_time(self._ahead_s)))
        else:
            self.setText(tr(f"dub.chip.{state}"))
        self._refresh_tooltip()

    def _refresh_tooltip(self) -> None:
        lang_name = LANGUAGE_NAMES.get(self._target_lang, self._target_lang)
        self.setToolTip(
            f"Language: {lang_name}\n"
            f"Voice: {self._voice}\n"
            f"Tempo: {self._tempo:.2f}× | Lag: {self._lag_s:.1f}s\n"
            "Left-click: toggle | Right-click: quick options"
        )

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            if self._state == "error":
                self.open_diagnostics_requested.emit()
            else:
                self.toggle_requested.emit()
            e.accept()
            return
        if e.button() == Qt.MouseButton.RightButton:
            self._show_quick_menu(e.globalPosition().toPoint())
            e.accept()
            return
        super().mousePressEvent(e)

    def _show_quick_menu(self, pos) -> None:
        menu = QMenu(self)
        lang_menu = menu.addMenu(tr("menu.dub_target_lang"))
        for code, name, _ in SUPPORTED_LANGUAGES[:14]:
            act = lang_menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(code == self._target_lang)
            act.triggered.connect(lambda _=False, c=code: self.quick_target_lang_changed.emit(c))

        buf_menu = menu.addMenu("Buffer (s)")
        for sec in (30, 60, 90, 120, 180):
            act = buf_menu.addAction(f"{sec} s")
            act.setCheckable(True)
            act.setChecked(sec == self._buffer_s)
            act.triggered.connect(lambda _=False, s=sec: self.quick_buffer_changed.emit(s))

        strat_menu = menu.addMenu("Overflow Strategy")
        for key, label in (
            ("pause_video", "Pause video"),
            ("slow_video", "Slow video"),
            ("none", "None"),
        ):
            act = strat_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(key == self._strategy)
            act.triggered.connect(lambda _=False, k=key: self.quick_strategy_changed.emit(k))

        menu.addSeparator()
        act_set = menu.addAction(tr("menu.dub_settings"))
        act_set.triggered.connect(self.open_dub_settings_requested.emit)
        menu.exec(pos)
