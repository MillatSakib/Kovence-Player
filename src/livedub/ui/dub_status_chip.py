"""Control bar Dub status chip with left-click toggle and right-click quick popup."""

from __future__ import annotations

import math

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
        self._dark = True
        self._last_style_key: tuple[str, bool, bool] | None = None
        self._last_text: str = ""
        self._last_tooltip_key: tuple | None = None
        self.setFixedHeight(30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_state("off")

    def set_dark_mode(self, is_dark: bool) -> None:
        self._dark = bool(is_dark)
        self._apply_pill_style()

    def configure_meta(self, target_lang: str, voice: str, buffer_s: int, strategy: str) -> None:
        self._target_lang = target_lang
        self._voice = voice
        self._buffer_s = buffer_s
        self._strategy = strategy
        self._refresh_tooltip()

    def update_detail(self, ahead_s: float, tempo: float, lag_s: float) -> None:
        self._ahead_s = ahead_s if math.isfinite(ahead_s) else 0.0
        self._tempo = tempo if math.isfinite(tempo) else 1.0
        self._lag_s = lag_s if math.isfinite(lag_s) else 0.0
        if self._state == "ready":
            txt = f"● {tr('dub.chip.ready', ahead=format_time(self._ahead_s))}"
            if txt != self._last_text:
                self._last_text = txt
                self.setText(txt)
            self._apply_pill_style()
        self._refresh_tooltip()

    def set_state(self, state: str) -> None:
        self._state = state
        self._apply_pill_style()
        if state == "ready":
            txt = f"● {tr('dub.chip.ready', ahead=format_time(self._ahead_s))}"
        else:
            txt = f"● {tr(f'dub.chip.{state}')}"
        if txt != self._last_text:
            self._last_text = txt
            self.setText(txt)
        self._refresh_tooltip()

    def _apply_pill_style(self) -> None:
        style_key = (self._state, self._ahead_s >= 10.0 if self._state == "ready" else False, self._dark)
        if style_key == self._last_style_key:
            return
        self._last_style_key = style_key
        if self._state == "ready":
            bg, fg, border = (
                ("#14532d", "#bbf7d0", "#22c55e")
                if self._ahead_s >= 10.0
                else ("#78350f", "#fef3c7", "#f59e0b")
            )
            if not self._dark:
                bg, fg, border = (
                    ("#dcfce7", "#166534", "#22c55e")
                    if self._ahead_s >= 10.0
                    else ("#fef3c7", "#92400e", "#f59e0b")
                )
        else:
            dark_palette = {
                "off": ("#1e2533", "#94a3b8", "#334155"),
                "loading": ("#431407", "#fed7aa", "#f97316"),
                "buffering": ("#78350f", "#fef3c7", "#f59e0b"),
                "degraded": ("#78350f", "#fef3c7", "#f59e0b"),
                "error": ("#7f1d1d", "#fee2e2", "#ef4444"),
            }
            light_palette = {
                "off": ("#e2e8f0", "#475569", "#cbd5e1"),
                "loading": ("#ffedd5", "#9a3412", "#f97316"),
                "buffering": ("#fef3c7", "#92400e", "#f59e0b"),
                "degraded": ("#fef3c7", "#92400e", "#f59e0b"),
                "error": ("#fee2e2", "#991b1b", "#ef4444"),
            }
            pal = dark_palette if self._dark else light_palette
            bg, fg, border = pal.get(self._state, pal["off"])

        self.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 15px; padding: 0 12px; min-height: 28px; font-weight: 600; font-size: 12px; }}"
            f"QPushButton:hover {{ border-color: {fg}; }}"
        )

    def _refresh_tooltip(self) -> None:
        tip_key = (self._target_lang, self._voice, round(self._tempo, 2), round(self._lag_s, 1))
        if tip_key == self._last_tooltip_key:
            return
        self._last_tooltip_key = tip_key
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
        try:
            menu.exec(pos)
        finally:
            menu.deleteLater()
