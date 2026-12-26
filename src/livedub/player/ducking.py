"""Smooth auto-ducking controller for original video audio (~120 ms ramps)."""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer

from .mpv_backend import MpvBackend


class DuckController(QObject):
    """Smoothly ramps main mpv volume between speech-ducked and normal levels."""

    def __init__(self, mpv_backend: MpvBackend, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mpv = mpv_backend
        self._user_volume: int = 80
        self._during_speech_pct: int = 10
        self._otherwise_pct: int = 100
        self._ducked: bool = False
        self._dub_active: bool = False
        self._fallback_unmute: bool = False
        self._duck_muted: bool = False
        self._user_muted: bool = False

        self._current_factor: float = 1.0
        self._target_factor: float = 1.0
        self._step_delta: float = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(15)  # ~8 steps for 120 ms ramp
        self._timer.timeout.connect(self._on_tick)

    def configure(
        self,
        user_volume: int,
        during_speech_pct: int,
        otherwise_pct: int,
        dub_active: bool,
    ) -> None:
        was_active = self._dub_active
        self._user_volume = max(0, min(130, int(user_volume)))
        self._during_speech_pct = max(0, min(100, int(during_speech_pct)))
        self._otherwise_pct = max(0, min(100, int(otherwise_pct)))
        self._dub_active = bool(dub_active)
        if not self._dub_active and was_active and self._duck_muted:
            self._duck_muted = False
            if not self._user_muted:
                self._mpv.set_mute(False)
        if self._dub_active and self._during_speech_pct == 0 and self._otherwise_pct == 0:
            self._duck_muted = True
            self._mpv.set_volume(0.0)
            self._mpv.set_mute(True)
        self._update_target()

    def set_user_mute(self, muted: bool) -> None:
        self._user_muted = bool(muted)
        if self._user_muted:
            self._mpv.set_mute(True)
        elif not self._duck_muted:
            self._mpv.set_mute(False)

    def set_user_volume(self, vol: int) -> None:
        self._user_volume = max(0, min(130, int(vol)))
        self._apply_current()

    def set_ducked(self, ducked: bool) -> None:
        if self._ducked == ducked:
            return
        self._ducked = ducked
        self._update_target()

    def set_fallback_unmute(self, enabled: bool) -> None:
        """Temporarily play original audio at full user volume on a failed dub span."""
        val = bool(enabled)
        if self._fallback_unmute == val:
            return
        self._fallback_unmute = val
        self._apply_current()

    def reset(self) -> None:
        self._ducked = False
        self._dub_active = False
        self._fallback_unmute = False
        self._duck_muted = False
        self._target_factor = 1.0
        self._current_factor = 1.0
        self._timer.stop()
        if not self._user_muted:
            self._mpv.set_mute(False)
        self._apply_current()

    def _update_target(self) -> None:
        if not self._dub_active:
            target = 1.0
        elif self._ducked:
            target = self._during_speech_pct / 100.0
        else:
            target = self._otherwise_pct / 100.0

        self._target_factor = target
        diff = target - self._current_factor
        if abs(diff) < 0.01:
            self._current_factor = target
            self._timer.stop()
            self._apply_current()
        else:
            # 120 ms / 15 ms = 8 steps
            self._step_delta = diff / 8.0
            if not self._timer.isActive():
                self._timer.start()

    def _on_tick(self) -> None:
        nxt = self._current_factor + self._step_delta
        if (self._step_delta > 0 and nxt >= self._target_factor) or (
            self._step_delta < 0 and nxt <= self._target_factor
        ):
            self._current_factor = self._target_factor
            self._timer.stop()
        else:
            self._current_factor = nxt
        self._apply_current()

    def _apply_current(self) -> None:
        if self._dub_active:
            if self._fallback_unmute:
                self._duck_muted = False
                if not self._user_muted:
                    self._mpv.set_mute(False)
                self._mpv.set_volume(float(self._user_volume))
                return
            if self._during_speech_pct == 0 and self._otherwise_pct == 0:
                self._duck_muted = True
                self._mpv.set_volume(0.0)
                self._mpv.set_mute(True)
                return
            if self._duck_muted:
                self._duck_muted = False
                if not self._user_muted:
                    self._mpv.set_mute(False)
            self._mpv.set_volume(self._user_volume * self._current_factor)
            return
        self._mpv.set_volume(self._user_volume * self._current_factor)
