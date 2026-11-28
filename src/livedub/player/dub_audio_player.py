"""Second headless libmpv instance dedicated to playing dubbed audio clips."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


class DubAudioPlayer(QObject):
    """Headless mpv instance for playing dubbed clips with pitch-corrected tempo."""

    finished = Signal(int)  # seg_id

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._current_seg_id: int | None = None
        self._is_idle: bool = True
        self._mpv: Any = None
        self._desired_volume: int = 100
        self._desired_muted: bool = False
        self._desired_device: str = "auto"

    def _ensure_mpv(self) -> Any:
        with self._lock:
            if self._mpv is not None:
                return self._mpv

        import mpv

        inst = mpv.MPV(
            video=False,
            vid="no",
            idle="yes",
            keep_open="no",
            input_default_bindings=False,
            audio_pitch_correction=True,
            volume_max=150,
        )
        inst.volume = self._desired_volume
        inst.mute = self._desired_muted
        if self._desired_device and self._desired_device != "auto":
            try:
                inst.audio_device = self._desired_device
            except Exception:
                pass

        @inst.event_callback("end-file")
        def _on_end_file(event):
            self._handle_end_file(event)

        with self._lock:
            if self._mpv is None:
                self._mpv = inst
                return self._mpv
        try:
            inst.terminate()
        except Exception:
            pass
        return self._mpv

    @staticmethod
    def _extract_end_reason(event: Any) -> str | int | None:
        reason: Any = None
        try:
            if hasattr(event, "as_dict"):
                data = event.as_dict()
                if isinstance(data, dict):
                    reason = data.get("reason")
            elif isinstance(event, dict):
                reason = event.get("reason")
            if reason is None and hasattr(event, "data"):
                reason = getattr(event.data, "reason", None)
        except Exception:
            reason = None
        if isinstance(reason, bytes):
            reason = reason.decode("utf-8", errors="replace")
        return reason

    def _handle_end_file(self, event: Any) -> None:
        # Ignore manual stop/replace/abort end-file callbacks so a delayed callback from
        # a stopped clip can never falsely finish a newly started clip.
        reason = self._extract_end_reason(event)
        if reason in ("stop", "aborted", "quit", "redirect", 2, 3, 5):
            return
        with self._lock:
            seg_id = self._current_seg_id
            self._current_seg_id = None
            self._is_idle = True
        if seg_id is not None:
            try:
                self.finished.emit(seg_id)
            except RuntimeError:
                pass

    @property
    def is_idle(self) -> bool:
        with self._lock:
            return self._is_idle

    @property
    def current_seg_id(self) -> int | None:
        with self._lock:
            return self._current_seg_id

    def play(self, seg_id: int, path: Path, tempo: float = 1.0, volume: int = 100) -> None:
        self._desired_volume = max(0, min(150, int(volume)))
        try:
            if path.exists() and path.stat().st_size == 0:
                raise ValueError(f"Empty 0-byte dub clip: {path}")
        except (OSError, ValueError) as exc:
            logger.warning("DubAudioPlayer.play unreadable clip: %s", exc)
            with self._lock:
                self._current_seg_id = None
                self._is_idle = True
            self.finished.emit(seg_id)
            return

        with self._lock:
            self._current_seg_id = seg_id
            self._is_idle = False
        safe_tempo = float(tempo) if math.isfinite(float(tempo)) else 1.0
        try:
            inst = self._ensure_mpv()
            inst.speed = max(0.5, min(2.5, safe_tempo))
            inst.volume = self._desired_volume
            inst.pause = False
            inst.loadfile(str(path), "replace")
        except Exception as exc:
            logger.warning("DubAudioPlayer.play error: %s", exc)
            with self._lock:
                self._current_seg_id = None
                self._is_idle = True
            self.finished.emit(seg_id)

    def pause(self) -> None:
        if self._mpv is None:
            return
        try:
            self._mpv.pause = True
        except Exception:
            pass

    def resume(self) -> None:
        if self._mpv is None:
            return
        try:
            self._mpv.pause = False
        except Exception:
            pass

    def stop(self) -> None:
        with self._lock:
            self._current_seg_id = None
            self._is_idle = True
        if self._mpv is None:
            return
        try:
            self._mpv.command("stop")
        except Exception:
            pass

    def set_volume(self, volume: int) -> None:
        self._desired_volume = max(0, min(150, int(volume)))
        if self._mpv is None:
            return
        try:
            self._mpv.volume = self._desired_volume
        except Exception:
            pass

    def set_mute(self, muted: bool) -> None:
        self._desired_muted = bool(muted)
        if self._mpv is None:
            return
        try:
            self._mpv.mute = self._desired_muted
        except Exception:
            pass

    def set_device(self, device: str) -> None:
        self._desired_device = device or "auto"
        if self._mpv is None:
            return
        try:
            self._mpv.audio_device = self._desired_device
        except Exception as exc:
            logger.debug("DubAudioPlayer.set_device error: %s", exc)

    def shutdown(self) -> None:
        self.stop()
        with self._lock:
            inst = self._mpv
            self._mpv = None
        if inst is not None:
            try:
                inst.terminate()
            except Exception:
                pass
