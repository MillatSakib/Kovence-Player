"""Second headless libmpv instance dedicated to playing dubbed audio clips."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


class DubAudioPlayer(QObject):
    """Headless mpv instance for playing dubbed clips with pitch-corrected tempo."""

    finished = Signal(int)  # seg_id

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        import mpv

        self._lock = threading.Lock()
        self._current_seg_id: int | None = None
        self._is_idle: bool = True

        self._mpv = mpv.MPV(
            video=False,
            vid="no",
            idle="yes",
            keep_open="no",
            input_default_bindings=False,
            audio_pitch_correction=True,
            volume_max=150,
        )

        @self._mpv.event_callback("end-file")
        def _on_end_file(event):
            # Only emit finished if a segment was active and wasn't replaced/stopped manually
            with self._lock:
                seg_id = self._current_seg_id
                self._current_seg_id = None
                self._is_idle = True
            if seg_id is not None:
                self.finished.emit(seg_id)

    @property
    def is_idle(self) -> bool:
        with self._lock:
            return self._is_idle

    @property
    def current_seg_id(self) -> int | None:
        with self._lock:
            return self._current_seg_id

    def play(self, seg_id: int, path: Path, tempo: float = 1.0, volume: int = 100) -> None:
        with self._lock:
            self._current_seg_id = seg_id
            self._is_idle = False
        try:
            self._mpv.speed = max(0.5, min(2.5, float(tempo)))
            self._mpv.volume = max(0, min(150, int(volume)))
            self._mpv.pause = False
            self._mpv.loadfile(str(path), "replace")
        except Exception as exc:
            logger.warning("DubAudioPlayer.play error: %s", exc)
            with self._lock:
                self._current_seg_id = None
                self._is_idle = True
            self.finished.emit(seg_id)

    def pause(self) -> None:
        try:
            self._mpv.pause = True
        except Exception:
            pass

    def resume(self) -> None:
        try:
            self._mpv.pause = False
        except Exception:
            pass

    def stop(self) -> None:
        with self._lock:
            self._current_seg_id = None
            self._is_idle = True
        try:
            self._mpv.command("stop")
        except Exception:
            pass

    def set_volume(self, volume: int) -> None:
        try:
            self._mpv.volume = max(0, min(150, int(volume)))
        except Exception:
            pass

    def set_mute(self, muted: bool) -> None:
        try:
            self._mpv.mute = bool(muted)
        except Exception:
            pass

    def set_device(self, device: str) -> None:
        try:
            self._mpv.audio_device = device or "auto"
        except Exception as exc:
            logger.debug("DubAudioPlayer.set_device error: %s", exc)

    def shutdown(self) -> None:
        self.stop()
        try:
            self._mpv.terminate()
        except Exception:
            pass
