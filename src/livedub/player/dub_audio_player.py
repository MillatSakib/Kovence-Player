"""Second headless libmpv instance dedicated to playing dubbed audio clips."""

from __future__ import annotations

import io
import logging
import math
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal

if TYPE_CHECKING:
    from ..dub.cache import CacheManager

logger = logging.getLogger(__name__)


class _MemAudioStream:
    """Seekable in-memory byte stream for libmpv `dubmem://` playback (0 disk temp files)."""

    def __init__(self, data: bytes) -> None:
        self._bio: io.BytesIO | None = io.BytesIO(data)
        self._size = len(data)

    @property
    def size(self) -> int:
        return self._size

    def read(self, size: int) -> bytes:
        if self._bio is None:
            return b""
        return self._bio.read(size)

    def seek(self, pos: int) -> int:
        if self._bio is None:
            return 0
        self._bio.seek(pos)
        return self._bio.tell()

    def close(self) -> None:
        bio = self._bio
        self._bio = None
        self._size = 0
        if bio is not None:
            bio.close()


class DubAudioPlayer(QObject):
    """Headless mpv instance for playing dubbed clips with pitch-corrected tempo."""

    finished = Signal(int)  # seg_id

    def __init__(self, parent: QObject | None = None, cache: CacheManager | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._current_seg_id: int | None = None
        self._is_idle: bool = True
        self._is_paused: bool = False
        self._mpv: Any = None
        self._desired_volume: int = 100
        self._desired_muted: bool = False
        self._desired_device: str = "auto"
        self._cache: CacheManager | None = cache
        self._mem_clips: dict[str, bytes] = {}
        self._mem_seq: int = 0
        self._active_tempo: float = 1.0
        self._audio_pos: float = 0.0
        self._audio_dur: float = 0.0
        self._shutting_down: bool = False
        self._active_entry_id: int | None = None
        self._pending_seek_offset: float = 0.0
        self._play_started_ts: float = 0.0

    def set_cache(self, cache: CacheManager | None) -> None:
        self._cache = cache

    def _ensure_mpv(self) -> Any:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("DubAudioPlayer is shutting down")
            if self._mpv is not None:
                return self._mpv
            vol = self._desired_volume
            muted = self._desired_muted
            dev = self._desired_device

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
        inst.volume = vol
        inst.mute = muted
        if dev and dev != "auto":
            try:
                inst.audio_device = dev
            except Exception:
                pass

        self_ref = weakref.ref(self)
        if callable(getattr(inst, "register_stream_protocol", None)):
            @inst.register_stream_protocol("dubmem")
            def _open_mem_stream(uri: str):
                player = self_ref()
                if player is None:
                    raise ValueError(f"DubAudioPlayer destroyed before reading {uri}")
                token = uri.removeprefix("dubmem://")
                with player._lock:
                    data = player._mem_clips.get(token)
                if not data:
                    raise ValueError(f"Unknown or empty in-memory clip: {uri}")
                return _MemAudioStream(data)

        @inst.event_callback("start-file")
        def _on_start_file(event):
            player = self_ref()
            if player is not None:
                eid = player._extract_entry_id(event)
                if eid is not None:
                    with player._lock:
                        player._active_entry_id = eid

        @inst.event_callback("end-file")
        def _on_end_file(event):
            player = self_ref()
            if player is not None:
                player._handle_end_file(event)

        if callable(getattr(inst, "property_observer", None)):
            @inst.property_observer("time-pos")
            def _on_audio_time(_name, val):
                player = self_ref()
                if player is None or val is None:
                    return
                try:
                    pos = float(val)
                except (TypeError, ValueError):
                    return
                if math.isfinite(pos) and pos >= 0.0:
                    with player._lock:
                        if not player._is_idle:
                            # Guard against transient 0.0 callback immediately after start=<offset> loadfile.
                            if (
                                player._pending_seek_offset > 0.5
                                and pos < (player._pending_seek_offset - 1.0)
                                and (time.monotonic() - player._play_started_ts) < 0.35
                            ):
                                return
                            if player._pending_seek_offset > 0.0 and pos >= (player._pending_seek_offset - 0.5):
                                player._pending_seek_offset = 0.0
                            player._audio_pos = pos

            @inst.property_observer("duration")
            def _on_audio_dur(_name, val):
                player = self_ref()
                if player is None or val is None:
                    return
                try:
                    dur = float(val)
                except (TypeError, ValueError):
                    return
                if math.isfinite(dur) and dur > 0.0:
                    with player._lock:
                        if not player._is_idle:
                            player._audio_dur = dur

        with self._lock:
            if not self._shutting_down and self._mpv is None:
                self._mpv = inst
                return self._mpv
            existing = self._mpv
        try:
            inst.terminate()
        except Exception:
            pass
        if existing is None:
            raise RuntimeError("DubAudioPlayer is shutting down")
        return existing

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

    @staticmethod
    def _extract_entry_id(event: Any) -> int | None:
        eid: Any = None
        try:
            if hasattr(event, "as_dict"):
                data = event.as_dict()
                if isinstance(data, dict):
                    eid = data.get("playlist_entry_id")
            elif isinstance(event, dict):
                eid = event.get("playlist_entry_id")
            if eid is None and hasattr(event, "data"):
                eid = getattr(event.data, "playlist_entry_id", None)
            return int(eid) if eid is not None else None
        except Exception:
            return None

    def _handle_end_file(self, event: Any) -> None:
        # Ignore manual stop/replace/restart/abort end-file callbacks and mismatched entry IDs
        # so a delayed callback from a stopped clip can never falsely finish a newly started clip.
        reason = self._extract_end_reason(event)
        if reason in ("stop", "restarted", "aborted", "quit", "redirect", 1, 2, 3, 5):
            return
        eid = self._extract_entry_id(event)
        with self._lock:
            if eid is not None and self._active_entry_id is not None and eid != self._active_entry_id:
                return
            seg_id = self._current_seg_id
            self._current_seg_id = None
            self._active_entry_id = None
            self._is_idle = True
            self._is_paused = False
            self._audio_pos = 0.0
            self._audio_dur = 0.0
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
    def is_paused(self) -> bool:
        with self._lock:
            return self._is_paused

    @property
    def current_seg_id(self) -> int | None:
        with self._lock:
            return self._current_seg_id

    def play(
        self,
        seg_id: int,
        path: Path | None = None,
        tempo: float = 1.0,
        volume: int = 100,
        *,
        audio_bytes: bytes | None = None,
        clip_key: str | None = None,
        start_offset_s: float = 0.0,
        known_duration: float | None = None,
    ) -> None:
        self._desired_volume = max(0, min(150, int(volume)))
        resolved_bytes = audio_bytes
        if resolved_bytes is None and clip_key and self._cache is not None:
            entry = self._cache.get_tts_bytes(clip_key)
            if entry is not None:
                resolved_bytes = entry[0]

        load_target = ""
        mem_token: str | None = None
        if resolved_bytes is not None:
            if len(resolved_bytes) == 0:
                logger.warning("DubAudioPlayer.play empty audio bytes for seg %d", seg_id)
                with self._lock:
                    self._current_seg_id = None
                    self._is_idle = True
                self.finished.emit(seg_id)
                return
        elif path is not None:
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
            load_target = str(path)
        else:
            logger.warning("DubAudioPlayer.play missing audio source for seg %d", seg_id)
            with self._lock:
                self._current_seg_id = None
                self._is_idle = True
            self.finished.emit(seg_id)
            return

        try:
            f_tempo = float(tempo)
        except (TypeError, ValueError):
            f_tempo = 1.0
        safe_tempo = f_tempo if math.isfinite(f_tempo) else 1.0
        clamped_tempo = max(0.5, min(8.0, safe_tempo))
        try:
            raw_off = float(start_offset_s)
        except (TypeError, ValueError):
            raw_off = 0.0
        safe_offset = max(0.0, raw_off) if math.isfinite(raw_off) else 0.0
        init_dur = 0.0
        if known_duration is not None:
            try:
                kd = float(known_duration)
                if math.isfinite(kd) and kd > 0.0:
                    init_dur = kd
            except (TypeError, ValueError):
                init_dur = 0.0
        with self._lock:
            if self._shutting_down:
                return
            self._current_seg_id = seg_id
            self._active_entry_id = None
            self._is_idle = False
            self._is_paused = False
            self._active_tempo = clamped_tempo
            self._audio_pos = safe_offset
            self._audio_dur = init_dur
            self._pending_seek_offset = safe_offset if safe_offset > 0.05 else 0.0
            self._play_started_ts = time.monotonic()
            if resolved_bytes is not None:
                self._mem_seq += 1
                mem_token = f"{seg_id}_{self._mem_seq}"
                # Retain only the active clip (plus previous token momentarily while mpv swaps)
                if len(self._mem_clips) > 2:
                    oldest = list(self._mem_clips.keys())[:-1]
                    for k in oldest:
                        self._mem_clips.pop(k, None)
                self._mem_clips[mem_token] = resolved_bytes
                load_target = f"dubmem://{mem_token}"
        try:
            inst = self._ensure_mpv()
            inst.speed = clamped_tempo
            inst.volume = self._desired_volume
            inst.pause = False
            if safe_offset > 0.05:
                inst.loadfile(load_target, "replace", start=f"{safe_offset:.3f}")
            else:
                inst.loadfile(load_target, "replace")
        except Exception as exc:
            logger.warning("DubAudioPlayer.play error: %s", exc)
            with self._lock:
                if mem_token is not None:
                    self._mem_clips.pop(mem_token, None)
                self._current_seg_id = None
                self._is_idle = True
                self._is_paused = False
                self._audio_pos = 0.0
                self._audio_dur = 0.0
            self.finished.emit(seg_id)

    def set_tempo(self, tempo: float) -> None:
        """Dynamically update playback tempo of the currently active dub clip."""
        try:
            f_tempo = float(tempo)
        except (TypeError, ValueError):
            return
        if not math.isfinite(f_tempo):
            return
        clamped = max(0.5, min(8.0, f_tempo))
        with self._lock:
            if self._is_idle or self._mpv is None or abs(self._active_tempo - clamped) <= 0.010:
                return
            self._active_tempo = clamped
            inst = self._mpv
        try:
            inst.speed = clamped
        except Exception:
            pass

    def audio_position(self) -> float | None:
        """Return current unscaled playback position in seconds, or None when idle."""
        with self._lock:
            if self._is_idle:
                return None
            return float(self._audio_pos)

    def remaining_audio_seconds(self) -> float | None:
        """Return unscaled seconds remaining in the currently active clip, or None if unavailable."""
        with self._lock:
            if self._is_idle or self._audio_dur <= 0.0:
                return None
            return max(0.0, self._audio_dur - self._audio_pos)

    def playback_progress(self) -> float | None:
        """Return normalized [0.0..1.0] progress through the currently playing clip, or None."""
        with self._lock:
            if self._is_idle or self._audio_dur <= 0.0:
                return None
            return max(0.0, min(1.0, self._audio_pos / self._audio_dur))

    def remaining_wall_seconds(self) -> float | None:
        """Return real wall-clock seconds remaining in the currently active clip at active tempo."""
        with self._lock:
            if self._is_idle or self._audio_dur <= 0.0:
                return None
            return max(0.0, self._audio_dur - self._audio_pos) / max(0.5, self._active_tempo)

    def pause(self) -> None:
        with self._lock:
            self._is_paused = True
            inst = self._mpv
        if inst is None:
            return
        try:
            inst.pause = True
        except Exception:
            pass

    def resume(self) -> None:
        with self._lock:
            self._is_paused = False
            inst = self._mpv
        if inst is None:
            return
        try:
            inst.pause = False
        except Exception:
            pass

    def stop(self) -> None:
        with self._lock:
            self._current_seg_id = None
            self._active_entry_id = None
            self._is_idle = True
            self._is_paused = False
            self._audio_pos = 0.0
            self._audio_dur = 0.0
            self._pending_seek_offset = 0.0
            self._mem_clips.clear()
            inst = self._mpv
        if inst is None:
            return
        try:
            inst.command("stop")
        except Exception:
            pass

    def set_volume(self, volume: int) -> None:
        with self._lock:
            self._desired_volume = max(0, min(150, int(volume)))
            vol = self._desired_volume
            inst = self._mpv
        if inst is None:
            return
        try:
            inst.volume = vol
        except Exception:
            pass

    def set_mute(self, muted: bool) -> None:
        with self._lock:
            self._desired_muted = bool(muted)
            m = self._desired_muted
            inst = self._mpv
        if inst is None:
            return
        try:
            inst.mute = m
        except Exception:
            pass

    def set_device(self, device: str) -> None:
        with self._lock:
            self._desired_device = device or "auto"
            dev = self._desired_device
            inst = self._mpv
        if inst is None:
            return
        try:
            inst.audio_device = dev
        except Exception as exc:
            logger.debug("DubAudioPlayer.set_device error: %s", exc)

    def shutdown(self) -> None:
        with self._lock:
            self._shutting_down = True
        self.stop()
        with self._lock:
            inst = self._mpv
            self._mpv = None
        if inst is not None:
            try:
                inst.terminate()
            except Exception:
                pass
            ns = getattr(inst, "__dict__", {})
            for attr in (
                "_event_callbacks",
                "_property_handlers",
                "_command_reply_callbacks",
                "_quit_handlers",
                "_stream_protocol_cbs",
                "_stream_protocol_frontends",
                "_python_streams",
            ):
                coll = ns.get(attr)
                if isinstance(coll, (dict, list, set)):
                    coll.clear()
            if "_log_handler" in ns:
                ns["_log_handler"] = None
