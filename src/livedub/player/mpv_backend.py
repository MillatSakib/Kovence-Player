"""Main libmpv backend wrapper with Qt signal marshalling."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


class MpvBackend(QObject):
    """Wraps python-mpv for video + original audio playback, marshalling events to Qt signals."""

    time_pos_changed = Signal(float)
    duration_changed = Signal(float)
    pause_changed = Signal(bool)
    eof_reached = Signal()
    file_loaded = Signal()
    tracks_changed = Signal(list)
    audio_devices_changed = Signal(list)
    chapter_changed = Signal(int, int)  # current, count
    error_occurred = Signal(str)

    def __init__(
        self,
        wid: int | None = None,
        hwdec: str = "auto-safe",
        vo: str = "",
        volume: int = 80,
        use_render_context: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._wid = int(wid) if wid is not None else 0
        self._hwdec = hwdec or "auto-safe"
        self._vo = (vo or "").strip()
        self._render_mode = bool(use_render_context and self._vo in ("", "libmpv"))
        self._init_volume = max(0, min(130, int(volume)))
        self._ab_a: float | None = None
        self._ab_b: float | None = None
        self._duration: float = 0.0
        self._time_pos: float = 0.0
        self._paused: bool = True
        self._eof_reached: bool = False
        self._render_ctx: Any = None
        self._gl_proc_cb: Any = None
        self._render_update_cb: Callable[[], None] | None = None
        self._pending_load: tuple[str, bool, float] | None = None
        self._pending_load_meta: tuple[str | None, str | None, dict[str, str]] | None = None
        self._last_error: str = ""

        self._mpv = self._create_mpv()
        self._setup_observers()

    @property
    def uses_render_context(self) -> bool:
        return self._render_mode

    @staticmethod
    def _find_ytdl_path() -> str:
        from pathlib import Path

        exe_name = "yt-dlp.exe" if sys.platform.startswith("win") else "yt-dlp"
        try:
            sibling = Path(sys.executable).resolve().parent / exe_name
            if sibling.is_file():
                return str(sibling)
        except Exception:
            pass
        return shutil.which("yt-dlp") or shutil.which("youtube-dl") or ""

    def _create_mpv(self, vo_override: str | None = None):
        import mpv

        ytdl_path = self._find_ytdl_path()
        kwargs: dict[str, Any] = {
            "hwdec": self._hwdec,
            "keep_open": "yes",
            "idle": "yes",
            "cache": "yes",
            "input_default_bindings": False,
            "input_vo_keyboard": False,
            "input_cursor": False,
            "cursor_autohide": "no",
            "osc": False,
            "osd_level": 1,
            "ytdl": True,
            "volume_max": 130,
            "log_handler": self._on_mpv_log,
        }
        if self._render_mode:
            kwargs["vo"] = "libmpv"
        else:
            if self._wid:
                kwargs["wid"] = str(self._wid)
            if sys.platform.startswith("linux") and os.environ.get("QT_QPA_PLATFORM") == "xcb":
                kwargs["gpu_context"] = "x11egl"
            effective_vo = vo_override if vo_override is not None else self._vo
            if effective_vo:
                kwargs["vo"] = effective_vo
        if ytdl_path:
            kwargs["script_opts"] = f"ytdl_hook-ytdl_path={ytdl_path}"

        instance = mpv.MPV(**kwargs)
        instance.volume = self._init_volume
        return instance

    def _on_mpv_log(self, loglevel: str, component: str, message: str) -> None:
        msg = message.strip()
        if not msg:
            return
        # Silence harmless hwdec/demuxer probe noise from ERROR/WARNING level
        if component.startswith("ffmpeg") and any(
            k in msg for k in (
                "VK_KHR_video_decode_queue",
                "Failed setup for format",
                "libcuda",
                "CUDA",
                "vdpau",
                "no frame!",
                "Estimating duration from bitrate",
            )
        ):
            logger.debug("mpv [%s] %s", component, msg)
            return
        # Harmless single probe error emitted by libmpv_render on some Mesa/Qt GL contexts
        if component == "libmpv_render" and "INVALID_ENUM" in msg:
            logger.debug("mpv [%s] %s", component, msg)
            return
        if loglevel in ("fatal", "error"):
            self._last_error = f"[{component}] {msg}"
            logger.error("mpv [%s] %s", component, msg)
        elif loglevel == "warn":
            logger.warning("mpv [%s] %s", component, msg)

    def _ensure_alive(self) -> None:
        """Recreate mpv instance if libmpv core shut down unexpectedly (e.g. VO failure)."""
        if getattr(self._mpv, "core_shutdown", False):
            if self._render_mode:
                logger.warning("libmpv core was shut down; reinitializing vo=libmpv.")
                self._hwdec = "no"
                self._mpv = self._create_mpv()
            else:
                logger.warning("libmpv core was shut down; reinitializing with safe vo=x11 fallback.")
                self._vo = self._vo or "x11"
                self._hwdec = "no"
                self._mpv = self._create_mpv(vo_override=self._vo)
            self._setup_observers()

    def attach_render_context(
        self,
        get_proc_address: Callable[[Any, bytes], int],
        update_cb: Callable[[], None],
        wl_display: int | None = None,
        x11_display: int | None = None,
    ) -> bool:
        """Attach an OpenGL MpvRenderContext (must be called on the GUI thread with GL current)."""
        if not self._render_mode:
            return False
        import mpv

        self.detach_render_context()
        self._ensure_alive()

        try:
            self._gl_proc_cb = mpv.MpvGlGetProcAddressFn(get_proc_address)
            kwargs: dict[str, Any] = {
                "opengl_init_params": {"get_proc_address": self._gl_proc_cb},
            }
            if wl_display:
                kwargs["wl_display"] = ctypes.c_void_p(int(wl_display))
            elif x11_display:
                kwargs["x11_display"] = ctypes.c_void_p(int(x11_display))
            try:
                ctx = mpv.MpvRenderContext(self._mpv, "opengl", **kwargs)
            except Exception:
                if "wl_display" in kwargs or "x11_display" in kwargs:
                    ctx = mpv.MpvRenderContext(
                        self._mpv,
                        "opengl",
                        opengl_init_params={"get_proc_address": self._gl_proc_cb},
                    )
                else:
                    raise
            self._render_update_cb = update_cb
            ctx.update_cb = update_cb
            self._render_ctx = ctx
        except Exception as exc:
            logger.warning("Failed to create MpvRenderContext: %s", exc)
            self._gl_proc_cb = None
            self._render_update_cb = None
            self._render_ctx = None
            return False

        pending = self._pending_load
        meta = self._pending_load_meta
        self._pending_load = None
        self._pending_load_meta = None
        if pending is not None:
            src, spaused, spos = pending
            audio_u, title, hdrs = meta or (None, None, None)
            self.load(
                src,
                start_paused=spaused,
                start_pos=spos,
                audio_url=audio_u,
                title=title,
                http_headers=hdrs,
            )
        return True

    def render_frame(self, width: int, height: int, fbo: int) -> None:
        """Render current video frame into the given OpenGL FBO."""
        ctx = self._render_ctx
        if ctx is None:
            return
        try:
            ctx.update()
            ctx.render(
                flip_y=True,
                opengl_fbo={
                    "w": max(1, int(width)),
                    "h": max(1, int(height)),
                    "fbo": int(fbo),
                },
            )
        except Exception as exc:
            logger.debug("render_frame error: %s", exc)

    def report_swap(self) -> None:
        ctx = self._render_ctx
        if ctx is not None:
            try:
                ctx.report_swap()
            except Exception:
                pass

    def detach_render_context(self) -> None:
        """Free MpvRenderContext while its OpenGL context is still current."""
        ctx = self._render_ctx
        self._render_ctx = None
        if ctx is not None:
            try:
                ctx.update_cb = None
            except Exception:
                pass
            try:
                ctx.free()
            except Exception:
                pass
        self._render_update_cb = None
        self._gl_proc_cb = None

    def fallback_to_wid(self, wid: int) -> None:
        """Fall back from OpenGL render context to native WID embedding (X11/Windows)."""
        pending = self._pending_load
        meta = self._pending_load_meta
        self._pending_load = None
        self._pending_load_meta = None
        self.detach_render_context()
        try:
            self._mpv.terminate()
        except Exception:
            pass
        self._render_mode = False
        self._wid = int(wid)
        if sys.platform.startswith("linux") and os.environ.get("QT_QPA_PLATFORM") == "xcb":
            os.environ.pop("WAYLAND_DISPLAY", None)
        self._mpv = self._create_mpv()
        self._setup_observers()
        if pending is not None:
            src, spaused, spos = pending
            audio_u, title, hdrs = meta or (None, None, None)
            self.load(
                src,
                start_paused=spaused,
                start_pos=spos,
                audio_url=audio_u,
                title=title,
                http_headers=hdrs,
            )

    def _setup_observers(self) -> None:
        @self._mpv.property_observer("time-pos")
        def _on_time(_name, val):
            if val is not None:
                self._time_pos = float(val)
                self.time_pos_changed.emit(self._time_pos)

        @self._mpv.property_observer("duration")
        def _on_dur(_name, val):
            if val is not None:
                self._duration = float(val)
                self.duration_changed.emit(self._duration)

        @self._mpv.property_observer("pause")
        def _on_pause(_name, val):
            if val is not None:
                self._paused = bool(val)
                self.pause_changed.emit(self._paused)

        @self._mpv.property_observer("eof-reached")
        def _on_eof(_name, val):
            self._eof_reached = bool(val)
            if val:
                self.eof_reached.emit()

        @self._mpv.property_observer("track-list")
        def _on_tracks(_name, val):
            if isinstance(val, list):
                self.tracks_changed.emit(val)

        @self._mpv.property_observer("audio-device-list")
        def _on_devs(_name, val):
            if isinstance(val, list):
                self.audio_devices_changed.emit(val)

        @self._mpv.event_callback("file-loaded")
        def _on_loaded(_event):
            self.file_loaded.emit()

        @self._mpv.event_callback("end-file")
        def _on_end_file(event):
            try:
                data = event.as_dict() if hasattr(event, "as_dict") else (event if isinstance(event, dict) else {})
            except Exception:
                data = {}
            reason = data.get("reason")
            if isinstance(reason, bytes):
                reason = reason.decode("utf-8", errors="replace")
            if str(reason) == "error":
                ferr = data.get("file_error") or data.get("error") or ""
                if isinstance(ferr, bytes):
                    ferr = ferr.decode("utf-8", errors="replace")
                detail = str(ferr or self._last_error or "Failed to load media stream")
                self.error_occurred.emit(detail)

    @property
    def mpv_version(self) -> str:
        try:
            return str(self._mpv.mpv_version or "unknown")
        except Exception:
            return "unknown"

    @property
    def media_title(self) -> str:
        try:
            return str(self._mpv.media_title or "")
        except Exception:
            return ""

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def time_pos(self) -> float:
        try:
            val = self._mpv.time_pos
            return float(val) if val is not None else self._time_pos
        except Exception:
            return self._time_pos

    @property
    def is_paused(self) -> bool:
        try:
            return bool(self._mpv.pause)
        except Exception:
            return self._paused

    @property
    def is_eof(self) -> bool:
        return self._eof_reached

    @property
    def speed(self) -> float:
        try:
            return float(self._mpv.speed or 1.0)
        except Exception:
            return 1.0

    def load(
        self,
        source: str,
        start_paused: bool = False,
        start_pos: float = 0.0,
        *,
        audio_url: str | None = None,
        title: str | None = None,
        http_headers: dict[str, str] | None = None,
    ) -> None:
        self._ab_a = None
        self._ab_b = None
        self._eof_reached = False
        self._last_error = ""
        self._paused = bool(start_paused)
        if self._render_mode and self._render_ctx is None:
            # Wait until QOpenGLWidget.initializeGL attaches MpvRenderContext;
            # calling loadfile with vo=libmpv before render_context is set fails VO init.
            self._pending_load = (source, bool(start_paused), float(start_pos))
            self._pending_load_meta = (
                audio_url,
                title,
                dict(http_headers) if http_headers else {},
            )
            return
        self._pending_load = None
        self._pending_load_meta = None
        self._ensure_alive()
        try:
            self._mpv.ab_loop_a = "no"
            self._mpv.ab_loop_b = "no"
        except Exception:
            pass
        try:
            hdrs = dict(http_headers or {})
            ua = hdrs.pop("User-Agent", None) or hdrs.pop("user-agent", None)
            if ua:
                self._mpv.user_agent = str(ua)
            fields = [f"{k}: {v}" for k, v in hdrs.items() if k and v is not None]
            self._mpv.http_header_fields = fields
            self._mpv.force_media_title = str(title) if title else ""
            self._mpv.audio_files = [audio_url] if audio_url else []
        except Exception as exc:
            logger.debug("Optional mpv load property apply skipped: %s", exc)
        self._mpv.pause = bool(start_paused)
        opts: dict[str, str] = {}
        if start_pos > 0.5:
            opts["start"] = f"{start_pos:.2f}"
        self._mpv.loadfile(source, "replace", **opts)

    def play(self) -> None:
        if self._pending_load is not None:
            src, _spaused, spos = self._pending_load
            self._pending_load = (src, False, spos)
            self._paused = False
            self._eof_reached = False
            return
        try:
            self._ensure_alive()
            self._eof_reached = False
            self._mpv.pause = False
        except Exception as exc:
            logger.debug("play error: %s", exc)

    def pause(self) -> None:
        if self._pending_load is not None:
            src, _spaused, spos = self._pending_load
            self._pending_load = (src, True, spos)
            self._paused = True
            return
        try:
            if not getattr(self._mpv, "core_shutdown", False):
                self._mpv.pause = True
        except Exception as exc:
            logger.debug("pause error: %s", exc)

    def toggle_pause(self) -> None:
        if self._pending_load is not None:
            src, spaused, spos = self._pending_load
            self._pending_load = (src, not spaused, spos)
            self._paused = not spaused
            return
        try:
            self._ensure_alive()
            self._mpv.pause = not bool(self._mpv.pause)
        except Exception as exc:
            logger.debug("toggle_pause error: %s", exc)

    def stop(self) -> None:
        self._pending_load = None
        self._pending_load_meta = None
        try:
            if not getattr(self._mpv, "core_shutdown", False):
                self._mpv.command("stop")
        except Exception as exc:
            logger.debug("stop error: %s", exc)

    def seek(self, position_s: float, relative: bool = False) -> None:
        self._eof_reached = False
        mode = "relative" if relative else "absolute"
        try:
            self._mpv.seek(float(position_s), reference=mode)
        except Exception as exc:
            logger.debug("Seek error: %s", exc)

    def frame_step(self, forward: bool = True) -> None:
        try:
            self._mpv.command("frame-step" if forward else "frame-back-step")
        except Exception as exc:
            logger.debug("Frame step error: %s", exc)

    def chapter_step(self, delta: int) -> None:
        try:
            cur = int(self._mpv.chapter or 0)
            self._mpv.chapter = max(0, cur + delta)
        except Exception:
            pass

    def cycle_ab_loop(self) -> str:
        """Cycle A-B loop: off -> set A -> set B -> off. Returns status message."""
        pos = self.time_pos
        if self._ab_a is None:
            self._ab_a = pos
            self._mpv.ab_loop_a = pos
            return f"A-B Loop: A = {pos:.1f}s"
        elif self._ab_b is None:
            if pos <= self._ab_a:
                return "A-B Loop: B must be after A"
            self._ab_b = pos
            self._mpv.ab_loop_b = pos
            return f"A-B Loop: {self._ab_a:.1f}s – {self._ab_b:.1f}s"
        else:
            self._ab_a = None
            self._ab_b = None
            self._mpv.ab_loop_a = "no"
            self._mpv.ab_loop_b = "no"
            return "A-B Loop: Off"

    def set_volume(self, vol: float) -> None:
        try:
            self._mpv.volume = max(0.0, min(130.0, float(vol)))
        except Exception:
            pass

    def get_volume(self) -> float:
        try:
            return float(self._mpv.volume or 0.0)
        except Exception:
            return 0.0

    def set_mute(self, muted: bool) -> None:
        self._mpv.mute = bool(muted)

    def is_muted(self) -> bool:
        return bool(self._mpv.mute)

    def set_speed(self, speed: float) -> None:
        self._mpv.speed = max(0.25, min(4.0, float(speed)))

    def set_audio_track(self, track_id: int | str) -> None:
        self._mpv.aid = track_id

    def add_external_audio(self, path: str) -> None:
        try:
            self._ensure_alive()
            self._mpv.audio_add(path, "select")
        except Exception as exc:
            logger.warning("Failed to add external audio %s: %s", path, exc)

    def get_audio_tracks(self) -> list[dict[str, Any]]:
        try:
            tl = self._mpv.track_list or []
            return [t for t in tl if t.get("type") == "audio"]
        except Exception:
            return []

    def get_current_audio_track_index(self) -> int:
        """Return 0-based index among audio tracks for ffmpeg `-map 0:a:N`."""
        try:
            aid = self._mpv.aid
            atracks = self.get_audio_tracks()
            for idx, t in enumerate(atracks):
                if t.get("id") == aid:
                    return idx
        except Exception:
            pass
        return 0

    def set_subtitle_track(self, track_id: int | str) -> None:
        self._mpv.sid = track_id

    def get_subtitle_tracks(self) -> list[dict[str, Any]]:
        try:
            tl = self._mpv.track_list or []
            return [t for t in tl if t.get("type") == "sub"]
        except Exception:
            return []

    def add_external_subtitle(self, path: str) -> None:
        self._mpv.sub_add(path, "select")

    def set_subtitle_visibility(self, visible: bool) -> None:
        self._mpv.sub_visibility = bool(visible)

    def set_subtitle_delay(self, seconds: float) -> None:
        self._mpv.sub_delay = float(seconds)

    def get_subtitle_delay(self) -> float:
        return float(self._mpv.sub_delay or 0.0)

    def set_subtitle_scale(self, size: int) -> None:
        self._mpv.sub_font_size = max(15, min(120, int(size)))

    def set_audio_delay(self, seconds: float) -> None:
        self._mpv.audio_delay = float(seconds)

    def get_audio_delay(self) -> float:
        return float(self._mpv.audio_delay or 0.0)

    def set_aspect_ratio(self, ratio: str) -> None:
        self._mpv.video_aspect_override = ratio

    def set_rotation(self, degrees: int) -> None:
        self._mpv.video_rotate = degrees % 360

    def set_zoom_fill(self, fill: bool) -> None:
        self._mpv.panscan = 1.0 if fill else 0.0

    def set_audio_device(self, device: str) -> None:
        try:
            self._mpv.audio_device = device or "auto"
        except Exception as exc:
            logger.debug("Failed to set audio device %s: %s", device, exc)

    def get_audio_devices(self) -> list[dict[str, str]]:
        try:
            devs = self._mpv.audio_device_list or []
            return [
                {"name": str(d.get("name", "")), "description": str(d.get("description", ""))}
                for d in devs
            ]
        except Exception:
            return []

    def take_screenshot(self, out_dir: Path) -> Path | None:
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._mpv.screenshot_directory = str(out_dir)
            self._mpv.command("screenshot", "video")
            # Return most recent png/jpg in out_dir
            files = sorted(out_dir.glob("mpv-shot*"), key=lambda p: p.stat().st_mtime, reverse=True)
            return files[0] if files else out_dir
        except Exception as exc:
            logger.warning("Screenshot failed: %s", exc)
            return None

    def show_osd_text(self, text: str, duration_ms: int = 2000) -> None:
        try:
            self._mpv.show_text(text, str(duration_ms))
        except Exception:
            pass

    def get_media_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        props = [
            "path", "filename", "media-title", "file-format", "duration",
            "video-codec", "width", "height", "container-fps", "video-bitrate",
            "audio-codec", "audio-bitrate", "audio-params", "track-list",
        ]
        for p in props:
            try:
                info[p] = getattr(self._mpv, p.replace("-", "_"))
            except Exception:
                info[p] = None
        return info

    def shutdown(self) -> None:
        self._pending_load = None
        self.detach_render_context()
        try:
            self._mpv.terminate()
        except Exception:
            pass
