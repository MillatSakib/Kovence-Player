"""Runtime SyncController driving DubAudioPlayer, DuckController, captions, holds, and slows."""

from __future__ import annotations

import logging
from typing import Literal

from PySide6.QtCore import QObject, QTimer, Signal

from ..config import AppConfig
from ..player.dub_audio_player import DubAudioPlayer
from ..player.ducking import DuckController
from ..player.mpv_backend import MpvBackend
from .pipeline import DubPipeline
from .planner import PlannerConfig, PlannerState, plan_segments
from .timeline import DubSegment, DubTimeline

logger = logging.getLogger(__name__)

DubState = Literal["off", "loading", "ready", "buffering", "degraded", "error"]


class SyncController(QObject):
    """Coordinates dub clip playback, holds/slows, ducking, captions, underruns, and seeks."""

    state_changed = Signal(str)          # DubState
    caption_changed = Signal(str, str)   # dst_text, src_text
    status_detail = Signal(float, float, float)  # ahead_s, tempo, lag_s
    toast_requested = Signal(str)
    buffering_changed = Signal(bool)
    status_message = Signal(str)         # concise reason shown in bottom status bar
    eof_completed = Signal()

    def __init__(
        self,
        cfg: AppConfig,
        mpv: MpvBackend,
        dub_player: DubAudioPlayer,
        duck: DuckController,
        timeline: DubTimeline,
        pipeline: DubPipeline,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._cfg = cfg
        self._mpv = mpv
        self._dub_player = dub_player
        self._duck = duck
        self._timeline = timeline
        self._pipeline = pipeline

        self._active: bool = False
        self._state: DubState = "off"
        self._user_speed: float = 1.0
        self._user_muted: bool = False
        self._speed_suspended: bool = False
        self._user_paused: bool = False
        self._holding_video: bool = False
        self._in_slow_zone: bool = False
        self._buffering: bool = False
        self._waiting_for_startup: bool = False
        self._eof_pending: bool = False

        self._queue: list[DubSegment] = []
        self._played_ids: set[int] = set()
        self._active_seg: DubSegment | None = None
        self._pending_clip: DubSegment | None = None
        self._pending_wait_since: float | None = None

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(40)  # 40 ms runtime tick (§8.5)
        self._tick_timer.timeout.connect(self._on_tick)

        self._caption_hide_timer = QTimer(self)
        self._caption_hide_timer.setSingleShot(True)
        self._caption_hide_timer.timeout.connect(lambda: self.caption_changed.emit("", ""))

        self._retry_timer = QTimer(self)
        self._retry_timer.setInterval(15000)  # 15 s background retry on Degraded (§8.6)
        self._retry_timer.timeout.connect(self._on_degraded_retry)

        self._timeline.segments_ready.connect(self._on_segments_ready)
        self._dub_player.finished.connect(self._on_dub_clip_finished)
        self._pipeline.network_degraded.connect(self._on_network_degraded)
        self._pipeline.startup_ready.connect(self._on_startup_ready)
        self._pipeline.error_occurred.connect(self._on_pipeline_error)

    @property
    def state(self) -> DubState:
        return self._state

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_eof_pending(self) -> bool:
        return self._eof_pending

    def is_waiting_for_chunk(self) -> bool:
        """True when dubbing is active and paused waiting for an audio chunk to arrive."""
        if not self._active:
            return False
        return self._waiting_for_startup or self._buffering or self._holding_video

    def is_internal_pause(self) -> bool:
        """True when video pause was initiated internally by SyncController (startup/hold/buffering/eof)."""
        return self._holding_video or self._buffering or self._waiting_for_startup or self._eof_pending

    def _set_state(self, st: DubState) -> None:
        if self._state != st:
            self._state = st
            self.state_changed.emit(st)

    def _effective_dub_volume(self) -> int:
        return max(0, min(150, int(round(self._cfg.player.volume * (self._cfg.dub.volume / 100.0)))))

    def _sync_original_mute(self) -> None:
        dub_running = self._active and not self._speed_suspended and not self._pipeline.is_degraded
        if dub_running:
            if self._cfg.dub.original_volume_during_speech == 0 and self._cfg.dub.original_volume_otherwise == 0:
                self._mpv.set_mute(True)
                self._mpv.set_volume(0.0)
            else:
                self._mpv.set_mute(self._user_muted)
        else:
            self._mpv.set_mute(self._user_muted)
            self._mpv.set_volume(self._cfg.player.volume)

    def set_user_volume(self, vol: int) -> None:
        self._cfg.player.volume = max(0, min(130, int(vol)))
        self._duck.set_user_volume(self._cfg.player.volume)
        self._dub_player.set_volume(self._effective_dub_volume())

    def set_user_mute(self, muted: bool) -> None:
        self._user_muted = bool(muted)
        self._dub_player.set_mute(self._user_muted)
        self._sync_original_mute()

    def update_config(self, cfg: AppConfig) -> None:
        self._cfg = cfg
        self._duck.configure(
            cfg.player.volume,
            cfg.dub.original_volume_during_speech,
            cfg.dub.original_volume_otherwise,
            dub_active=self._active and not self._speed_suspended and not self._pipeline.is_degraded,
        )
        self._dub_player.set_volume(self._effective_dub_volume())
        self._sync_original_mute()
        self._replan_remaining()

    def start_for_media(self, file_path: str, duration: float, start_pos: float, audio_track: int) -> None:
        self._active = True
        self._played_ids.clear()
        self._queue.clear()
        self._active_seg = None
        self._pending_clip = None
        self._holding_video = False
        self._in_slow_zone = False
        self._buffering = False
        self._eof_pending = False
        self._user_paused = False
        self._waiting_for_startup = True
        self._user_speed = self._mpv.speed
        self._speed_suspended = self._user_speed > 2.0

        self._set_state("loading")
        self._dub_player.set_volume(self._effective_dub_volume())
        self._dub_player.set_mute(self._user_muted)
        self._duck.configure(
            self._cfg.player.volume,
            self._cfg.dub.original_volume_during_speech,
            self._cfg.dub.original_volume_otherwise,
            dub_active=not self._speed_suspended,
        )
        self._sync_original_mute()
        self._pipeline.start(file_path, duration, start_pos=start_pos, audio_track=audio_track)
        if not self._tick_timer.isActive():
            self._tick_timer.start()

    def stop(self) -> None:
        self._active = False
        self._tick_timer.stop()
        self._retry_timer.stop()
        self._caption_hide_timer.stop()
        self._dub_player.stop()
        self._pipeline.stop()
        self._queue.clear()
        self._active_seg = None
        self._pending_clip = None
        self._holding_video = False
        self._eof_pending = False
        if self._in_slow_zone:
            self._in_slow_zone = False
            self._mpv.set_speed(self._user_speed)
        self._buffering = False
        self._waiting_for_startup = False
        self._eof_pending = False
        self._duck.reset()
        self._sync_original_mute()
        self.caption_changed.emit("", "")
        self.buffering_changed.emit(False)
        self._set_state("off")

    def reanchor(self, file_path: str, duration: float, audio_track: int) -> None:
        """Re-anchor pipeline at playhead: keep current clip and persistent cache."""
        if not self._active:
            return
        pos = self._mpv.time_pos
        keep_before = self._active_seg.src_end if self._active_seg else pos
        self._queue = self._timeline.registry.get_ready_from(pos)
        self._pending_clip = None
        self._holding_video = False
        self._pipeline.start(
            file_path,
            duration,
            start_pos=max(pos, keep_before),
            audio_track=audio_track,
            keep_existing_before=keep_before,
        )

    def handle_seek(self, target_pos: float, file_path: str, duration: float, audio_track: int) -> bool:
        """
        Handle user seek. Returns True if seek is inside ready region (instant),
        False if outside (requires loading overlay & video pause).
        """
        if not self._active:
            return True

        self._dub_player.stop()
        self._active_seg = None
        self._pending_clip = None
        self._holding_video = False
        self._eof_pending = False
        if self._in_slow_zone:
            self._in_slow_zone = False
            self._mpv.set_speed(self._user_speed)
        self.caption_changed.emit("", "")

        # Check in-memory Registry first for instant seek hit
        ready_segs = self._timeline.registry.get_ready_from(target_pos)
        if ready_segs and (self._timeline.is_inside_ready_region(target_pos) or self._timeline.is_finished):
            self._played_ids = {s.id for s in self._timeline.registry.get_all_ready() if s.src_end <= target_pos}
            self._queue = list(ready_segs)
            self._replan_remaining(from_pos=target_pos)
            self._pipeline.update_playhead(target_pos)
            self._buffering = False
            self._waiting_for_startup = False
            self._set_state("ready")
            self.status_message.emit("Dubbing active (cached)")
            return True
        else:
            self._queue.clear()
            self._played_ids.clear()
            self._user_paused = False
            self._waiting_for_startup = True
            self._set_state("loading")
            self._pause_video_internally("Loading dubbed segment…")
            self._pipeline.start(file_path, duration, start_pos=target_pos, audio_track=audio_track, keep_existing_before=target_pos)
            return False

    def handle_user_pause(self, paused: bool) -> None:
        self._user_paused = paused
        if not self._active:
            return
        if paused:
            self._holding_video = False
            self._dub_player.pause()
        else:
            self._holding_video = False
            if not self._buffering and not self._waiting_for_startup:
                self._dub_player.resume()

    def handle_user_speed_change(self, new_speed: float) -> None:
        self._user_speed = max(0.25, float(new_speed))
        if not self._active:
            return
        if self._user_speed > 2.0 and not self._speed_suspended:
            self._speed_suspended = True
            self._dub_player.stop()
            self._duck.configure(
                self._cfg.player.volume,
                self._cfg.dub.original_volume_during_speech,
                self._cfg.dub.original_volume_otherwise,
                dub_active=False,
            )
            self.toast_requested.emit("dub.speed_suspended")
        elif self._user_speed <= 2.0 and self._speed_suspended:
            self._speed_suspended = False
            self._duck.configure(
                self._cfg.player.volume,
                self._cfg.dub.original_volume_during_speech,
                self._cfg.dub.original_volume_otherwise,
                dub_active=True,
            )
            self._replan_remaining()
            self.toast_requested.emit("dub.speed_resumed")
        elif not self._speed_suspended:
            self._replan_remaining()

    def handle_eof(self) -> bool:
        """Return True if dubbing still has a clip playing or queued and EOF should wait."""
        if not self._active:
            return False
        has_remaining = (
            not self._dub_player.is_idle
            or self._pending_clip is not None
            or bool(self._queue)
            or not self._timeline.is_finished
        )
        if has_remaining:
            self._eof_pending = True
            # If idle and there are clips ready in queue, start next clip immediately
            if self._dub_player.is_idle and self._queue:
                nxt = self._queue[0]
                self._pending_clip = None
                self._pending_wait_since = None
                self._start_clip(nxt)
            return True
        return False

    def _planner_cfg(self) -> PlannerConfig:
        return PlannerConfig(
            max_audio_speed=self._cfg.dub.max_audio_speed,
            overflow_strategy=self._cfg.dub.overflow_strategy,
            sync_tolerance=self._cfg.dub.sync_tolerance_seconds,
            min_video_speed=self._cfg.dub.min_video_speed,
        )

    def _replan_remaining(self, from_pos: float | None = None) -> None:
        if not self._active:
            return
        pos = from_pos if from_pos is not None else self._mpv.time_pos
        all_ready = [
            s for s in self._timeline.get_from(pos - 0.1)
            if s.status == "ready" and s.clip_path is not None and s.id not in self._played_ids
            and (self._active_seg is None or s.id != self._active_seg.id)
        ]
        st = PlannerState(audio_free=pos / max(0.1, self._user_speed), prev_start=pos / max(0.1, self._user_speed))
        if self._active_seg and self._active_seg.plan:
            rem = float(self._active_seg.clip_duration or 0.0) / max(0.5, self._active_seg.plan.tempo)
            st.audio_free = max(st.audio_free, self._active_seg.plan.start + rem)
            st.prev_start = self._active_seg.plan.start

        plan_segments(all_ready, st, self._planner_cfg(), user_speed=self._user_speed)
        self._queue = all_ready

    def _on_segments_ready(self, segs: list[DubSegment]) -> None:
        if not self._active:
            return
        newly_ready = [
            s for s in segs
            if s.status == "ready" and s.clip_path is not None and s.id not in self._played_ids
        ]
        if not newly_ready:
            if self._eof_pending and self._dub_player.is_idle and not self._queue and self._timeline.is_finished:
                self._eof_pending = False
                self.eof_completed.emit()
            return

        # Replan the unplayed queue incrementally
        existing_ids = {s.id for s in self._queue}
        for s in newly_ready:
            if s.id not in existing_ids:
                self._queue.append(s)
        self._queue.sort(key=lambda s: s.src_start)
        self._replan_remaining()

        # If waiting for chunk (startup or buffering) and we now have a playable clip in queue:
        if (self._waiting_for_startup or self._buffering) and self._queue:
            self._waiting_for_startup = False
            self._buffering = False
            self.buffering_changed.emit(False)
            self._set_state("ready")
            self.status_message.emit("Dubbing active")
            self._mpv.play()
            if self._dub_player.is_idle:
                nxt = self._queue[0]
                self._pending_clip = None
                self._pending_wait_since = None
                self._start_clip(nxt)

        # If waiting at EOF and engine is idle, start next clip immediately
        if self._eof_pending and self._dub_player.is_idle and self._queue:
            nxt = self._queue[0]
            self._pending_clip = None
            self._pending_wait_since = None
            self._start_clip(nxt)

    def _pause_video_internally(self, reason: str) -> None:
        self.status_message.emit(reason)
        self._mpv.pause()

    def _on_startup_ready(self, gen: int) -> None:
        if not self._active or gen != self._pipeline.generation:
            return
        self._waiting_for_startup = False
        if not self._pipeline.is_degraded:
            self._set_state("ready")
            self.status_message.emit("Dubbing active")
        self._mpv.play()

    def _on_network_degraded(self, degraded: bool, reason: str) -> None:
        if not self._active:
            return
        if degraded:
            self._set_state("degraded")
            self.status_message.emit(f"Offline/API fallback ({reason[:80]})")
            self._duck.configure(
                self._cfg.player.volume,
                self._cfg.dub.original_volume_during_speech,
                self._cfg.dub.original_volume_otherwise,
                dub_active=False,
            )
            if not self._retry_timer.isActive():
                self._retry_timer.start()
        else:
            self._retry_timer.stop()
            self._set_state("ready")
            self._duck.configure(
                self._cfg.player.volume,
                self._cfg.dub.original_volume_during_speech,
                self._cfg.dub.original_volume_otherwise,
                dub_active=not self._speed_suspended,
            )

    def _on_degraded_retry(self) -> None:
        if not self._active or not self._pipeline.is_degraded:
            self._retry_timer.stop()
            return
        # Re-anchor at current playhead to retry failed segments
        pos = self._mpv.time_pos
        self.reanchor(self._pipeline._file_path, self._pipeline._duration, self._pipeline._audio_track)
        logger.info("Retrying dubbed segments after network degraded at %.1fs", pos)

    def _on_pipeline_error(self, msg: str) -> None:
        if self._active:
            self._set_state("error")
            self.status_message.emit(f"Dubbing error: {msg}")
            self.toast_requested.emit(msg)

    def _on_dub_clip_finished(self, seg_id: int) -> None:
        if not self._active:
            return
        if self._active_seg and self._active_seg.id == seg_id:
            self._active_seg = None
        self._caption_hide_timer.start(300)  # hide +0.3s after clip ends (§8.5.10)

        # If holding video or a clip was waiting for engine to become idle, start it immediately
        if self._holding_video:
            self._holding_video = False
            self.status_message.emit("Dubbing active")
            if not self._user_paused:
                self._mpv.play()

        if self._pending_clip is not None:
            nxt = self._pending_clip
            self._pending_clip = None
            self._pending_wait_since = None
            self._start_clip(nxt)
        elif self._queue and self._eof_pending:
            nxt = self._queue[0]
            self._start_clip(nxt)
        elif self._eof_pending and self._dub_player.is_idle and not self._queue and self._timeline.is_finished:
            self._eof_pending = False
            self.eof_completed.emit()

    def _start_clip(self, seg: DubSegment) -> None:
        if seg.clip_path is None or seg.plan is None:
            return
        self._active_seg = seg
        self._played_ids.add(seg.id)
        if seg in self._queue:
            self._queue.remove(seg)
        self._caption_hide_timer.stop()
        self._dub_player.play(seg.id, seg.clip_path, tempo=seg.plan.tempo, volume=self._effective_dub_volume())

        dst = seg.dst_text if self._cfg.dub.show_dub_captions else ""
        src = seg.src_text if self._cfg.dub.show_source_captions else ""
        self.caption_changed.emit(dst or "", src or "")

    def _on_tick(self) -> None:
        if not self._active or self._waiting_for_startup or self._speed_suspended:
            return

        media_pos = self._mpv.time_pos
        self._pipeline.update_playhead(media_pos)
        ready_until = self._timeline.ready_until
        barrier = self._timeline.barrier_position()
        ahead = max(0.0, barrier - media_pos)

        # Safety recovery: if video was held for dub sync and dub engine is now idle, resume immediately
        if self._holding_video and self._dub_player.is_idle:
            self._holding_video = False
            self.status_message.emit("Dubbing active")
            if not self._user_paused:
                self._mpv.play()
            if self._pending_clip is not None:
                nxt = self._pending_clip
                self._pending_clip = None
                self._pending_wait_since = None
                self._start_clip(nxt)

        # 1. Underrun / Buffering hysteresis with Hard Synchronization Barrier
        has_playable_ahead = bool(self._queue) and (self._queue[-1].src_end - media_pos) >= 2.0
        if not self._timeline.is_finished:
            if (
                not self._buffering
                and not has_playable_ahead
                and media_pos >= barrier - 0.20
                and barrier < self._pipeline._duration - 0.5
            ):
                self._buffering = True
                self._set_state("buffering")
                self.buffering_changed.emit(True)
                self._pause_video_internally(
                    f"Buffering: waiting for dub audio at {media_pos:.1f}s"
                )
                return
            if self._buffering:
                if (
                    ahead >= float(self._cfg.dub.resume_lookahead_seconds)
                    or has_playable_ahead
                    or self._timeline.is_finished
                ):
                    self._buffering = False
                    self._set_state("ready")
                    self.buffering_changed.emit(False)
                    self.status_message.emit("Dubbing active")
                    if not self._user_paused:
                        self._mpv.play()
                else:
                    return

        if self._mpv.is_paused and not self._holding_video and not self._eof_pending:
            return

        # EOF playback driver
        if self._eof_pending:
            if self._dub_player.is_idle:
                if self._queue:
                    nxt = self._queue[0]
                    self._pending_clip = None
                    self._pending_wait_since = None
                    self._start_clip(nxt)
                elif self._pending_clip is not None:
                    nxt = self._pending_clip
                    self._pending_clip = None
                    self._pending_wait_since = None
                    self._start_clip(nxt)
                elif self._timeline.is_finished:
                    self._eof_pending = False
                    self.eof_completed.emit()
                    return

        offset_s = self._cfg.dub.audio_offset_ms / 1000.0

        # 2. Slow-video zone check (§8.5.4)
        slow_active = False
        for seg in self._queue[:3]:
            if seg.plan and seg.plan.slow:
                sl = seg.plan.slow
                if (sl.from_t * self._user_speed) <= media_pos <= (sl.to_t * self._user_speed):
                    slow_active = True
                    target_spd = self._user_speed * sl.factor
                    if not self._in_slow_zone or abs(self._mpv.speed - target_spd) > 0.02:
                        self._in_slow_zone = True
                        self._mpv.set_speed(target_spd)
                        self.status_message.emit(f"Syncing: slowing video to {target_spd:.2f}×")
                    break
        if self._in_slow_zone and not slow_active:
            self._in_slow_zone = False
            self._mpv.set_speed(self._user_speed)
            self.status_message.emit("Dubbing active")

        # 3. Trigger / Hold / Reactive safety net (§8.5.2, 8.5.3, 8.5.5)
        if self._queue:
            nxt = self._queue[0]
            if nxt.plan is not None:
                trigger_pos = nxt.plan.start * self._user_speed + offset_s
                if media_pos >= trigger_pos:
                    if self._dub_player.is_idle:
                        self._pending_clip = None
                        self._pending_wait_since = None
                        self._start_clip(nxt)
                    else:
                        if nxt.plan.hold > 0.0 and not self._holding_video:
                            self._holding_video = True
                            self._pending_clip = nxt
                            self._pause_video_internally(
                                f"Sync hold ({nxt.plan.hold:.1f}s): waiting for current sentence to finish"
                            )
                        elif self._pending_clip is None or self._pending_clip.id != nxt.id:
                            self._pending_clip = nxt
                            self._pending_wait_since = media_pos
                        elif (
                            self._pending_wait_since is not None
                            and (media_pos - self._pending_wait_since) > (self._cfg.dub.sync_tolerance_seconds + 0.5)
                            and self._cfg.dub.overflow_strategy != "none"
                            and not self._holding_video
                        ):
                            # Reactive safety net (§8.5.5)
                            self._holding_video = True
                            self._pause_video_internally(
                                "Sync hold: dubbing lagged behind threshold, waiting for clip"
                            )

        # 4. Auto-ducking (§8.5.9 & §8.6)
        span = self._timeline.get_active_speech_span(media_pos, pad=0.15)
        is_failed_span = (
            span is not None
            and span.status == "failed"
            and self._cfg.dub.fallback_to_original_on_failure
        )
        should_duck = (
            not is_failed_span
            and (not self._dub_player.is_idle or (span is not None and span.status == "ready"))
        )
        self._duck.set_ducked(should_duck)

        # 5. Status detail for chip tooltip
        cur_tempo = self._active_seg.plan.tempo if (self._active_seg and self._active_seg.plan) else 1.0
        cur_lag = max(0.0, media_pos - (self._active_seg.src_start if self._active_seg else media_pos))
        self.status_detail.emit(ahead, cur_tempo, cur_lag)
