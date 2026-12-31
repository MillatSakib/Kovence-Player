"""Runtime SyncController driving DubAudioPlayer, DuckController, captions, holds, and slows."""

from __future__ import annotations

import inspect
import logging
import math
import time
from typing import Literal

from PySide6.QtCore import QObject, QTimer, Signal

from ..config import AppConfig
from ..player.dub_audio_player import DubAudioPlayer
from ..player.ducking import DuckController
from ..player.mpv_backend import MpvBackend
from .pipeline import DubPipeline
from .planner import (
    PlannerConfig,
    PlannerState,
    SmoothSpeedController,
    compute_mid_clip_seek_offset,
    plan_active_transition,
    plan_segments,
)
from .timeline import DubSegment, DubTimeline

logger = logging.getLogger(__name__)

DubState = Literal["off", "loading", "ready", "buffering", "degraded", "error"]


class SyncController(QObject):
    """Coordinates dub clip playback, holds/slows, ducking, captions, underruns, and seeks."""

    state_changed = Signal(str)          # DubState
    caption_changed = Signal(str, str)   # dst_text, src_text
    caption_progress_changed = Signal(float)  # normalized [0.0..1.0] progress within active caption
    status_detail = Signal(float, float, float)  # ahead_s, tempo, lag_s
    toast_requested = Signal(str)
    buffering_changed = Signal(bool)
    status_message = Signal(str)         # concise reason shown in bottom status bar
    eof_completed = Signal()

    _EOF_STALL_TIMEOUT_S = 25.0
    _EOF_CLIP_STALL_TIMEOUT_S = 15.0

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
        self._eof_last_progress_ts: float = 0.0
        self._eof_progress_sig: tuple | None = None
        self._user_paused_at_eof_zone: bool = False

        self._queue: list[DubSegment] = []
        self._played_ids: set[int] = set()
        self._active_seg: DubSegment | None = None
        self._pending_clip: DubSegment | None = None
        self._pending_wait_since: float | None = None
        self._pending_seek_pos: float | None = None
        self._pending_seek_ts: float = 0.0
        self._last_pipeline_pos: float = -10.0
        self._last_detail_key: tuple[int, float, float] | None = None
        self._last_caption_progress: float = -1.0
        self._pending_clip_offsets: dict[int, float] = {}
        self._last_tempo_tick_ts: float | None = None
        self._last_retarget_ts: float = 0.0
        self._last_applied_tempo: float = 1.0
        self._last_applied_tempo_seg_id: int | None = None
        self._speed_ctrl = SmoothSpeedController()

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(40)  # 40 ms runtime tick (§8.5)
        self._tick_timer.timeout.connect(self._on_tick)

        self._caption_hide_timer = QTimer(self)
        self._caption_hide_timer.setSingleShot(True)
        self._caption_hide_timer.timeout.connect(self._on_caption_hide_timeout)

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
        self._duck.set_user_mute(self._user_muted)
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
        if not self._active:
            return
        if cfg.dub.overflow_strategy == "none":
            if self._holding_video:
                self._holding_video = False
                if not self._user_paused:
                    self._mpv.play()
            if self._in_slow_zone:
                self._in_slow_zone = False
                self._mpv.set_speed(self._user_speed)
        self._replan_remaining()
        self._sync_active_clip_tempo(self._effective_media_pos())
        self.refresh_active_caption()

    def refresh_active_caption(self) -> None:
        """Immediately re-emit the active clip's caption using current dub/source visibility flags."""
        if not self._active or self._active_seg is None:
            return
        seg = self._active_seg
        dst = (seg.dst_text or "") if self._cfg.dub.show_dub_captions else ""
        src = (seg.src_text or "") if self._cfg.dub.show_source_captions else ""
        self.caption_changed.emit(dst, src)

    def start_for_media(self, file_path: str, duration: float, start_pos: float, audio_track: int) -> None:
        self._active = True
        self._played_ids.clear()
        self._queue.clear()
        self._active_seg = None
        self._pending_clip = None
        self._pending_seek_pos = max(0.0, float(start_pos))
        self._pending_seek_ts = time.monotonic()
        self._last_pipeline_pos = -10.0
        self._last_detail_key = None
        self._pending_clip_offsets.clear()
        self._last_tempo_tick_ts = None
        self._last_retarget_ts = 0.0
        self._last_applied_tempo = 1.0
        self._last_applied_tempo_seg_id = None
        self._speed_ctrl.reset(
            base_rate=1.0,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            max_audio_speed=self._cfg.dub.max_audio_speed,
        )
        self._holding_video = False
        self._in_slow_zone = False
        self._buffering = False
        self._clear_eof_state()
        self._user_paused = False
        self._waiting_for_startup = True
        self._retry_timer.stop()
        try:
            spd_raw = float(self._mpv.speed or 1.0)
        except (TypeError, ValueError):
            spd_raw = 1.0
        self._user_speed = max(0.25, min(4.0, spd_raw if math.isfinite(spd_raw) else 1.0))
        self._speed_suspended = False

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

    def stop(self, *, save_state: bool = True) -> None:
        self._active = False
        self._tick_timer.stop()
        self._retry_timer.stop()
        self._caption_hide_timer.stop()
        self._dub_player.stop()
        self._pipeline.stop(save_state=save_state)
        self._queue.clear()
        self._played_ids.clear()
        self._active_seg = None
        self._pending_clip = None
        self._pending_seek_pos = None
        self._pending_seek_ts = 0.0
        self._last_pipeline_pos = -10.0
        self._last_detail_key = None
        self._pending_clip_offsets.clear()
        self._last_tempo_tick_ts = None
        self._last_retarget_ts = 0.0
        self._last_applied_tempo = 1.0
        self._last_applied_tempo_seg_id = None
        self._speed_ctrl.reset(
            base_rate=1.0,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            max_audio_speed=self._cfg.dub.max_audio_speed,
        )
        self._holding_video = False
        self._clear_eof_state()
        if self._in_slow_zone:
            self._in_slow_zone = False
            self._mpv.set_speed(self._user_speed)
        self._buffering = False
        self._waiting_for_startup = False
        self._duck.reset()
        self._sync_original_mute()
        self._last_caption_progress = -1.0
        self._pending_clip_offsets.clear()
        self._last_tempo_tick_ts = None
        self._last_retarget_ts = 0.0
        self._last_applied_tempo = 1.0
        self._last_applied_tempo_seg_id = None
        self._speed_ctrl.reset(
            base_rate=1.0,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            max_audio_speed=self._cfg.dub.max_audio_speed,
        )
        self.caption_changed.emit("", "")
        self.buffering_changed.emit(False)
        self._set_state("off")

    def reanchor(self, file_path: str, duration: float, audio_track: int) -> None:
        """Re-anchor pipeline at playhead: keep current clip and persistent cache."""
        if not self._active:
            return
        pos = self._effective_media_pos()
        keep_before = self._active_seg.src_end if self._active_seg else pos
        self._replan_remaining(from_pos=pos)
        self._pending_clip = None
        self._holding_video = False
        self._pipeline.start(
            file_path,
            duration,
            start_pos=max(pos, keep_before),
            audio_track=audio_track,
            keep_existing_before=keep_before,
        )

    def _effective_media_pos(self) -> float:
        """
        Return the best current media position, shielding against stale async mpv.time_pos
        immediately after a seek (e.g. dragging from 180s to 0s before mpv's property observer fires).
        """
        raw_pos = float(self._mpv.time_pos)
        if self._pending_seek_pos is not None:
            age = time.monotonic() - self._pending_seek_ts
            timeout = 5.0 if self._waiting_for_startup else 1.5
            if abs(raw_pos - self._pending_seek_pos) <= 2.0 or age >= timeout:
                self._pending_seek_pos = None
            else:
                return self._pending_seek_pos
        return raw_pos

    def handle_seek(self, target_pos: float, file_path: str, duration: float, audio_track: int) -> bool:
        """
        Handle user seek. Returns True if seek is inside ready region (instant),
        False if outside (requires loading overlay & video pause).
        """
        if not self._active:
            return True

        target_pos = max(0.0, float(target_pos))
        was_internally_paused = self.is_internal_pause() or bool(getattr(self._mpv, "is_eof", False))

        self._dub_player.stop()
        self._active_seg = None
        self._pending_clip = None
        self._pending_wait_since = None
        self._holding_video = False
        self._clear_eof_state()
        if self._in_slow_zone:
            self._in_slow_zone = False
            self._mpv.set_speed(self._user_speed)
        self._last_caption_progress = -1.0
        self._pending_clip_offsets.clear()
        self._last_tempo_tick_ts = None
        self._last_retarget_ts = 0.0
        self._last_applied_tempo = 1.0
        self._last_applied_tempo_seg_id = None
        self._speed_ctrl.reset(
            base_rate=1.0,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            max_audio_speed=self._cfg.dub.max_audio_speed,
        )
        self.caption_changed.emit("", "")

        # Guard async mpv.time_pos against stale pre-seek values (e.g. 180s after seeking to 0s)
        self._pending_seek_pos = target_pos
        self._pending_seek_ts = time.monotonic()

        at_end = duration > 0.0 and target_pos >= duration - 0.5
        in_ready_window = at_end or self._timeline.is_inside_ready_region(target_pos) or self._timeline.is_finished
        in_covered_ledger = (
            not in_ready_window
            and isinstance(self._pipeline, DubPipeline)
            and self._pipeline.is_position_covered(target_pos)
        )

        if in_ready_window or in_covered_ledger:
            if in_covered_ledger:
                # Target was backfilled in coverage ledger outside current [window_start, ready_until]:
                # reposition timeline window cleanly while preserving all ready clips and continuing gaps.
                self._pipeline.start(
                    file_path,
                    duration,
                    start_pos=target_pos,
                    audio_track=audio_track,
                    keep_existing_before=target_pos,
                )
            self._played_ids = {s.id for s in self._timeline.registry.get_all_ready() if s.src_end <= target_pos}
            offset_s = self._cfg.dub.audio_offset_ms / 1000.0
            zone_target = target_pos - offset_s
            for s in self._timeline.get_from(max(0.0, target_pos - 0.1)):
                if s.status != "ready" or not s.has_audio() or s.id in self._played_ids:
                    continue
                if s.src_start < zone_target < s.src_end:
                    clip_off = compute_mid_clip_seek_offset(
                        s.src_start,
                        s.src_end,
                        float(s.clip_duration or 0.0),
                        zone_target,
                        s.dst_text or "",
                    )
                    if clip_off is None:
                        self._played_ids.add(s.id)
                    elif clip_off > 0.05:
                        self._pending_clip_offsets[s.id] = clip_off
            self._replan_remaining(from_pos=target_pos)
            self._pipeline.update_playhead(target_pos)
            self._buffering = False
            self._waiting_for_startup = False
            self.buffering_changed.emit(False)
            self._set_state("ready")
            self.status_message.emit("Dubbing active (cached)")
            if was_internally_paused:
                self._user_paused = False
                self._mpv.play()
            return True
        else:
            self._queue.clear()
            self._played_ids.clear()
            self._buffering = False
            self._user_paused = False
            self._waiting_for_startup = True
            self.buffering_changed.emit(False)
            self._set_state("loading")
            self._pause_video_internally("Loading dubbed segment…")
            self._pipeline.start(
                file_path,
                duration,
                start_pos=target_pos,
                audio_track=audio_track,
                keep_existing_before=target_pos,
            )
            return False

    def handle_user_pause(self, paused: bool) -> None:
        if paused and self._active and (self._eof_pending or bool(getattr(self._mpv, "is_eof", False))):
            # Never pause trailing dub playback at EOF (would deadlock playlist auto-advance).
            logger.debug(
                "Ignoring pause=True at EOF in handle_user_pause (eof_pending=%s, mpv_eof=%s)",
                self._eof_pending,
                bool(getattr(self._mpv, "is_eof", False)),
            )
            return
        self._user_paused = paused
        if paused:
            dur = float(getattr(self._pipeline, "_duration", 0.0) or 0.0)
            self._user_paused_at_eof_zone = dur > 1.0 and self._effective_media_pos() >= dur - 0.75
        else:
            self._user_paused_at_eof_zone = False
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
        try:
            raw_spd = float(new_speed)
        except (TypeError, ValueError):
            return
        if not math.isfinite(raw_spd):
            return
        self._user_speed = max(0.25, min(4.0, raw_spd))
        if not self._active:
            return
        # Keep dubbing and all 1x sync/buffering/ducking rules active across the full 0.25x..4.0x range.
        self._speed_suspended = False
        self._duck.configure(
            self._cfg.player.volume,
            self._cfg.dub.original_volume_during_speech,
            self._cfg.dub.original_volume_otherwise,
            dub_active=not self._pipeline.is_degraded,
        )
        self._sync_original_mute()
        eff_floor, eff_max, base_pace = SmoothSpeedController._effective_bounds(
            self._user_speed,
            self._cfg.dub.min_audio_speed,
            self._cfg.dub.max_audio_speed,
        )
        self._speed_ctrl.reset(
            base_rate=base_pace,
            min_audio_speed=eff_floor,
            max_audio_speed=eff_max,
        )
        if self._active_seg is not None and not self._dub_player.is_idle:
            seeded = self._speed_ctrl.seed_pace(
                base_pace,
                user_speed=self._user_speed,
                min_audio_speed=self._cfg.dub.min_audio_speed,
                max_audio_speed=self._cfg.dub.max_audio_speed,
            )
            if self._active_seg.plan is not None:
                self._active_seg.plan.tempo = seeded
            self._last_applied_tempo = seeded
            self._last_applied_tempo_seg_id = self._active_seg.id
            self._last_retarget_ts = 0.0
            self._last_tempo_tick_ts = time.monotonic()
            set_tempo_fn = getattr(self._dub_player, "set_tempo", None)
            if callable(set_tempo_fn):
                set_tempo_fn(seeded)
        self._replan_remaining()
        if self._in_slow_zone and self._active_seg is None and not self._queue:
            self._in_slow_zone = False
            self._mpv.set_speed(self._user_speed)

    def _clear_eof_state(self) -> None:
        self._eof_pending = False
        self._eof_last_progress_ts = 0.0
        self._eof_progress_sig = None
        self._user_paused_at_eof_zone = False

    def _current_eof_progress_sig(self) -> tuple:
        pos_fn = getattr(self._dub_player, "audio_position", None)
        audio_pos = pos_fn() if callable(pos_fn) else None
        pos_key = round(float(audio_pos), 1) if (audio_pos is not None and math.isfinite(float(audio_pos))) else -1.0
        cur_seg = getattr(self._dub_player, "current_seg_id", None)
        return (
            round(float(getattr(self._timeline, "ready_until", 0.0) or 0.0), 2),
            round(float(getattr(self._timeline, "asr_until", 0.0) or 0.0), 2),
            int(getattr(self._timeline, "segment_count", 0) or 0),
            cur_seg,
            pos_key,
            bool(getattr(self._dub_player, "is_paused", False)),
        )

    def _arm_eof_pending(self) -> None:
        self._eof_pending = True
        self._eof_last_progress_ts = time.monotonic()
        self._eof_progress_sig = self._current_eof_progress_sig()

    def _finish_eof_pending(self) -> None:
        logger.info("EOF completed; releasing video for playlist advance.")
        self._clear_eof_state()
        self.eof_completed.emit()

    def handle_eof(self) -> bool:
        """Return True if dubbing still has a clip playing or queued and EOF should wait."""
        if not self._active or self._speed_suspended:
            return False
        has_remaining = (
            not self._dub_player.is_idle
            or self._pending_clip is not None
            or bool(self._queue)
            or not self._timeline.is_forward_finished
        )
        if has_remaining:
            if self._buffering:
                self._buffering = False
                self.buffering_changed.emit(False)
            self._holding_video = False
            self._waiting_for_startup = False
            # If keep_open emitted pause=True right before eof-reached=True (or paused right at EOF),
            # resume the trailing dub clip so it finishes cleanly instead of deadlocking EOF forever.
            if self._user_paused_at_eof_zone:
                self._user_paused = False
                self._user_paused_at_eof_zone = False
            if not self._dub_player.is_idle and getattr(self._dub_player, "is_paused", False):
                logger.info("EOF reached while trailing dub clip was paused; auto-resuming dub clip.")
                self._user_paused = False
                self._dub_player.resume()
            self._arm_eof_pending()
            logger.info(
                "EOF pending (dub_idle=%s, queue=%d, pending_clip=%s, forward_done=%s)",
                self._dub_player.is_idle,
                len(self._queue),
                self._pending_clip is not None,
                self._timeline.is_forward_finished,
            )
            # If idle and there are clips ready in queue, start next clip immediately
            if self._dub_player.is_idle and self._queue:
                nxt = self._queue[0]
                self._pending_clip = None
                self._pending_wait_since = None
                self._start_clip(nxt)
            return True
        logger.info("EOF reached with no remaining dub work; advancing immediately.")
        return False

    def _effective_hold_threshold(self) -> float:
        base_tol = float(self._cfg.dub.sync_tolerance_seconds)
        if self._cfg.dub.overflow_strategy in ("pause_video", "slow_video"):
            return max(base_tol, float(getattr(self._cfg.dub, "max_drift_seconds", 5.0)) + 2.5)
        return base_tol

    def _planner_cfg(self) -> PlannerConfig:
        # Unify planner hold/slow threshold with SmoothSpeedController's max_drift window
        # so plan_segments() never triggers premature hard pauses at sync_tolerance (2.0s)
        # before the user's max_drift_seconds (5.0s) smooth window finishes recalibrating.
        return PlannerConfig(
            max_audio_speed=self._cfg.dub.max_audio_speed,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            inter_sentence_gap=self._cfg.dub.inter_sentence_gap_seconds,
            max_bridge_gap=self._cfg.dub.max_bridge_gap_seconds,
            overflow_strategy=self._cfg.dub.overflow_strategy,
            sync_tolerance=self._effective_hold_threshold(),
            max_drift=self._cfg.dub.max_drift_seconds,
            min_video_speed=self._cfg.dub.min_video_speed,
            max_video_speed=self._cfg.dub.max_video_speed,
        )

    def _replan_remaining(self, from_pos: float | None = None) -> None:
        if not self._active:
            return
        pos = from_pos if from_pos is not None else self._effective_media_pos()
        spd = max(0.1, self._user_speed)
        cur_wall = pos / spd
        all_ready = [
            s for s in self._timeline.get_from(pos - 0.1)
            if s.status == "ready" and s.has_audio() and s.id not in self._played_ids
            and (self._active_seg is None or s.id != self._active_seg.id)
        ]
        cfg = self._planner_cfg()
        st = PlannerState(audio_free=cur_wall, prev_start=cur_wall, win_floor=cur_wall)
        rem_wall_fn = getattr(self._dub_player, "remaining_wall_seconds", None)
        active_rem = rem_wall_fn() if callable(rem_wall_fn) else None
        if self._active_seg and self._active_seg.plan and all_ready:
            plan_active_transition(
                cur_wall,
                self._active_seg,
                all_ready[0],
                st,
                cfg,
                user_speed=spd,
                active_remaining_wall=active_rem,
            )
        elif self._active_seg and self._active_seg.plan:
            gap = max(0.02, float(self._cfg.dub.inter_sentence_gap_seconds))
            if active_rem is not None:
                st.audio_free = max(st.audio_free, cur_wall + max(0.0, active_rem) + gap)
            else:
                rem = float(self._active_seg.clip_duration or 0.0) / max(0.5, self._active_seg.plan.tempo)
                st.audio_free = max(st.audio_free, self._active_seg.plan.start + rem + gap)
            st.prev_start = self._active_seg.plan.start
        elif all_ready and all_ready[0].plan and all_ready[0].plan.slow:
            existing_sl = all_ready[0].plan.slow
            if (existing_sl.from_t - 0.05) <= cur_wall <= existing_sl.to_t:
                st.pending_slow = existing_sl

        plan_segments(
            all_ready,
            st,
            cfg,
            user_speed=spd,
            now_wall=cur_wall,
            clip_offsets=self._pending_clip_offsets or None,
        )
        self._queue = all_ready

    def _sync_active_clip_tempo(self, media_pos: float) -> None:
        """Drive the active clip's tempo via dual-regime SmoothSpeedController.

        Within `max_drift_seconds` (default 5.0s), glides gently (<= 0.08x/s up,
        <= 0.07x/s down) with tail freeze and anti-drift integration. Beyond it,
        accelerates smoothly (0.25x/s..0.60x/s) to recalibrate back into sync.
        """
        seg = self._active_seg
        if seg is None or seg.plan is None or self._dub_player.is_idle:
            return
        set_tempo_fn = getattr(self._dub_player, "set_tempo", None)
        rem_audio_fn = getattr(self._dub_player, "remaining_audio_seconds", None)
        if not callable(set_tempo_fn) or not callable(rem_audio_fn):
            return
        rem_audio = rem_audio_fn()
        if rem_audio is None or rem_audio <= 0.15:
            return

        now = time.monotonic()
        if self._last_tempo_tick_ts is None:
            dt = 0.04
        else:
            dt = max(0.0, min(0.25, now - self._last_tempo_tick_ts))
        self._last_tempo_tick_ts = now

        min_a = max(0.50, min(1.00, float(self._cfg.dub.min_audio_speed)))
        max_a = max(1.00, float(self._cfg.dub.max_audio_speed))
        max_v = max(1.00, float(self._cfg.dub.max_video_speed))
        max_drift = max(1.0, float(getattr(self._cfg.dub, "max_drift_seconds", 5.0)))
        spd = max(0.1, float(self._user_speed))
        gap = max(0.02, float(self._cfg.dub.inter_sentence_gap_seconds))
        offset_s = self._cfg.dub.audio_offset_ms / 1000.0
        zone_pos = media_pos - offset_s

        if self._last_applied_tempo_seg_id != seg.id:
            self._last_applied_tempo_seg_id = seg.id
            raw_plan_tempo = float(seg.plan.tempo) if math.isfinite(float(seg.plan.tempo)) else spd
            self._last_applied_tempo = self._speed_ctrl.seed_pace(
                raw_plan_tempo,
                user_speed=spd,
                min_audio_speed=min_a,
                max_audio_speed=max_a,
            )

        # Refresh target every ~160ms (or immediately on first tick) while ramping smoothly every 40ms.
        target_dt = max(dt, now - self._last_retarget_ts) if self._last_retarget_ts > 0.0 else dt
        if self._last_retarget_ts <= 0.0 or (now - self._last_retarget_ts) >= 0.16:
            self._last_retarget_ts = now
            tgt, lag_s = self._speed_ctrl.update_mid_chunk_target(
                seg,
                self._queue[:8],
                zone_pos,
                rem_audio,
                dt_s=min(0.5, target_dt),
                user_speed=spd,
                min_audio_speed=min_a,
                max_audio_speed=max_a,
                max_video_speed=max_v,
                max_drift_s=max_drift,
                gap_s=gap,
            )
        else:
            _, lag_s, _, _ = self._speed_ctrl.compute_horizon_rate(
                seg,
                self._queue[:8],
                zone_pos,
                rem_audio,
                user_speed=spd,
                min_audio_speed=min_a,
                max_audio_speed=max_a,
                max_video_speed=max_v,
                max_drift_s=max_drift,
                gap_s=gap,
            )
            tgt = self._speed_ctrl.target_rate

        nxt_tempo = self._speed_ctrl.step_ramp(
            dt,
            user_speed=spd,
            min_audio_speed=min_a,
            max_audio_speed=max_a,
            lag_s=lag_s,
            max_drift_s=max_drift,
        )
        seg.plan.tempo = round(nxt_tempo, 4)
        should_send = abs(nxt_tempo - self._last_applied_tempo) >= 0.015 or (
            abs(nxt_tempo - tgt) <= 0.005 and abs(nxt_tempo - self._last_applied_tempo) >= 0.010
        )
        if should_send:
            self._last_applied_tempo = round(nxt_tempo, 4)
            set_tempo_fn(self._last_applied_tempo)

    def _on_segments_ready(self, segs: list[DubSegment]) -> None:
        if not self._active:
            return
        newly_ready = [
            s for s in segs
            if s.status == "ready" and s.has_audio() and s.id not in self._played_ids
        ]
        if not newly_ready:
            if self._eof_pending and self._dub_player.is_idle and not self._queue and self._timeline.is_forward_finished:
                self._finish_eof_pending()
            return

        eff_pos = self._effective_media_pos()
        if (
            self._pending_seek_pos is None
            and not self._mpv.is_paused
            and not self._waiting_for_startup
            and not self._buffering
            and not self._holding_video
            and not self._eof_pending
            and self._pipeline.is_degraded
        ):
            # If an Error-Pool segment recovers mid-sentence well after English audio already started,
            # avoid talking late over it right now (seeking back later will clear _played_ids and play it).
            spd_scale = max(1.0, self._user_speed)
            for s in newly_ready:
                if s.src_start < eff_pos - 1.5 * spd_scale and s.src_end > eff_pos:
                    self._played_ids.add(s.id)
        self._replan_remaining(from_pos=eff_pos)

        # If waiting for chunk (startup or buffering) and we now have a playable clip in queue:
        if (self._waiting_for_startup or self._buffering) and self._queue:
            spd_scale = max(1.0, self._user_speed)
            nxt = self._queue[0]
            has_earlier_in_progress = any(
                s.status in ("pending", "translated")
                and s.src_end > eff_pos - 0.1
                and s.src_start < nxt.src_start
                for s in self._timeline.get_all()
            )
            near_playhead = (
                nxt.src_start <= self._timeline.barrier_position() + 0.5
                or nxt.src_start <= eff_pos + max(15.0, float(self._cfg.dub.startup_window_seconds)) * spd_scale
            )
            if not has_earlier_in_progress and near_playhead and not self._speed_suspended and not self._pipeline.is_degraded:
                self._waiting_for_startup = False
                self._buffering = False
                self.buffering_changed.emit(False)
                self._set_state("ready")
                self.status_message.emit("Dubbing active")
                if not self._user_paused:
                    self._mpv.play()
                if self._dub_player.is_idle and nxt.src_start <= eff_pos + 1.0 * spd_scale:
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
        was_waiting = self._waiting_for_startup or self._buffering
        self._waiting_for_startup = False
        self._buffering = False
        self.buffering_changed.emit(False)
        eff_pos = self._effective_media_pos()
        self._replan_remaining(from_pos=eff_pos)
        if not self._pipeline.is_degraded:
            self._set_state("ready")
            self.status_message.emit("Dubbing active")
        if was_waiting or not self._user_paused:
            self._mpv.play()
            if not self._speed_suspended and self._dub_player.is_idle and self._queue:
                nxt = self._queue[0]
                if nxt.src_start <= eff_pos + 1.0 * max(1.0, self._user_speed):
                    self._pending_clip = None
                    self._pending_wait_since = None
                    self._start_clip(nxt)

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
            self._sync_original_mute()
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
            self._sync_original_mute()

    def _on_degraded_retry(self) -> None:
        if not self._active or not self._pipeline.is_degraded:
            self._retry_timer.stop()
            return
        asr_t = getattr(self._pipeline, "_asr_thread", None)
        ep = getattr(self._pipeline, "_error_pool", None)
        pool_active = ep is not None and ep.has_active_items()
        asr_alive = asr_t is not None and asr_t.is_alive()
        if asr_alive or pool_active:
            # Never wipe an active pipeline/error pool with full reanchor; nudge recovery instead
            if ep is not None:
                ep.on_network_healthy()
            return
        # Pipeline stopped while degraded -> re-anchor at current playhead
        pos = self._effective_media_pos()
        self.reanchor(self._pipeline._file_path, self._pipeline._duration, self._pipeline._audio_track)
        logger.info("Retrying dubbed segments after network degraded at %.1fs", pos)

    def _on_pipeline_error(self, msg: str) -> None:
        if self._active:
            was_paused_for_dub = self.is_internal_pause()
            was_eof_pending = self._eof_pending
            has_playing_or_queued = (
                not self._dub_player.is_idle
                or bool(self._queue)
                or self._pending_clip is not None
            )
            self._waiting_for_startup = False
            self._buffering = False
            self._holding_video = False
            if not (was_eof_pending and has_playing_or_queued):
                self._clear_eof_state()
            self.buffering_changed.emit(False)
            self._set_state("error")
            self.status_message.emit(f"Dubbing error: {msg}")
            self.toast_requested.emit(msg)
            if was_eof_pending and not has_playing_or_queued:
                self.eof_completed.emit()
            if was_paused_for_dub and not self._user_paused and not bool(getattr(self._mpv, "is_eof", False)):
                self._mpv.play()

    def _on_caption_hide_timeout(self) -> None:
        if self._active_seg is None:
            self._last_caption_progress = -1.0
            self.caption_changed.emit("", "")

    def _on_dub_clip_finished(self, seg_id: int) -> None:
        if not self._active:
            return
        if self._active_seg is not None and self._active_seg.id != seg_id:
            # Ignore stale queued finished signals after a newer clip has already started.
            return
        if self._active_seg is not None and self._active_seg.id == seg_id:
            if self._active_seg.clip_key:
                self._active_seg.clip_bytes = None
            self._speed_ctrl.note_chunk_finished(self._effective_media_pos())
            self._active_seg = None
        self._pending_wait_since = None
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
        elif self._eof_pending and self._dub_player.is_idle and not self._queue and self._timeline.is_forward_finished:
            self._finish_eof_pending()

    def _invoke_dub_play(
        self,
        seg: DubSegment,
        *,
        tempo: float,
        volume: int,
        start_offset_s: float,
    ) -> None:
        play_fn = self._dub_player.play
        kw: dict[str, object] = {"tempo": tempo, "volume": volume}
        if seg.clip_bytes is not None or seg.clip_key is not None:
            kw["audio_bytes"] = seg.clip_bytes
            kw["clip_key"] = seg.clip_key
        if start_offset_s > 0.05:
            supports_offset = isinstance(self._dub_player, DubAudioPlayer)
            if not supports_offset:
                try:
                    supports_offset = "start_offset_s" in inspect.signature(play_fn).parameters
                except (TypeError, ValueError):
                    supports_offset = False
            if supports_offset:
                kw["start_offset_s"] = start_offset_s
                if seg.clip_duration is not None and seg.clip_duration > 0.0:
                    kw["known_duration"] = float(seg.clip_duration)
        play_fn(seg.id, seg.clip_path, **kw)  # type: ignore[arg-type]

    def _start_clip(self, seg: DubSegment) -> None:
        if not seg.has_audio() or seg.plan is None:
            if seg in self._queue:
                self._queue.remove(seg)
            return
        self._active_seg = seg
        self._played_ids.add(seg.id)
        if seg in self._queue:
            self._queue.remove(seg)
        self._caption_hide_timer.stop()
        start_offset_s = float(self._pending_clip_offsets.pop(seg.id, 0.0))
        offset_s = self._cfg.dub.audio_offset_ms / 1000.0
        zone_pos = self._effective_media_pos() - offset_s
        rem_override: float | None = None
        if start_offset_s > 0.05:
            # Mid-clip backward seek: preserve chars/sec EMA and start smoothly near base pace
            # using only the remaining unscaled slice instead of raw unsmoothed plan_segments tempo.
            clip_dur_val = float(seg.clip_duration or 0.0)
            if clip_dur_val > start_offset_s + 0.05:
                rem_override = max(0.05, clip_dur_val - start_offset_s)
        chosen_tempo = self._speed_ctrl.decide_chunk_start(
            seg,
            self._queue[:8],
            zone_pos,
            rem_audio_s=rem_override,
            user_speed=self._user_speed,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            max_audio_speed=self._cfg.dub.max_audio_speed,
            max_video_speed=self._cfg.dub.max_video_speed,
            max_drift_s=float(getattr(self._cfg.dub, "max_drift_seconds", 5.0)),
            gap_s=self._cfg.dub.inter_sentence_gap_seconds,
        )
        seg.plan.tempo = chosen_tempo
        now_ts = time.monotonic()
        self._last_tempo_tick_ts = now_ts
        self._last_retarget_ts = 0.0
        self._last_applied_tempo = chosen_tempo
        self._last_applied_tempo_seg_id = seg.id
        self._invoke_dub_play(
            seg,
            tempo=chosen_tempo,
            volume=self._effective_dub_volume(),
            start_offset_s=start_offset_s,
        )

        dst = seg.dst_text if self._cfg.dub.show_dub_captions else ""
        src = seg.src_text if self._cfg.dub.show_source_captions else ""
        clip_dur = float(seg.clip_duration or 0.0)
        init_prog = (
            max(0.0, min(1.0, start_offset_s / clip_dur))
            if (start_offset_s > 0.05 and clip_dur > 0.2)
            else 0.0
        )
        self._last_caption_progress = init_prog
        self.caption_changed.emit(dst or "", src or "")
        self.caption_progress_changed.emit(init_prog)

    def _on_tick(self) -> None:
        if not self._active or self._waiting_for_startup or self._speed_suspended:
            return

        media_pos = self._effective_media_pos()
        if abs(media_pos - self._last_pipeline_pos) >= 0.25:
            self._last_pipeline_pos = media_pos
            self._pipeline.update_playhead(media_pos)
        barrier = self._timeline.barrier_position()
        forward_done = self._timeline.is_forward_finished
        if math.isfinite(barrier):
            ahead = max(0.0, barrier - media_pos)
        else:
            dur = float(getattr(self._pipeline, "_duration", 0.0) or 0.0)
            target_end = dur if dur > 0.0 else self._timeline.ready_until
            ahead = max(0.0, target_end - media_pos) if math.isfinite(target_end) else 0.0

        # Safety recovery: if video was held for dub sync and dub engine is now idle, resume immediately
        if self._holding_video and self._dub_player.is_idle:
            self._holding_video = False
            self._pending_wait_since = None
            self.status_message.emit("Dubbing active")
            if not self._user_paused:
                self._mpv.play()
            if self._pending_clip is not None:
                nxt = self._pending_clip
                self._pending_clip = None
                self._start_clip(nxt)

        # 1. Underrun / Buffering hysteresis with Hard Synchronization Barrier
        spd_now = max(0.1, float(self._user_speed))
        spd_scale = max(1.0, spd_now)
        has_playable_ahead = bool(self._queue) and (self._queue[-1].src_end - media_pos) >= 2.0 * spd_scale
        resume_need = max(
            2.0,
            min(
                float(self._cfg.dub.resume_lookahead_seconds) * spd_scale,
                float(self._cfg.dub.buffer_seconds) * 0.75,
            ),
        )
        barrier_pad = 0.20 * spd_scale
        # Exit buffering OUTSIDE `if not forward_done:` so finishing the pipeline never deadlocks `_buffering=True`!
        dur_total = float(getattr(self._pipeline, "_duration", 0.0) or 0.0)
        if self._buffering:
            if self._eof_pending:
                self._buffering = False
                self.buffering_changed.emit(False)
            elif (
                forward_done
                or ahead >= resume_need
                or has_playable_ahead
                or (dur_total > 0.0 and barrier >= dur_total - 0.5)
            ):
                self._buffering = False
                self._set_state("ready")
                self.buffering_changed.emit(False)
                self.status_message.emit("Dubbing active")
                if not self._user_paused:
                    self._mpv.play()
            else:
                return

        if not forward_done and not self._eof_pending:
            if (
                not has_playable_ahead
                and media_pos >= barrier - barrier_pad
                and (dur_total <= 0.0 or barrier < dur_total - 0.5)
            ):
                self._buffering = True
                self._set_state("buffering")
                self.buffering_changed.emit(True)
                self._pause_video_internally(
                    f"Buffering: waiting for dub audio at {media_pos:.1f}s"
                )
                return

        if self._mpv.is_paused and not self._holding_video and not self._eof_pending:
            return

        # EOF playback driver (with stall/paused-clip/dead-pipeline watchdog so playlist never hangs)
        if self._eof_pending:
            now_eof = time.monotonic()
            if not self._dub_player.is_idle:
                # Never let a paused trailing clip deadlock EOF waiting forever.
                if getattr(self._dub_player, "is_paused", False):
                    self._user_paused = False
                    self._user_paused_at_eof_zone = False
                    self._dub_player.resume()
                pos_fn = getattr(self._dub_player, "audio_position", None)
                if callable(pos_fn):
                    cur_sig = self._current_eof_progress_sig()
                    if self._eof_last_progress_ts <= 0.0 or cur_sig != self._eof_progress_sig:
                        self._eof_progress_sig = cur_sig
                        self._eof_last_progress_ts = now_eof
                    elif (now_eof - self._eof_last_progress_ts) >= self._EOF_CLIP_STALL_TIMEOUT_S:
                        logger.warning(
                            "EOF watchdog releasing stuck/paused trailing dub clip (stalled=%.1fs, seg=%s)",
                            now_eof - self._eof_last_progress_ts,
                            getattr(self._dub_player, "current_seg_id", None),
                        )
                        self._dub_player.stop()
                        self._active_seg = None
                        if not self._queue and self._pending_clip is None:
                            self._finish_eof_pending()
                            return
                        self._eof_last_progress_ts = now_eof
                else:
                    self._eof_last_progress_ts = now_eof
            elif self._queue:
                self._eof_last_progress_ts = now_eof
                nxt = self._queue[0]
                self._pending_clip = None
                self._pending_wait_since = None
                self._start_clip(nxt)
            elif self._pending_clip is not None:
                self._eof_last_progress_ts = now_eof
                nxt = self._pending_clip
                self._pending_clip = None
                self._pending_wait_since = None
                self._start_clip(nxt)
            elif forward_done:
                self._finish_eof_pending()
                return
            else:
                pipeline_running = bool(getattr(self._pipeline, "is_running", True))
                cur_sig = self._current_eof_progress_sig()
                if self._eof_last_progress_ts <= 0.0 or cur_sig != self._eof_progress_sig:
                    self._eof_progress_sig = cur_sig
                    self._eof_last_progress_ts = now_eof
                if not pipeline_running or (now_eof - self._eof_last_progress_ts) >= self._EOF_STALL_TIMEOUT_S:
                    logger.warning(
                        "EOF watchdog releasing playback (pipeline_running=%s, stalled=%.1fs)",
                        pipeline_running,
                        max(0.0, now_eof - self._eof_last_progress_ts),
                    )
                    self._finish_eof_pending()
                    return

        offset_s = self._cfg.dub.audio_offset_ms / 1000.0
        zone_pos = media_pos - offset_s

        # 2a. Closed-loop dynamic voice tempo adaptation on the active clip
        self._sync_active_clip_tempo(media_pos)

        # 2b. Dynamic video speed zone check (§8.5.4: fast-forward gaps or slow-video overflow)
        slow_active = False
        eff_factor = 1.0
        zone_segs = [s for s in (self._active_seg, *self._queue[:3]) if s is not None]
        for seg in zone_segs:
            if seg.plan and seg.plan.slow:
                sl = seg.plan.slow
                if (sl.from_t * self._user_speed) <= zone_pos <= (sl.to_t * self._user_speed):
                    slow_active = True
                    eff_factor = float(sl.factor)
                    break

        rem_wall_fn = getattr(self._dub_player, "remaining_wall_seconds", None)
        active_rem_wall = rem_wall_fn() if callable(rem_wall_fn) else None
        if (
            slow_active
            and eff_factor > 1.001
            and not self._dub_player.is_idle
            and active_rem_wall is not None
            and self._queue
        ):
            nxt_src = self._queue[0].src_start
            gap = max(0.02, float(self._cfg.dub.inter_sentence_gap_seconds))
            spd_now = max(0.1, self._user_speed)
            active_lag_s = (
                max(0.0, (zone_pos - self._active_seg.src_start) / spd_now)
                if self._active_seg is not None
                else 0.0
            )
            # Suppress video fast-forward while voice is actively sped up or lagging behind,
            # so video speed never pulls the target away from SmoothSpeedController.
            if nxt_src <= zone_pos or max(self._last_applied_tempo, self._speed_ctrl.current_rate) > (spd_now + 0.04) or (
                self._active_seg is not None
                and active_lag_s > 0.35
                and zone_pos > self._active_seg.src_end
            ):
                slow_active = False
                eff_factor = 1.0
            else:
                safe_max_v = ((nxt_src - zone_pos) / max(0.2, active_rem_wall + gap)) / spd_now
                eff_factor = max(1.0, min(eff_factor, safe_max_v))
                if eff_factor <= 1.02:
                    slow_active = False
                    eff_factor = 1.0

        if (
            not slow_active
            and not self._dub_player.is_idle
            and not self._holding_video
            and self._cfg.dub.overflow_strategy == "slow_video"
            and self._queue
        ):
            nxt = self._queue[0]
            if nxt.plan is not None and media_pos >= (nxt.plan.start * self._user_speed + offset_s - 0.15):
                min_v = max(0.1, min(1.0, float(self._cfg.dub.min_video_speed)))
                if min_v < 0.999:
                    slow_active = True
                    eff_factor = min_v

        if slow_active:
            target_spd = self._user_speed * eff_factor
            if not self._in_slow_zone or abs(self._mpv.speed - target_spd) > 0.02:
                self._in_slow_zone = True
                self._mpv.set_speed(target_spd)
                if eff_factor > 1.01:
                    self.status_message.emit(f"Syncing: fast-forwarding video to {target_spd:.2f}×")
                else:
                    self.status_message.emit(f"Syncing: slowing video to {target_spd:.2f}×")
        elif self._in_slow_zone:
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
                        else:
                            if self._pending_clip is None or self._pending_clip.id != nxt.id:
                                self._pending_clip = nxt
                                if self._pending_wait_since is None:
                                    self._pending_wait_since = min(media_pos, trigger_pos)
                            hold_thresh = self._effective_hold_threshold()
                            if (
                                self._pending_wait_since is not None
                                and ((media_pos - self._pending_wait_since) / spd_now) > hold_thresh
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
            and bool((span.src_text or "").strip())
        )
        should_duck = (
            not is_failed_span
            and (not self._dub_player.is_idle or (span is not None and span.status == "ready"))
        )
        self._duck.set_fallback_unmute(is_failed_span and self._dub_player.is_idle and not self._user_muted)
        self._duck.set_ducked(should_duck)

        # 5. Status detail for chip tooltip (throttle to avoid 25Hz no-op signal churn)
        if self._active_seg is not None:
            prog_fn = getattr(self._dub_player, "playback_progress", None)
            prog = prog_fn() if callable(prog_fn) else None
            if prog is None:
                span_s = max(0.2, self._active_seg.src_end - self._active_seg.src_start)
                prog = max(0.0, min(1.0, (media_pos - self._active_seg.src_start) / span_s))
            if abs(prog - self._last_caption_progress) >= 0.015:
                self._last_caption_progress = prog
                self.caption_progress_changed.emit(prog)

        cur_tempo = self._active_seg.plan.tempo if (self._active_seg and self._active_seg.plan) else 1.0
        cur_lag = max(0.0, (media_pos - (self._active_seg.src_start if self._active_seg else media_pos)) / spd_now)
        detail_key = (int(ahead) if math.isfinite(ahead) else -1, round(cur_tempo, 2), round(cur_lag, 1))
        if detail_key != self._last_detail_key:
            self._last_detail_key = detail_key
            self.status_detail.emit(ahead, cur_tempo, cur_lag)
