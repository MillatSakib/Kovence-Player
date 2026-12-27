"""Dubbing timeline data structures and thread-safe DubTimeline."""

from __future__ import annotations

import bisect
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .registry import DubSegmentRegistry

try:
    from PySide6.QtCore import QObject, Signal
except ImportError:  # Allow pure-Python unit tests (e.g. planner) without PySide6
    class QObject:  # type: ignore[no-redef]
        def __init__(self, parent=None) -> None:
            pass

    class Signal:  # type: ignore[no-redef]
        def __init__(self, *args) -> None:
            pass

        def emit(self, *args) -> None:
            pass


@dataclass
class Slow:
    from_t: float
    to_t: float
    factor: float


@dataclass
class ClipPlan:
    start: float
    tempo: float
    hold: float = 0.0
    slow: Slow | None = None


@dataclass
class DubSegment:
    id: int
    src_start: float
    src_end: float
    src_text: str
    dst_text: str | None = None
    clip_path: Path | None = None
    clip_duration: float | None = None
    status: Literal["pending", "translated", "ready", "failed"] = "pending"
    plan: ClipPlan | None = None
    clip_key: str | None = None
    clip_bytes: bytes | None = None
    clip_rate: str | None = None
    untranslated_fallback: bool = False

    def has_audio(self) -> bool:
        return self.clip_path is not None or self.clip_key is not None or self.clip_bytes is not None


class DubTimeline(QObject):
    """Thread-safe ordered timeline of DubSegments with ready_until tracking."""

    segments_ready = Signal(list)       # list[DubSegment] newly ready or updated
    ready_until_changed = Signal(float) # contiguous ready end timestamp
    timeline_updated = Signal()         # emitted whenever any segment/coverage state changes

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.RLock()
        self._segments: list[DubSegment] = []
        self._starts: list[float] = []
        self._max_seg_dur: float = 0.0
        self._window_start: float = 0.0
        self._ready_until: float = 0.0
        self._asr_until: float = 0.0
        self._next_id: int = 1
        self._finished: bool = False
        self._forward_finished: bool = False
        self.registry = DubSegmentRegistry()

    @property
    def ready_until(self) -> float:
        with self._lock:
            return self._ready_until

    @property
    def window_start(self) -> float:
        with self._lock:
            return self._window_start

    @property
    def asr_until(self) -> float:
        with self._lock:
            return self._asr_until

    @property
    def segment_count(self) -> int:
        with self._lock:
            return len(self._segments)

    @property
    def is_finished(self) -> bool:
        with self._lock:
            return self._finished

    @property
    def is_forward_finished(self) -> bool:
        with self._lock:
            return self._finished or self._forward_finished

    def _rebuild_index_locked(self) -> None:
        self._segments.sort(key=lambda s: s.src_start)
        self._starts = [s.src_start for s in self._segments]
        self._max_seg_dur = max(((s.src_end - s.src_start) for s in self._segments), default=0.0)

    def reset(self, window_start: float = 0.0) -> None:
        with self._lock:
            self._segments.clear()
            self._starts.clear()
            self._max_seg_dur = 0.0
            self.registry.clear()
            self._window_start = max(0.0, float(window_start))
            self._ready_until = self._window_start
            self._asr_until = self._window_start
            self._finished = False
            self._forward_finished = False
            ru = self._ready_until
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def reposition_preserving_progress(self, position: float, covered_until: float | None = None) -> None:
        """
        Reposition the active timeline window to `position` while keeping ALL preserved
        Whisper/translation/TTS segments intact (used for resume after disable/re-enable or restart).
        """
        pos = max(0.0, float(position))
        with self._lock:
            self._rebuild_index_locked()
            self._window_start = pos
            self._asr_until = max(pos, float(covered_until)) if covered_until is not None else pos
            self._finished = False
            self._forward_finished = False
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def clear_from(self, position: float, covered_until: float | None = None) -> None:
        """
        Reposition the active timeline window to `position` (e.g. on seek/re-anchor):
        - Preserves all already-ready clips (never drops synthesized audio)
        - Drops stale pending/translated/failed segments from the cancelled generation
        - Resets `_window_start` and `_asr_until` cleanly so backward seeks (e.g. to 0s)
          compute barrier and ready_until accurately instead of staying stuck at old start_pos.
        """
        pos = max(0.0, float(position))
        with self._lock:
            self._segments = [
                s for s in self._segments
                if s.status == "ready" and s.has_audio()
            ]
            self.registry.retain_ids({s.id for s in self._segments})
            self._rebuild_index_locked()
            self._window_start = pos
            self._asr_until = max(pos, float(covered_until)) if covered_until is not None else pos
            self._finished = False
            self._forward_finished = False
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def mark_forward_done(self) -> None:
        """Mark that the forward pass [window_start, duration] reached EOF (prefix backfill may remain)."""
        with self._lock:
            self._forward_finished = True
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def allocate_id(self) -> int:
        with self._lock:
            sid = self._next_id
            self._next_id += 1
            return sid

    def add_segments(self, segments: list[DubSegment]) -> None:
        with self._lock:
            self._segments.extend(segments)
            self._rebuild_index_locked()
            self.registry.register_many(segments)
            self._recompute_ready_until_locked()
            ru = self._ready_until
        if segments:
            self.segments_ready.emit(list(segments))
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def mark_asr_window_done(self, next_start: float, is_last: bool) -> None:
        with self._lock:
            self._asr_until = max(self._asr_until, next_start)
            if is_last:
                self._finished = True
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def notify_segments_translated(self, segs: list[DubSegment]) -> None:
        """Register newly AI-translated segments so UI progress reflects completed translations immediately."""
        if not segs:
            return
        with self._lock:
            self.registry.register_many(segs)
        self.timeline_updated.emit()

    def notify_segment_updated(self, seg: DubSegment) -> None:
        with self._lock:
            self.registry.register(seg)
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.segments_ready.emit([seg])
        self.ready_until_changed.emit(ru)
        self.timeline_updated.emit()

    def _recompute_ready_until_locked(self) -> None:
        """Contiguous region from window_start where all segments are ready (never jumps untranscribed gaps)."""
        ru = self._window_start
        all_done = True
        limit = float("inf") if (self._finished or self._forward_finished) else (self._asr_until + 0.5)
        skip_before = self._window_start + 0.05 if self._window_start > 0.0 else self._window_start
        for seg in self._segments:
            if seg.src_end <= skip_before:
                continue
            if seg.src_start > limit:
                # Ready segments far ahead (e.g. from an earlier middle playback before seeking to 0s)
                # must NOT bridge across an untranscribed gap.
                break
            if seg.status == "ready":
                if seg.src_end > ru:
                    ru = seg.src_end
            elif seg.status == "failed":
                # Terminal failure / skipped sound-tag (e.g. [Music]) must not permanently freeze ready_until
                if seg.src_end > ru:
                    ru = seg.src_end
            else:
                # Prefix backfill segments starting strictly before _window_start (0..window_start)
                # must NOT collapse forward ready_until even if a word crosses window_start slightly.
                if self._window_start > 0.0 and seg.src_start < (self._window_start - 0.25):
                    continue
                # In-progress ('pending' or 'translated'): playback cannot cross its start
                all_done = False
                ru = min(ru, seg.src_start) if ru > self._window_start else seg.src_start
                break
        if all_done and self._asr_until > ru:
            ru = self._asr_until
        if not (self._finished or self._forward_finished):
            # Never report ready_until beyond the transcribed ASR frontier when gaps still exist ahead
            ru = min(ru, max(self._window_start, self._asr_until))
        self._ready_until = max(self._window_start, ru)

    def barrier_position(self) -> float:
        """
        Hard synchronization boundary. Video playback MUST NOT cross this position.
        Barrier = min(asr_transcribed_until, first_in_progress_speech_start).
        Terminal 'failed' segments (e.g. [Music]/empty tags) never freeze the barrier.
        """
        with self._lock:
            skip_before = self._window_start + 0.05 if self._window_start > 0.0 else self._window_start
            if self._finished or self._forward_finished:
                for seg in self._segments:
                    if seg.src_end <= skip_before:
                        continue
                    if self._window_start > 0.0 and seg.src_start < (self._window_start - 0.25):
                        continue
                    if seg.status in ("pending", "translated"):
                        return max(self._window_start, seg.src_start)
                return float("inf")

            barrier = self._asr_until
            for seg in self._segments:
                if seg.src_end <= skip_before:
                    continue
                if seg.src_start > self._asr_until + 0.5:
                    break
                if seg.status in ("pending", "translated"):
                    if self._window_start > 0.0 and seg.src_start < (self._window_start - 0.25):
                        continue
                    barrier = min(barrier, seg.src_start)
                    break
            return max(self._window_start, barrier)

    def get_all(self) -> list[DubSegment]:
        with self._lock:
            return list(self._segments)

    def get_from(self, position: float) -> list[DubSegment]:
        """Return segments whose src_end > position, ordered by src_start (O(log N) binary start)."""
        with self._lock:
            if not self._segments:
                return []
            min_start = position - self._max_seg_dur - 0.1
            idx = bisect.bisect_left(self._starts, min_start)
            return [s for s in self._segments[idx:] if s.src_end > position]

    def get_ready_from(self, position: float) -> list[DubSegment]:
        """Return ready segments starting at or after position."""
        with self._lock:
            if not self._segments:
                return []
            idx = bisect.bisect_left(self._starts, position - 0.05)
            return [
                s for s in self._segments[idx:]
                if s.src_start >= position - 0.05 and s.status == "ready" and s.has_audio()
            ]

    def is_inside_ready_region(self, position: float) -> bool:
        with self._lock:
            if self._ready_until <= self._window_start:
                return False
            return self._window_start <= position < self._ready_until

    def get_active_speech_span(self, position: float, pad: float = 0.15) -> DubSegment | None:
        """Return the segment whose original speech span (+pad) covers `position` in O(log N) time."""
        with self._lock:
            if not self._segments:
                return None
            hi = bisect.bisect_right(self._starts, position + pad)
            min_s = position - pad - self._max_seg_dur
            for i in range(hi - 1, -1, -1):
                s = self._segments[i]
                if s.src_start < min_s:
                    break
                if (s.src_start - pad) <= position <= (s.src_end + pad):
                    return s
            return None
