"""Dubbing timeline data structures and thread-safe DubTimeline."""

from __future__ import annotations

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


class DubTimeline(QObject):
    """Thread-safe ordered timeline of DubSegments with ready_until tracking."""

    segments_ready = Signal(list)       # list[DubSegment] newly ready or updated
    ready_until_changed = Signal(float) # contiguous ready end timestamp

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.RLock()
        self._segments: list[DubSegment] = []
        self._window_start: float = 0.0
        self._ready_until: float = 0.0
        self._asr_until: float = 0.0
        self._next_id: int = 1
        self._finished: bool = False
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
    def is_finished(self) -> bool:
        with self._lock:
            return self._finished

    def reset(self, window_start: float = 0.0) -> None:
        with self._lock:
            self._segments.clear()
            self._window_start = max(0.0, window_start)
            self._ready_until = self._window_start
            self._asr_until = self._window_start
            self._finished = False
        self.ready_until_changed.emit(self._ready_until)

    def clear_from(self, position: float) -> None:
        """Discard unready segments starting at or after `position` (preserves ready clips)."""
        with self._lock:
            self._segments = [
                s for s in self._segments
                if s.src_start < position or (s.status == "ready" and s.clip_path is not None)
            ]
            self._finished = False
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.ready_until_changed.emit(ru)

    def allocate_id(self) -> int:
        with self._lock:
            sid = self._next_id
            self._next_id += 1
            return sid

    def add_segments(self, segments: list[DubSegment]) -> None:
        with self._lock:
            self._segments.extend(segments)
            self._segments.sort(key=lambda s: s.src_start)
            self.registry.register_many(segments)
            self._recompute_ready_until_locked()
            ru = self._ready_until
        if segments:
            self.segments_ready.emit(list(segments))
        self.ready_until_changed.emit(ru)

    def mark_asr_window_done(self, next_start: float, is_last: bool) -> None:
        with self._lock:
            self._asr_until = max(self._asr_until, next_start)
            if is_last:
                self._finished = True
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.ready_until_changed.emit(ru)

    def notify_segment_updated(self, seg: DubSegment) -> None:
        with self._lock:
            self.registry.register(seg)
            self._recompute_ready_until_locked()
            ru = self._ready_until
        self.segments_ready.emit([seg])
        self.ready_until_changed.emit(ru)

    def _recompute_ready_until_locked(self) -> None:
        """Contiguous region from window_start where all segments are ready."""
        ru = self._window_start
        all_done = True
        for seg in self._segments:
            if seg.src_end <= self._window_start:
                continue
            if seg.status == "ready":
                if seg.src_end > ru:
                    ru = seg.src_end
            else:
                all_done = False
                # Playback cannot advance past an unready segment's start
                ru = min(ru, seg.src_start) if ru > self._window_start else seg.src_start
                break
        if all_done and self._asr_until > ru:
            ru = self._asr_until
        self._ready_until = max(self._window_start, ru)

    def barrier_position(self) -> float:
        """
        Hard synchronization boundary. Video playback MUST NOT cross this position.
        Barrier = min(asr_transcribed_until, first_unready_speech_start).
        """
        with self._lock:
            if self._finished:
                for seg in self._segments:
                    if seg.src_end <= self._window_start:
                        continue
                    if seg.status != "ready":
                        return seg.src_start
                return float("inf")

            barrier = self._asr_until
            for seg in self._segments:
                if seg.src_end <= self._window_start:
                    continue
                if seg.status != "ready":
                    barrier = min(barrier, seg.src_start)
                    break
            return max(self._window_start, barrier)

    def get_all(self) -> list[DubSegment]:
        with self._lock:
            return list(self._segments)

    def get_from(self, position: float) -> list[DubSegment]:
        """Return segments whose src_end > position, ordered by src_start."""
        with self._lock:
            return [s for s in self._segments if s.src_end > position]

    def get_ready_from(self, position: float) -> list[DubSegment]:
        """Return ready segments starting at or after position."""
        with self._lock:
            return [
                s for s in self._segments
                if s.src_start >= position - 0.05 and s.status == "ready" and s.clip_path is not None
            ]

    def is_inside_ready_region(self, position: float) -> bool:
        with self._lock:
            return self._window_start <= position <= self._ready_until

    def get_active_speech_span(self, position: float, pad: float = 0.15) -> DubSegment | None:
        """Return the segment whose original speech span (+pad) covers `position`, if any."""
        with self._lock:
            for s in self._segments:
                if (s.src_start - pad) <= position <= (s.src_end + pad):
                    return s
            return None
