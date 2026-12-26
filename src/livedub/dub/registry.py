"""Persistent session-level DubSegmentRegistry for instant seek caching."""

from __future__ import annotations

import bisect
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .timeline import DubSegment


class DubSegmentRegistry:
    """
    In-memory spatial registry storing all DubSegments ever transcribed or synthesized
    for the current media session. Never drops generated audio on seek.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_id: dict[int, DubSegment] = {}
        self._segments: list[DubSegment] = []
        self._starts: list[float] = []
        self._max_seg_dur: float = 0.0

    def _rebuild_index_locked(self) -> None:
        self._segments.sort(key=lambda s: s.src_start)
        self._starts = [s.src_start for s in self._segments]
        self._max_seg_dur = max(((s.src_end - s.src_start) for s in self._segments), default=0.0)

    def register(self, segment: DubSegment) -> None:
        with self._lock:
            prev = self._by_id.get(segment.id)
            self._by_id[segment.id] = segment
            if prev is None:
                self._segments.append(segment)
                self._rebuild_index_locked()
            elif prev is not segment:
                self._segments = [segment if s.id == segment.id else s for s in self._segments]
                self._rebuild_index_locked()

    def register_many(self, segments: list[DubSegment]) -> None:
        with self._lock:
            for s in segments:
                self._by_id[s.id] = s
            self._segments = list(self._by_id.values())
            self._rebuild_index_locked()

    def get_ready_from(self, position: float) -> list[DubSegment]:
        """Return all ready segments whose src_end > position, ordered by src_start."""
        with self._lock:
            if not self._segments:
                return []
            min_start = position - self._max_seg_dur - 0.1
            idx = bisect.bisect_left(self._starts, min_start)
            return [
                s for s in self._segments[idx:]
                if s.src_end > position and s.status == "ready" and s.has_audio()
            ]

    def get_segment_at(self, position: float, pad: float = 0.15) -> DubSegment | None:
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

    def get_all_ready(self) -> list[DubSegment]:
        with self._lock:
            return [s for s in self._segments if s.status == "ready" and s.has_audio()]

    def get_all(self) -> list[DubSegment]:
        with self._lock:
            return list(self._segments)

    def export_sidecar_payload(self, duration: float, target_lang: str, src_lang: str) -> dict:
        with self._lock:
            ordered = sorted(self._segments, key=lambda s: s.src_start)
            return {
                "version": 3,
                "target_language": target_lang,
                "source_language": src_lang,
                "duration": round(duration, 3),
                "segments": [
                    {
                        "src_start": round(s.src_start, 3),
                        "src_end": round(s.src_end, 3),
                        "src_text": s.src_text,
                        "dst_text": s.dst_text or "",
                    }
                    for s in ordered
                    if s.src_text.strip() and s.dst_text
                ],
            }

    def retain_ids(self, keep_ids: set[int]) -> None:
        with self._lock:
            removed = [sid for sid in self._by_id if sid not in keep_ids]
            if not removed:
                return
            for sid in removed:
                self._by_id.pop(sid, None)
            self._segments = list(self._by_id.values())
            self._rebuild_index_locked()

    def clear(self) -> None:
        with self._lock:
            self._by_id.clear()
            self._segments.clear()
            self._starts.clear()
            self._max_seg_dur = 0.0
