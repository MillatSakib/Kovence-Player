"""Persistent session-level DubSegmentRegistry for instant seek caching."""

from __future__ import annotations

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

    def register(self, segment: DubSegment) -> None:
        with self._lock:
            if segment.id not in self._by_id:
                self._by_id[segment.id] = segment
                self._segments.append(segment)
                self._segments.sort(key=lambda s: s.src_start)
            else:
                self._by_id[segment.id] = segment

    def register_many(self, segments: list[DubSegment]) -> None:
        with self._lock:
            for s in segments:
                self._by_id[s.id] = s
            self._segments = sorted(self._by_id.values(), key=lambda s: s.src_start)

    def get_ready_from(self, position: float) -> list[DubSegment]:
        """Return all ready segments whose src_end > position, ordered by src_start."""
        with self._lock:
            return [
                s for s in self._segments
                if s.src_end > position and s.status == "ready" and s.clip_path is not None
            ]

    def get_segment_at(self, position: float, pad: float = 0.15) -> DubSegment | None:
        with self._lock:
            for s in self._segments:
                if (s.src_start - pad) <= position <= (s.src_end + pad):
                    return s
            return None

    def get_all_ready(self) -> list[DubSegment]:
        with self._lock:
            return [s for s in self._segments if s.status == "ready" and s.clip_path is not None]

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

    def clear(self) -> None:
        with self._lock:
            self._by_id.clear()
            self._segments.clear()
