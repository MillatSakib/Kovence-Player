"""Disjoint Interval Ledger for tracking rendered audio intervals and unrendered gaps."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    start: float
    end: float

    def length(self) -> float:
        return max(0.0, self.end - self.start)


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
    tolerance: float = 0.5,
) -> list[tuple[float, float]]:
    """Return sorted disjoint (start, end) tuples merged within `tolerance` seconds."""
    cleaned_raw: list[tuple[float, float]] = []
    for s, e in intervals:
        sf, ef = float(s), float(e)
        if not (math.isfinite(sf) and math.isfinite(ef)):
            continue
        ns = max(0.0, sf)
        if ef > ns:
            cleaned_raw.append((ns, ef))
    cleaned = sorted(cleaned_raw)
    if not cleaned:
        return []
    tol = max(0.0, float(tolerance))
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + tol:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(
    base: Iterable[tuple[float, float]],
    blocked: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract `blocked` intervals from `base`, returning remaining clean (start, end) spans."""
    blocks = merge_intervals(blocked, tolerance=0.05)
    out: list[tuple[float, float]] = []
    for s, e in base:
        sf, ef = float(s), float(e)
        if not (math.isfinite(sf) and math.isfinite(ef)):
            continue
        ns = max(0.0, sf)
        if ef > ns:
            out.append((ns, ef))
    if not blocks or not out:
        return out
    for bs, be in blocks:
        nxt: list[tuple[float, float]] = []
        for s, e in out:
            if be <= s or bs >= e:
                nxt.append((s, e))
            else:
                if bs > s + 0.05:
                    nxt.append((s, bs))
                if be < e - 0.05:
                    nxt.append((be, e))
        out = nxt
    return out


class CoverageLedger:
    """
    Thread-safe Disjoint Interval Ledger.
    Tracks contiguous intervals of successfully rendered dubbed speech.
    Automatically merges overlapping/adjacent intervals and computes unrendered gaps.
    """

    def __init__(self, tolerance: float = 0.5) -> None:
        self._lock = threading.RLock()
        self._intervals: list[Interval] = []
        self._tolerance = tolerance  # intervals within 0.5s are merged

    def add_interval(self, start: float, end: float) -> None:
        sf, ef = float(start), float(end)
        if not (math.isfinite(sf) and math.isfinite(ef)):
            return
        new_start = max(0.0, sf)
        if ef <= new_start:
            return
        new_end = ef
        with self._lock:

            merged: list[Interval] = []
            placed = False

            for iv in self._intervals:
                if placed:
                    merged.append(iv)
                elif new_end < (iv.start - self._tolerance):
                    merged.append(Interval(new_start, new_end))
                    merged.append(iv)
                    placed = True
                elif new_start > (iv.end + self._tolerance):
                    merged.append(iv)
                else:
                    # Overlap or within tolerance -> merge
                    new_start = min(new_start, iv.start)
                    new_end = max(new_end, iv.end)

            if not placed:
                merged.append(Interval(new_start, new_end))

            self._intervals = merged

    def get_covered_intervals(self) -> list[Interval]:
        with self._lock:
            return list(self._intervals)

    def get_unrendered_gaps(self, total_duration: float, min_gap_s: float = 1.0) -> list[Interval]:
        """Compute all gaps in [0, total_duration] not yet covered."""
        with self._lock:
            if not math.isfinite(total_duration) or total_duration <= 0.0:
                return []
            if not self._intervals:
                return [Interval(0.0, total_duration)]

            gaps: list[Interval] = []
            cursor = 0.0

            for iv in self._intervals:
                if iv.start > (cursor + min_gap_s):
                    gaps.append(Interval(cursor, min(iv.start, total_duration)))
                cursor = max(cursor, iv.end)
                if cursor >= total_duration:
                    break

            if cursor < (total_duration - min_gap_s):
                gaps.append(Interval(cursor, total_duration))

            return gaps

    def next_gap_to_fill(
        self, current_playhead: float, total_duration: float, min_gap_s: float = 1.0
    ) -> Interval | None:
        """
        Returns the earliest unrendered gap from 0.0 to total_duration
        so that seeking forward or starting in the middle still backfills
        the complete video.
        """
        with self._lock:
            gaps = self.get_unrendered_gaps(total_duration, min_gap_s)
            if not gaps:
                return None
            return gaps[0]

    def get_coverage_ratio(self, total_duration: float) -> float:
        if not math.isfinite(total_duration) or total_duration <= 0.0:
            return 1.0
        with self._lock:
            covered_s = sum(iv.length() for iv in self._intervals)
            return min(1.0, covered_s / total_duration)

    def is_fully_covered(self, total_duration: float, tolerance_s: float = 2.0) -> bool:
        """True if virtually all [0, total_duration] is covered."""
        if not math.isfinite(total_duration) or total_duration <= 0.0:
            return True
        with self._lock:
            gaps = self.get_unrendered_gaps(total_duration, min_gap_s=tolerance_s)
            return len(gaps) == 0

    def is_covered(self, start: float, end: float) -> bool:
        with self._lock:
            for iv in self._intervals:
                if iv.start <= (start + self._tolerance) and iv.end >= (end - self._tolerance):
                    return True
            return False

    def covered_end_from(self, pos: float) -> float:
        """Return end of contiguous covered interval containing `pos`, or `pos` if uncovered."""
        p = max(0.0, float(pos))
        with self._lock:
            for iv in self._intervals:
                if iv.start <= (p + self._tolerance) and iv.end >= p:
                    return max(p, iv.end)
            return p

    def clear(self) -> None:
        with self._lock:
            self._intervals.clear()
