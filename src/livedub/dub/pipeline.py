"""Dubbing pipeline orchestrator: windows, back-pressure, concurrent translate+TTS, cancellation."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import queue
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Generic, Literal, TypeVar

from PySide6.QtCore import QObject, Signal

from ..config import AppConfig
from ..constants import LANGUAGE_NAMES
from ..utils.cancel import CancellationToken, CancelledError
from .asr import ASREngine
from .audio_export import dub_audio_sidecar_path, export_dub_opus
from .audio_extract import compute_file_fingerprint, extract_audio_slice, has_audible_signal
from .cache import CacheManager, make_asr_key, make_dub_state_key, make_tts_key
from .ledger import CoverageLedger, merge_intervals, subtract_intervals
from .planner import compute_target_slot_seconds
from .sentences import (
    CLAUSE_PUNCT,
    Sentence,
    Word,
    compute_window_commit,
    group_into_sentences,
    reconcile_cross_window_boundary,
)
from .timeline import DubSegment, DubTimeline
from .translate import CachedTranslator, GoogleTranslatorProvider, Translator, build_translator
from .tts import (
    AutoTTSProvider,
    EdgeTTSProvider,
    OfflineTTSUnavailableError,
    fallback_sibling_edge_voice,
    maybe_fit_cached_tts_bytes,
    maybe_fit_cached_tts_clip,
    normalize_tts_text,
)

logger = logging.getLogger(__name__)


import re as _re

_SOUND_TAG_ONLY_RE = _re.compile(
    r"^[\s\[\(\{♪♫♬♩]*(?:music|applause|laughter|sigh|silence|noise|inaudible)[\s\]\)\}♪♫♬♩]*$",
    _re.IGNORECASE,
)


def _is_sound_tag_text(txt: str | None) -> bool:
    return bool(_SOUND_TAG_ONLY_RE.match((txt or "").strip()))


@dataclass
class _RangeTranslateContext:
    """Per-range sequential gate and reusable translator preserving sliding context."""

    cv: threading.Condition = field(default_factory=threading.Condition)
    next_seq: int = 0
    translator: Translator | None = None
    cfg_sig: tuple | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_T = TypeVar("_T")
_R = TypeVar("_R")


class _OrderedSlidingWindow(Generic[_T, _R]):
    """Run up to `window_size` jobs in parallel while committing strictly in order.

    If a middle or trailing item in `[head, head + window_size)` finishes before
    `head`, its result waits buffered without shifting the window. When `head`
    completes, it commits and drains any contiguous completed items in exact
    chronological order, shifting the window right so new items may start.
    """

    def __init__(
        self,
        executor: ThreadPoolExecutor,
        window_size: int,
        worker_fn: Callable[[_T], _R],
        commit_fn: Callable[[int, _T, _R], None],
        is_stale_fn: Callable[[], bool],
    ) -> None:
        self._executor = executor
        self._window_size = max(1, int(window_size))
        self._worker_fn = worker_fn
        self._commit_fn = commit_fn
        self._is_stale = is_stale_fn

        self._cv = threading.Condition()
        self._commit_lock = threading.Lock()
        self._next_seq = 0
        self._head_seq = 0
        self._in_flight = 0
        self._completed: dict[int, tuple[_T, _R | None, BaseException | None]] = {}
        self._fatal_exc: BaseException | None = None

    @property
    def fatal_exception(self) -> BaseException | None:
        with self._cv:
            return self._fatal_exc

    def submit(self, item: _T) -> bool:
        with self._cv:
            while (
                (self._next_seq - self._head_seq) >= self._window_size
                and not self._is_stale()
                and self._fatal_exc is None
            ):
                self._cv.wait(timeout=0.12)
            if self._is_stale() or self._fatal_exc is not None:
                return False
            seq = self._next_seq
            self._next_seq += 1
            self._in_flight += 1

        try:
            self._executor.submit(self._run_task, seq, item)
        except RuntimeError:
            with self._cv:
                self._in_flight = max(0, self._in_flight - 1)
                self._head_seq = max(self._head_seq, seq + 1)
                self._cv.notify_all()
            return False
        return True

    def _run_task(self, seq: int, item: _T) -> None:
        res: _R | None = None
        err: BaseException | None = None
        try:
            res = self._worker_fn(item)
        except BaseException as exc:
            err = exc
        with self._cv:
            self._in_flight = max(0, self._in_flight - 1)
            self._completed[seq] = (item, res, err)
            if err is not None and not isinstance(err, CancelledError) and self._fatal_exc is None:
                self._fatal_exc = err
            self._cv.notify_all()
        self._try_commit_head()

    def _try_commit_head(self) -> None:
        with self._commit_lock:
            while True:
                with self._cv:
                    if self._is_stale():
                        self._completed.clear()
                        self._head_seq = self._next_seq
                        self._cv.notify_all()
                        return
                    entry = self._completed.get(self._head_seq)
                    if entry is None:
                        return
                    seq = self._head_seq
                    item, res, err = entry

                if err is not None:
                    with self._cv:
                        if not isinstance(err, CancelledError) and self._fatal_exc is None:
                            self._fatal_exc = err
                        self._completed.pop(seq, None)
                        self._head_seq = seq + 1
                        self._cv.notify_all()
                    continue

                try:
                    self._commit_fn(seq, item, res)  # type: ignore[arg-type]
                except Exception as exc:
                    with self._cv:
                        if not isinstance(exc, CancelledError) and self._fatal_exc is None:
                            self._fatal_exc = exc

                with self._cv:
                    self._completed.pop(seq, None)
                    self._head_seq = seq + 1
                    self._cv.notify_all()

    def drain(self) -> None:
        while True:
            self._try_commit_head()
            with self._cv:
                if self._is_stale():
                    break
                if self._fatal_exc is not None and self._in_flight == 0 and not self._completed:
                    break
                if self._in_flight == 0 and self._head_seq >= self._next_seq and not self._completed:
                    break
                self._cv.wait(timeout=0.12)


@dataclass
class _TTSSynthOutcome:
    seg: DubSegment
    new_status: Literal["ready", "failed"] | None = None
    clip_path: Path | None = None
    clip_key: str | None = None
    clip_bytes: bytes | None = None
    clip_duration: float | None = None
    recovered_dst_text: str | None = None
    engine_used: str | None = None
    coverage_span: tuple[float, float] | None = None
    offline_warn_msg: str | None = None
    network_degraded_state: tuple[bool, str] | None = None
    had_failure: bool = False
    cancelled_or_stale: bool = False


def _simplify_text_for_tts(txt: str) -> str:
    """Strip markup/brackets/symbol clutter for progressive TTS recovery passes."""
    cleaned = _re.sub(r"<[^>]+>", " ", txt)
    cleaned = _re.sub(r"[\[\]\(\)\{\}<>\"'“”‘’*#`~^|\\/@]+", " ", cleaned)
    cleaned = _re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or txt.strip()


@dataclass
class _DeferredTTSItem:
    seg: DubSegment
    target_dur_s: float | None
    seq_order: int
    attempts: int = 0
    next_retry_at: float = 0.0
    exhausted: bool = False


class _TTSErrorPool:
    """Background self-healing TTS retry pool with playhead-proximity priority & round-robin."""

    MAX_ROUNDS = 6

    def __init__(self, pipeline: "DubPipeline", gen: int, token: CancellationToken) -> None:
        self._pipeline = pipeline
        self._gen = gen
        self._token = token
        self._cv = threading.Condition()
        self._items: dict[int, _DeferredTTSItem] = {}
        self._next_seq = 0
        self._rr_cursor = -1
        self._discovery_done = False
        self._sidecar_path: Path | None = None
        self._thread: threading.Thread | None = None

    def set_sidecar_path(self, sidecar: Path | None) -> None:
        with self._cv:
            self._sidecar_path = sidecar

    def enqueue(self, seg: DubSegment, target_dur_s: float | None) -> None:
        if self._pipeline._is_stale(self._gen, self._token):
            return
        with self._cv:
            if seg.id not in self._items:
                self._items[seg.id] = _DeferredTTSItem(
                    seg=seg,
                    target_dur_s=target_dur_s,
                    seq_order=self._next_seq,
                )
                self._next_seq += 1
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run_loop,
                    name=f"DubErrPool-g{self._gen}",
                    daemon=True,
                )
                self._thread.start()
            self._cv.notify_all()

    def mark_discovery_done(self) -> None:
        with self._cv:
            self._discovery_done = True
            self._cv.notify_all()

    def wake(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def on_network_healthy(self) -> None:
        """Reset cooldowns on deferred items when another TTS clip succeeds."""
        with self._cv:
            changed = False
            for item in self._items.values():
                if item.next_retry_at > 0.0 or item.exhausted:
                    item.next_retry_at = 0.0
                    item.exhausted = False
                    if item.attempts >= self.MAX_ROUNDS:
                        item.attempts = max(0, self.MAX_ROUNDS - 2)
                    changed = True
            if changed:
                self._cv.notify_all()

    def has_active_items(self) -> bool:
        with self._cv:
            return any(not it.exhausted for it in self._items.values())

    def pending_count(self) -> int:
        with self._cv:
            return sum(1 for it in self._items.values() if not it.exhausted)

    def _pick_next_locked(self, now: float) -> tuple[_DeferredTTSItem | None, float]:
        active = [it for it in self._items.values() if not it.exhausted]
        if not active:
            return None, 0.5
        ready = [it for it in active if it.next_retry_at <= now]
        if not ready:
            wait_s = max(0.05, min(0.5, min(it.next_retry_at for it in active) - now))
            return None, wait_s

        pos = float(self._pipeline._playhead)
        urgent = [
            it
            for it in ready
            if (pos - 1.5) <= it.seg.src_end and it.seg.src_start <= (pos + 60.0)
        ]
        if urgent:
            urgent.sort(key=lambda it: (it.attempts, max(0.0, it.seg.src_start - pos), it.seq_order))
            return urgent[0], 0.0

        min_round = min(it.attempts for it in ready)
        same_round = [it for it in ready if it.attempts == min_round]
        span = max(1, self._next_seq)
        same_round.sort(key=lambda it: ((it.seq_order - self._rr_cursor - 1) % span, it.seq_order))
        picked = same_round[0]
        self._rr_cursor = picked.seq_order
        return picked, 0.0

    def _strategy_for_attempt(self, seg: DubSegment, attempt_no: int) -> dict[str, object]:
        base_txt = (seg.dst_text or seg.src_text or "").strip()
        sibling = fallback_sibling_edge_voice(self._pipeline._cfg.tts.voice)
        mithi_avail = self._pipeline._mithi_available()
        if attempt_no <= 0:
            return {"max_attempts": 2, "attempt_timeout_s": 14.0, "override_rate": "+0%"}
        if attempt_no == 1:
            if sibling:
                return {
                    "max_attempts": 2,
                    "attempt_timeout_s": 14.0,
                    "override_rate": "+0%",
                    "override_voice": sibling,
                }
            if mithi_avail:
                return {"max_attempts": 2, "attempt_timeout_s": 15.0, "override_engine": "mithi"}
            return {
                "max_attempts": 2,
                "attempt_timeout_s": 15.0,
                "override_rate": "+0%",
                "override_text": _simplify_text_for_tts(base_txt),
            }
        if attempt_no == 2:
            if mithi_avail:
                return {"max_attempts": 2, "attempt_timeout_s": 15.0, "override_engine": "mithi"}
            if sibling:
                return {
                    "max_attempts": 2,
                    "attempt_timeout_s": 14.0,
                    "override_rate": "+0%",
                    "override_voice": sibling,
                    "override_text": _simplify_text_for_tts(base_txt),
                }
        clean_txt = _simplify_text_for_tts(base_txt)
        eng = "mithi" if (mithi_avail and attempt_no % 2 == 1) else None
        voice_fb = sibling if (eng is None and sibling) else None
        return {
            "max_attempts": 2,
            "attempt_timeout_s": 16.0,
            "override_rate": "+0%",
            "override_text": clean_txt,
            "override_engine": eng,
            "override_voice": voice_fb,
        }

    def _run_loop(self) -> None:
        while not self._pipeline._is_stale(self._gen, self._token):
            with self._cv:
                item, wait_s = self._pick_next_locked(time.monotonic())
                if item is None:
                    if self._discovery_done and not any(not it.exhausted for it in self._items.values()):
                        break
                    self._cv.wait(timeout=wait_s)
                    continue
                attempt_no = item.attempts
                seg = item.seg
                target_dur_s = item.target_dur_s
                others_ready = sum(
                    1
                    for it in self._items.values()
                    if not it.exhausted and it.seg.id != seg.id
                )

            strat = self._strategy_for_attempt(seg, attempt_no)
            outcome = self._pipeline._prepare_segment_tts(
                seg,
                target_dur_s,
                self._gen,
                self._token,
                max_attempts=int(strat["max_attempts"]),  # type: ignore[arg-type]
                attempt_timeout_s=float(strat["attempt_timeout_s"]),  # type: ignore[arg-type]
                override_rate=strat.get("override_rate"),  # type: ignore[arg-type]
                override_engine=strat.get("override_engine"),  # type: ignore[arg-type]
                override_text=strat.get("override_text"),  # type: ignore[arg-type]
                override_voice=strat.get("override_voice"),  # type: ignore[arg-type]
            )
            if outcome.cancelled_or_stale or self._pipeline._is_stale(self._gen, self._token):
                break

            if not outcome.had_failure and outcome.new_status == "ready":
                with self._cv:
                    self._items.pop(seg.id, None)
                    done_all = self._discovery_done and len(self._items) == 0
                    sidecar = self._sidecar_path
                self._pipeline._commit_segment_tts(outcome, self._gen, self._token)
                self._pipeline._save_partial_sidecar_throttled()
                if done_all:
                    self._pipeline._finalize_sidecar_and_export(self._gen, self._token, sidecar)
                    break
            else:
                with self._cv:
                    cur = self._items.get(seg.id)
                    if cur is not None:
                        cur.attempts += 1
                        if cur.attempts >= self.MAX_ROUNDS:
                            cur.exhausted = True
                            logger.warning(
                                "TTS error pool exhausted %d recovery rounds for seg %d [%.1f..%.1fs]",
                                self.MAX_ROUNDS,
                                seg.id,
                                seg.src_start,
                                seg.src_end,
                            )
                        else:
                            cooldown_s = min(15.0, 1.5 * (2 ** min(cur.attempts - 1, 3)))
                            cur.next_retry_at = time.monotonic() + cooldown_s
                if others_ready > 0 and not self._pipeline._is_stale(self._gen, self._token):
                    try:
                        self._token.sleep(0.25)
                    except CancelledError:
                        break


class DubPipeline(QObject):
    """
    Runs ASR + parallel Translation & async Edge/Mithi TTS for committed sentences.
    """

    stage_changed = Signal(str)          # human-readable stage key/text
    error_occurred = Signal(str)
    network_degraded = Signal(bool, str) # is_degraded, reason
    same_language_detected = Signal(str) # language name
    startup_ready = Signal(int)          # generation id
    dub_script_saved = Signal(str)       # path to saved .dub file
    dub_audio_saved = Signal(str)        # path to saved .dub.opus file
    tts_engine_changed = Signal(str)     # "mithi" or "edge" — which engine synthesized last clip
    translation_provider_changed = Signal(str)  # display name of active translation provider
    offline_tts_warning = Signal(str, bool)  # (reason, is_strict) — emitted once when Mithi v1 Flash falls back to Edge TTS
    coverage_changed = Signal()          # emitted when ready or translated intervals advance

    def __init__(
        self,
        cfg: AppConfig,
        cache: CacheManager,
        tts: EdgeTTSProvider,
        timeline: DubTimeline,
        models_dir: Path,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._cfg = cfg
        self._cache = cache
        self._tts = tts
        self._auto_tts = AutoTTSProvider(tts, models_dir)
        self._timeline = timeline
        self._models_dir = models_dir

        self._lock = threading.RLock()
        self._generation: int = 0
        self._cancel_token = CancellationToken(0)
        self._asr_thread: threading.Thread | None = None
        self._post_executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix="DubTrans")
        self._tts_executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix="DubTTS")
        self._mithi_tts_sem = threading.Semaphore(max(1, min(2, int(cfg.tts.concurrency or 2))))
        self._sidecar_save_lock = threading.Lock()
        self._last_sidecar_save_ts: float = 0.0
        self._export_lock = threading.Lock()
        self._exported_gen: int = -1

        self._file_path: str = ""
        self._file_fingerprint: str = ""
        self._duration: float = 0.0
        self._audio_track: int = 0
        self._playhead: float = 0.0
        self._playhead_cv = threading.Condition()

        self._detected_src_lang: str | None = None
        self._lang_votes: dict[str, int] = {}
        self._degraded: bool = False
        self._startup_emitted: bool = False
        self._offline_warned: bool = False  # warn only once per pipeline lifetime
        self._asr_coverage = CoverageLedger()
        self._coverage = CoverageLedger()
        self._translated_coverage = CoverageLedger()
        self._skipped_error_spans: list[tuple[float, float]] = []
        self._active_range_ctxs: list[_RangeTranslateContext] = []
        self._error_pool: _TTSErrorPool | None = None
        self._state_owner_key: tuple[str, str, int, str] | None = None
        self._state_save_lock = threading.Lock()
        self._last_state_save_ts: float = 0.0
        self._loaded_state_complete: bool = False

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def is_degraded(self) -> bool:
        return self._degraded

    def update_playhead(self, pos: float) -> None:
        with self._playhead_cv:
            self._playhead = pos
            self._playhead_cv.notify_all()
        with self._lock:
            ep = self._error_pool
        if ep is not None:
            ep.wake()

    def update_config(self, cfg: AppConfig) -> None:
        self._cfg = cfg

    def _wake_range_contexts_locked(self) -> None:
        for rctx in self._active_range_ctxs:
            with rctx.cv:
                rctx.cv.notify_all()
        self._active_range_ctxs.clear()
        if self._error_pool is not None:
            self._error_pool.wake()

    def is_position_covered(self, pos: float) -> bool:
        """Return True if `pos` is already covered in the rendered coverage ledger."""
        with self._lock:
            dur = self._duration
        if dur <= 0.0:
            return False
        p = max(0.0, float(pos))
        end = min(dur, p + 0.5)
        if end <= p:
            return self._coverage.is_covered(max(0.0, p - 0.5), p)
        return self._coverage.is_covered(p, end)

    def get_dub_progress_intervals(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Return merged (ready_intervals, translated_only_intervals) for accurate UI timeline progress."""
        covered = [(iv.start, iv.end) for iv in self._coverage.get_covered_intervals()]
        ready_segs = [(s.src_start, s.src_end) for s in self._timeline.registry.get_all_ready()]
        ws = self._timeline.window_start
        ru = self._timeline.ready_until
        ready_raw = [*covered, *ready_segs]
        if ru > ws:
            ready_raw.append((ws, ru))
        ready_merged = merge_intervals(ready_raw, tolerance=0.5)

        all_segs = self._timeline.get_all()
        failed_speech = [
            (s.src_start, s.src_end)
            for s in all_segs
            if s.status == "failed" and not _is_sound_tag_text(s.src_text)
        ]
        with self._lock:
            skipped_spans = list(self._skipped_error_spans)
        blocked = [*failed_speech, *skipped_spans]
        if blocked:
            ready_merged = subtract_intervals(ready_merged, blocked)

        trans_cov = [(iv.start, iv.end) for iv in self._translated_coverage.get_covered_intervals()]
        translated_raw = [
            *trans_cov,
            *((s.src_start, s.src_end) for s in all_segs if s.status == "translated"),
        ]
        translated_merged = merge_intervals(translated_raw, tolerance=0.5)
        if ready_merged:
            translated_merged = subtract_intervals(translated_merged, ready_merged)
        return ready_merged, translated_merged

    def _compute_owner_key(self, file_fingerprint: str, audio_track: int) -> tuple[str, str, int, str]:
        return (
            file_fingerprint,
            self._cfg.dub.target_language,
            max(0, int(audio_track)),
            self._cfg.dub.source_language,
        )

    def has_preserved_state_for(self, file_path: str, audio_track: int | None = None) -> bool:
        """Return True if preserved in-memory dub/subtitle state matches `file_path`."""
        if not file_path:
            return False
        with self._lock:
            owner = self._state_owner_key
            if owner is None:
                return False
            if self._file_path != file_path and owner[0] != compute_file_fingerprint(file_path):
                return False
            if owner[1] != self._cfg.dub.target_language or owner[3] != self._cfg.dub.source_language:
                return False
            if audio_track is not None and owner[2] != max(0, int(audio_track)):
                return False
            return bool(
                self._timeline.get_all()
                or self._coverage.get_covered_intervals()
                or self._translated_coverage.get_covered_intervals()
                or self._asr_coverage.get_covered_intervals()
            )

    def _save_dub_state(self, *, complete: bool = False, throttle_s: float = 0.0) -> None:
        """Persist complete/partial dubbing & Whisper subtitle state inside the single DB container."""
        with self._lock:
            owner = self._state_owner_key
            if owner is None:
                return
            dur = float(self._duration)
            det_lang = self._detected_src_lang
            votes = dict(self._lang_votes)
            skipped = [[float(s), float(e)] for s, e in self._skipped_error_spans]
            is_complete = bool(complete or self._loaded_state_complete)
        if throttle_s > 0.0 and not complete:
            now = time.monotonic()
            with self._state_save_lock:
                if (now - self._last_state_save_ts) < throttle_s:
                    return
                self._last_state_save_ts = now
        elif complete:
            with self._state_save_lock:
                self._last_state_save_ts = time.monotonic()

        all_segs = self._timeline.registry.get_all() or self._timeline.get_all()
        asr_ivs = [[float(iv.start), float(iv.end)] for iv in self._asr_coverage.get_covered_intervals()]
        cov_ivs = [[float(iv.start), float(iv.end)] for iv in self._coverage.get_covered_intervals()]
        tr_ivs = [[float(iv.start), float(iv.end)] for iv in self._translated_coverage.get_covered_intervals()]
        if not all_segs and not asr_ivs and not cov_ivs and not tr_ivs:
            return

        payload = {
            "version": 1,
            "complete": is_complete,
            "duration": round(dur, 3),
            "target_language": owner[1],
            "audio_track": owner[2],
            "source_language_cfg": owner[3],
            "detected_src_lang": det_lang,
            "lang_votes": votes,
            "asr_covered_intervals": asr_ivs,
            "covered_intervals": cov_ivs,
            "translated_intervals": tr_ivs,
            "skipped_error_spans": skipped,
            "segments": [
                {
                    "src_start": round(s.src_start, 3),
                    "src_end": round(s.src_end, 3),
                    "src_text": s.src_text,
                    "dst_text": s.dst_text or "",
                    "status": s.status,
                    "clip_key": s.clip_key,
                    "clip_path": str(s.clip_path) if s.clip_path is not None else None,
                    "clip_duration": s.clip_duration,
                }
                for s in sorted(all_segs, key=lambda x: x.src_start)
                if (s.src_text or "").strip()
            ],
            "updated_at": time.time(),
        }
        try:
            self._cache.put_dub_state(make_dub_state_key(*owner), payload)
        except Exception as exc:
            logger.debug("Dub state persist error: %s", exc)

    def _restore_state_from_dict_locked(self, saved: dict, start_pos: float) -> bool:
        """Restore preserved segments/subtitles/coverage from `saved` into active pipeline."""
        if not isinstance(saved, dict) or saved.get("version", 0) < 1:
            return False
        raw_segs = saved.get("segments")
        asr_ivs = saved.get("asr_covered_intervals") or []
        cov_ivs = saved.get("covered_intervals") or []
        tr_ivs = saved.get("translated_intervals") or []
        if not raw_segs and not asr_ivs and not cov_ivs and not tr_ivs:
            return False

        self._detected_src_lang = saved.get("detected_src_lang") or None
        raw_votes = saved.get("lang_votes")
        if isinstance(raw_votes, dict):
            self._lang_votes = {str(k): int(v) for k, v in raw_votes.items()}
        self._loaded_state_complete = bool(saved.get("complete", False))
        for pair in saved.get("skipped_error_spans") or ():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                self._skipped_error_spans.append((float(pair[0]), float(pair[1])))

        for iv in asr_ivs:
            if isinstance(iv, (list, tuple)) and len(iv) == 2 and float(iv[1]) > float(iv[0]):
                self._asr_coverage.add_interval(float(iv[0]), float(iv[1]))
        for iv in cov_ivs:
            if isinstance(iv, (list, tuple)) and len(iv) == 2 and float(iv[1]) > float(iv[0]):
                self._coverage.add_interval(float(iv[0]), float(iv[1]))
        for iv in tr_ivs:
            if isinstance(iv, (list, tuple)) and len(iv) == 2 and float(iv[1]) > float(iv[0]):
                self._translated_coverage.add_interval(float(iv[0]), float(iv[1]))

        missing_ready_spans: list[tuple[float, float]] = []
        restored_segs: list[DubSegment] = []
        seen_keys: set[tuple[float, float, str]] = set()
        for item in raw_segs or ():
            if not isinstance(item, dict):
                continue
            try:
                s_start = float(item["src_start"])
                s_end = float(item["src_end"])
            except (KeyError, TypeError, ValueError):
                continue
            src_txt = str(item.get("src_text") or "").strip()
            if not src_txt or s_end <= s_start or s_start < 0.0:
                continue
            dedup = (round(s_start, 2), round(s_end, 2), src_txt)
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            dst_txt = str(item.get("dst_text") or "") or None
            st = str(item.get("status") or "pending")
            clip_key = item.get("clip_key")
            raw_clip_path = item.get("clip_path")
            clip_path = Path(raw_clip_path) if raw_clip_path else None
            clip_dur = item.get("clip_duration")
            clip_dur_f = float(clip_dur) if clip_dur is not None else None

            if st == "ready":
                has_key_audio = bool(clip_key) and self._cache.has_tts_bytes(str(clip_key))
                has_file_audio = clip_path is not None and clip_path.exists()
                if not has_key_audio and not has_file_audio:
                    # Cache evicted clip: self-heal cleanly by regenerating TTS/translation only
                    clip_key = None
                    clip_path = None
                    clip_dur_f = None
                    st = "translated" if (dst_txt and normalize_tts_text(dst_txt)) else "pending"
                    missing_ready_spans.append((s_start, s_end))
                elif has_key_audio:
                    clip_path = None
            elif st not in ("pending", "translated", "failed"):
                st = "translated" if dst_txt else "pending"

            restored_segs.append(
                DubSegment(
                    id=self._timeline.allocate_id(),
                    src_start=s_start,
                    src_end=s_end,
                    src_text=src_txt,
                    dst_text=dst_txt,
                    clip_path=clip_path,
                    clip_key=str(clip_key) if clip_key else None,
                    clip_duration=clip_dur_f,
                    status=st,  # type: ignore[arg-type]
                )
            )
            self._asr_coverage.add_interval(s_start, s_end)

        if missing_ready_spans:
            self._loaded_state_complete = False
            kept_cov = subtract_intervals(
                [(iv.start, iv.end) for iv in self._coverage.get_covered_intervals()],
                missing_ready_spans,
            )
            self._coverage.clear()
            for iv_s, iv_e in kept_cov:
                self._coverage.add_interval(iv_s, iv_e)
            for ms, me in missing_ready_spans:
                self._translated_coverage.add_interval(ms, me)

        if restored_segs:
            self._timeline.add_segments(restored_segs)
            self._timeline.reposition_preserving_progress(
                start_pos, covered_until=self._coverage.covered_end_from(start_pos)
            )
            logger.info(
                "Restored preserved dub state: %d segments (%d ready)",
                len(restored_segs),
                sum(1 for s in restored_segs if s.status == "ready"),
            )
            return True
        return bool(asr_ivs or cov_ivs or tr_ivs)

    def restore_saved_state_preview(
        self,
        file_path: str,
        duration: float,
        audio_track: int = 0,
        start_pos: float = 0.0,
    ) -> bool:
        """Load saved dub/Whisper subtitle state on file open without starting synthesis."""
        if not file_path:
            return False
        with self._lock:
            fp = compute_file_fingerprint(file_path)
            owner = self._compute_owner_key(fp, audio_track)
            if self._state_owner_key == owner and (
                self._timeline.get_all()
                or self._coverage.get_covered_intervals()
                or self._translated_coverage.get_covered_intervals()
            ):
                return True
            saved = self._cache.get_dub_state(make_dub_state_key(*owner))
            if saved is None:
                return False
            self._timeline.reset(window_start=start_pos)
            self._detected_src_lang = None
            self._lang_votes.clear()
            self._asr_coverage.clear()
            self._coverage.clear()
            self._translated_coverage.clear()
            self._skipped_error_spans.clear()
            self._exported_gen = -1
            self._loaded_state_complete = False
            self._file_path = file_path
            self._file_fingerprint = fp
            self._duration = max(0.0, float(duration))
            self._audio_track = max(0, int(audio_track))
            self._state_owner_key = owner
            return self._restore_state_from_dict_locked(saved, start_pos)

    def start(
        self,
        file_path: str,
        duration: float,
        start_pos: float = 0.0,
        audio_track: int = 0,
        keep_existing_before: float | None = None,
    ) -> int:
        """Start (or resume/re-anchor) the dubbing pipeline at `start_pos`. Returns new generation."""
        with self._lock:
            prev_owner = self._state_owner_key
            fp = compute_file_fingerprint(file_path)
            new_owner = self._compute_owner_key(fp, audio_track)
            if prev_owner is not None and prev_owner != new_owner:
                self._save_dub_state(complete=self._loaded_state_complete)

            self._cancel_token.cancel()
            self._generation += 1
            self._wake_range_contexts_locked()
            self._error_pool = None
            gen = self._generation
            token = CancellationToken(gen)
            self._cancel_token = token

            self._file_path = file_path
            self._file_fingerprint = fp
            self._duration = max(0.0, float(duration))
            self._audio_track = max(0, int(audio_track))
            self._playhead = max(0.0, float(start_pos))
            self._degraded = False
            self._startup_emitted = False

            same_owner_in_mem = (prev_owner == new_owner) and (
                keep_existing_before is not None
                or bool(self._timeline.get_all())
                or bool(self._coverage.get_covered_intervals())
                or bool(self._translated_coverage.get_covered_intervals())
                or bool(self._asr_coverage.get_covered_intervals())
            )
            self._state_owner_key = new_owner

            if same_owner_in_mem:
                covered_end = self._coverage.covered_end_from(start_pos)
                self._timeline.reposition_preserving_progress(start_pos, covered_until=covered_end)
            else:
                self._timeline.reset(window_start=start_pos)
                self._detected_src_lang = None
                self._lang_votes.clear()
                self._asr_coverage.clear()
                self._coverage.clear()
                self._translated_coverage.clear()
                self._skipped_error_spans.clear()
                self._exported_gen = -1
                self._loaded_state_complete = False
                saved = self._cache.get_dub_state(make_dub_state_key(*new_owner))
                if saved is not None:
                    self._restore_state_from_dict_locked(saved, start_pos)

        with self._playhead_cv:
            self._playhead_cv.notify_all()

        self._asr_thread = threading.Thread(
            target=self._asr_worker,
            args=(gen, token, start_pos),
            name=f"DubASR-g{gen}",
            daemon=True,
        )
        self._asr_thread.start()
        return gen

    def stop(self) -> None:
        with self._lock:
            self._cancel_token.cancel()
            self._generation += 1
            self._wake_range_contexts_locked()
            self._save_dub_state(complete=self._loaded_state_complete, throttle_s=0.0)
        with self._playhead_cv:
            self._playhead_cv.notify_all()

    def shutdown(self) -> None:
        self.stop()
        for ex in (self._post_executor, self._tts_executor):
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    def _is_stale(self, gen: int, token: CancellationToken) -> bool:
        return token.is_cancelled or gen != self.generation

    def _resolve_model_dir(self) -> Path:
        if self._cfg.model.dir and Path(self._cfg.model.dir).exists():
            return Path(self._cfg.model.dir)
        return self._models_dir / self._cfg.model.id

    @staticmethod
    def _dub_sidecar_path(file_path: str) -> Path | None:
        if not file_path:
            return None
        if "://" in file_path:
            from .stream import StreamManager
            return StreamManager.get_sidecar_path(file_path)
        p = Path(file_path)
        if p.exists() and p.is_file():
            return p.with_suffix(".dub")
        return None

    @staticmethod
    def _load_dub_sidecar(
        sidecar: Path | None,
        target_lang: str,
        *,
        duration: float = 0.0,
        require_complete: bool = False,
    ) -> list[dict] | None:
        if sidecar is None or not sidecar.exists():
            return None
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if data.get("version", 1) < 3:
                return None
            if data.get("target_language") != target_lang:
                return None
            raw_segs = data.get("segments")
            if not (isinstance(raw_segs, list) and raw_segs):
                return None
            segs: list[dict] = []
            for item in raw_segs:
                if not isinstance(item, dict):
                    continue
                try:
                    s_start = float(item["src_start"])
                    s_end = float(item["src_end"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (math.isfinite(s_start) and math.isfinite(s_end)) or s_end <= s_start or s_start < 0.0:
                    continue
                segs.append(item)
            if not segs:
                return None
            if require_complete:
                if "complete" in data:
                    if data.get("complete") is not True:
                        logger.info(
                            "Ignoring partial .dub sidecar %s (%d segments, complete=%r)",
                            sidecar,
                            len(segs),
                            data.get("complete"),
                        )
                        return None
                else:
                    # Legacy v3 .dub saved before the `complete` flag existed:
                    # ensure segments reasonably span the full video rather than an interrupted snippet.
                    eff_dur = float(duration or data.get("duration") or 0.0)
                    if eff_dur > 60.0:
                        min_s = min(float(s.get("src_start", 0.0)) for s in segs)
                        max_e = max(float(s.get("src_end", 0.0)) for s in segs)
                        if min_s > 45.0 or max_e < (eff_dur - 45.0):
                            logger.info(
                                "Ignoring incomplete legacy .dub sidecar %s (covers %.1f..%.1fs of %.1fs)",
                                sidecar,
                                min_s,
                                max_e,
                                eff_dur,
                            )
                            return None
            # Merge legacy comma-split sidecar rows so TTS always receives complete sentences
            coalesced: list[dict] = []
            for item in segs:
                if coalesced:
                    prev = coalesced[-1]
                    prev_src = str(prev.get("src_text", "")).rstrip()
                    gap_s = float(item["src_start"]) - float(prev["src_end"])
                    if prev_src and prev_src[-1] in CLAUSE_PUNCT and gap_s <= 2.5:
                        prev_dst = str(prev.get("dst_text", "")).strip()
                        cur_dst = str(item.get("dst_text", "")).strip()
                        coalesced[-1] = {
                            "src_start": float(prev["src_start"]),
                            "src_end": float(item["src_end"]),
                            "src_text": f"{prev_src} {str(item.get('src_text', '')).strip()}".strip(),
                            "dst_text": f"{prev_dst} {cur_dst}".strip() if (prev_dst or cur_dst) else "",
                        }
                        continue
                coalesced.append(item)
            return coalesced
        except Exception as exc:
            logger.warning("Failed to read .dub sidecar %s: %s", sidecar, exc)
        return None

    @staticmethod
    def _save_dub_sidecar(
        sidecar: Path | None,
        target_lang: str,
        src_lang: str,
        duration: float,
        segments: list[DubSegment],
        *,
        complete: bool = False,
    ) -> bool:
        if sidecar is None or not segments:
            return False
        try:
            ordered = sorted(segments, key=lambda s: s.src_start)
            payload = {
                "version": 3,
                "complete": bool(complete),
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
                    if s.src_text.strip()
                ],
            }
            tmp_path: Path | None = None
            fd, tmp_name = tempfile.mkstemp(prefix=f".{sidecar.name}.", suffix=".tmp", dir=str(sidecar.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                    f.flush()
                os.replace(tmp_name, sidecar)
                tmp_path = None
                return True
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Failed to save .dub sidecar %s: %s", sidecar, exc)
            return False

    def _mithi_provider(self):
        return getattr(self._auto_tts, "mithi", getattr(self._auto_tts, "_mithi", None))

    def _mithi_available(self) -> bool:
        m = self._mithi_provider()
        return bool(m is not None and m.is_available(self._cfg.dub.target_language))

    def _should_use_mithi_for_cfg(self, engine_override: str | None = None) -> bool:
        eng = engine_override or self._cfg.tts.engine
        return eng == "mithi" or (eng == "auto" and self._mithi_available())

    @staticmethod
    def _call_synth_cached(
        fn: Callable[..., tuple[Path, float]],
        *args,
        max_attempts: int | None = None,
        attempt_timeout_s: float | None = None,
        adaptive_rate: bool | None = None,
        **kwargs,
    ) -> tuple[Path, float]:
        if max_attempts is not None or adaptive_rate is not None:
            try:
                params = inspect.signature(fn).parameters
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                if max_attempts is not None:
                    if accepts_var_kw or "max_attempts" in params:
                        kwargs["max_attempts"] = max_attempts
                    if attempt_timeout_s is not None and (accepts_var_kw or "attempt_timeout_s" in params):
                        kwargs["attempt_timeout_s"] = attempt_timeout_s
                if adaptive_rate is not None and (accepts_var_kw or "adaptive_rate" in params):
                    kwargs["adaptive_rate"] = adaptive_rate
            except (TypeError, ValueError):
                pass
        return fn(*args, **kwargs)

    def _finalize_sidecar_and_export(
        self,
        gen: int,
        token: CancellationToken,
        sidecar: Path | None,
    ) -> None:
        if self._is_stale(gen, token) or self._degraded:
            return
        all_segs = self._timeline.registry.get_all_ready() or self._timeline.get_all()
        with self._lock:
            self._loaded_state_complete = True
        self._save_dub_state(complete=True, throttle_s=0.0)
        if all_segs and self._save_dub_sidecar(
            sidecar,
            self._cfg.dub.target_language,
            self._detected_src_lang or self._cfg.dub.source_language,
            self._duration,
            all_segs,
            complete=True,
        ):
            self.dub_script_saved.emit(str(sidecar))
        self._maybe_export_dub_audio(gen, token)

    def _recover_empty_translation(
        self,
        seg: DubSegment,
        token: CancellationToken,
    ) -> str:
        """Recover spoken text when a translation engine returned empty/punctuation for non-tag speech."""
        src_txt = (seg.src_text or "").strip()
        if not src_txt or _is_sound_tag_text(src_txt):
            return ""
        dst_lang = self._cfg.dub.target_language
        src_lang = self._detected_src_lang or self._cfg.dub.source_language
        try:
            g_prov = GoogleTranslatorProvider(timeout_s=min(10, int(self._cfg.translate.timeout_s)))
            res = g_prov.translate([src_txt], src_lang, dst_lang, cancel_token=token)
            if res and normalize_tts_text(res[0]):
                return res[0].strip()
        except CancelledError:
            raise
        except Exception as exc:
            logger.debug("Empty-translation recovery via Google failed for seg %d (%s)", seg.id, exc)
        return src_txt

    def _prepare_segment_tts(
        self,
        seg: DubSegment,
        target_dur_s: float | None,
        gen: int,
        token: CancellationToken,
        *,
        max_attempts: int = 3,
        attempt_timeout_s: float = 14.0,
        override_rate: str | None = None,
        override_engine: str | None = None,
        override_text: str | None = None,
        override_voice: str | None = None,
    ) -> _TTSSynthOutcome:
        """Synthesize one segment without mutating timeline/coverage until head commits."""
        if self._is_stale(gen, token):
            return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)

        txt = override_text if override_text is not None else (seg.dst_text or "")
        recovered_dst_text: str | None = None
        is_sound_tag = _is_sound_tag_text(seg.src_text)
        if not txt.strip() or not normalize_tts_text(txt):
            if is_sound_tag:
                return _TTSSynthOutcome(
                    seg=seg,
                    new_status="failed",
                    coverage_span=(seg.src_start, seg.src_end),
                )
            txt = self._recover_empty_translation(seg, token)
            if self._is_stale(gen, token):
                return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
            if not txt.strip() or not normalize_tts_text(txt):
                return _TTSSynthOutcome(seg=seg, new_status="failed", had_failure=True)
            recovered_dst_text = txt

        eff_engine = override_engine or self._cfg.tts.engine
        eff_voice = override_voice or self._cfg.tts.voice
        eff_rate = override_rate if override_rate is not None else self._cfg.tts.rate
        eff_target = None if override_rate is not None else target_dur_s
        use_mithi_sem = self._should_use_mithi_for_cfg(eff_engine)
        will_use_edge_directly = not use_mithi_sem and (
            eff_engine == "edge" or (eff_engine == "auto" and not self._mithi_available())
        )
        def _do_auto_synth() -> tuple[Path | None, str | None, bytes | None, float]:
            bytes_fn = (
                getattr(self._auto_tts, "synthesize_cached_bytes", None)
                if "synthesize_cached" not in getattr(self._auto_tts, "__dict__", {})
                else None
            )
            if callable(bytes_fn):
                k, d_bytes, d_dur = self._call_synth_cached(
                    bytes_fn,
                    self._cache,
                    txt,
                    eff_voice,
                    eff_rate,
                    self._cfg.tts.pitch,
                    self._cfg.tts.volume,
                    engine=eff_engine,
                    lang_code=self._cfg.dub.target_language,
                    mithi_voice=self._cfg.tts.mithi_voice,
                    cancel_token=token,
                    target_duration_s=target_dur_s,
                    min_audio_speed=self._cfg.dub.min_audio_speed,
                    max_audio_speed=self._cfg.dub.max_audio_speed,
                    max_video_speed=self._cfg.dub.max_video_speed,
                    max_attempts=max_attempts,
                    attempt_timeout_s=attempt_timeout_s,
                    adaptive_rate=(override_rate is None),
                )
                return None, k, d_bytes, d_dur
            c_path, c_dur = self._call_synth_cached(
                self._auto_tts.synthesize_cached,
                self._cache,
                txt,
                eff_voice,
                eff_rate,
                self._cfg.tts.pitch,
                self._cfg.tts.volume,
                engine=eff_engine,
                lang_code=self._cfg.dub.target_language,
                mithi_voice=self._cfg.tts.mithi_voice,
                cancel_token=token,
                target_duration_s=target_dur_s,
                min_audio_speed=self._cfg.dub.min_audio_speed,
                max_audio_speed=self._cfg.dub.max_audio_speed,
                max_video_speed=self._cfg.dub.max_video_speed,
                max_attempts=max_attempts,
                attempt_timeout_s=attempt_timeout_s,
                adaptive_rate=(override_rate is None),
            )
            return c_path, None, None, c_dur

        def _do_edge_fb_synth(fb_rate: str) -> tuple[Path | None, str | None, bytes | None, float]:
            edge_obj = getattr(self._auto_tts, "edge", None)
            edge_bytes_fn = (
                getattr(edge_obj, "synthesize_cached_bytes", None)
                if edge_obj is not None and "synthesize_cached" not in getattr(edge_obj, "__dict__", {})
                else None
            )
            if callable(edge_bytes_fn):
                k, d_bytes, d_dur = self._call_synth_cached(
                    edge_bytes_fn,
                    self._cache,
                    txt,
                    eff_voice,
                    fb_rate,
                    self._cfg.tts.pitch,
                    self._cfg.tts.volume,
                    cancel_token=token,
                    max_attempts=max_attempts,
                    attempt_timeout_s=attempt_timeout_s,
                )
                d_bytes, d_dur = maybe_fit_cached_tts_bytes(
                    self._cache,
                    k,
                    d_bytes,
                    d_dur,
                    target_dur_s,
                    max_audio_speed=self._cfg.dub.max_audio_speed,
                )
                return None, k, d_bytes, d_dur
            c_path, c_dur = self._call_synth_cached(
                self._auto_tts.edge.synthesize_cached,
                self._cache,
                txt,
                eff_voice,
                fb_rate,
                self._cfg.tts.pitch,
                self._cfg.tts.volume,
                cancel_token=token,
                max_attempts=max_attempts,
                attempt_timeout_s=attempt_timeout_s,
            )
            cleaned_fb = normalize_tts_text(txt)
            if cleaned_fb:
                c_dur = maybe_fit_cached_tts_clip(
                    self._cache,
                    make_tts_key(cleaned_fb, eff_voice, fb_rate, self._cfg.tts.pitch, self._cfg.tts.volume),
                    c_path,
                    c_dur,
                    target_dur_s,
                    max_audio_speed=self._cfg.dub.max_audio_speed,
                )
            return c_path, None, None, c_dur

        try:
            if use_mithi_sem:
                with self._mithi_tts_sem:
                    if self._is_stale(gen, token):
                        return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
                    clip_path, clip_key, clip_bytes, dur = _do_auto_synth()
            else:
                clip_path, clip_key, clip_bytes, dur = _do_auto_synth()
            if self._is_stale(gen, token):
                return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
            return _TTSSynthOutcome(
                seg=seg,
                new_status="ready",
                clip_path=clip_path,
                clip_key=clip_key,
                clip_bytes=clip_bytes,
                clip_duration=dur,
                recovered_dst_text=recovered_dst_text,
                engine_used="mithi" if use_mithi_sem else "edge",
                coverage_span=(seg.src_start, seg.src_end),
                network_degraded_state=(False, ""),
            )
        except CancelledError:
            return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
        except OfflineTTSUnavailableError as exc:
            try:
                eff_fb_rate = override_rate if override_rate is not None else self._estimate_edge_rate(txt, eff_target)
                clip_path, clip_key, clip_bytes, dur = _do_edge_fb_synth(eff_fb_rate)
                if self._is_stale(gen, token):
                    return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
                return _TTSSynthOutcome(
                    seg=seg,
                    new_status="ready",
                    clip_path=clip_path,
                    clip_key=clip_key,
                    clip_bytes=clip_bytes,
                    clip_duration=dur,
                    recovered_dst_text=recovered_dst_text,
                    engine_used="edge",
                    coverage_span=(seg.src_start, seg.src_end),
                    offline_warn_msg=str(exc),
                    network_degraded_state=(False, ""),
                )
            except CancelledError:
                return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
            except Exception as edge_exc:
                logger.warning("Edge TTS fallback also failed for seg %d (%s)", seg.id, edge_exc)
                return _TTSSynthOutcome(
                    seg=seg,
                    new_status="failed",
                    recovered_dst_text=recovered_dst_text,
                    offline_warn_msg=str(exc),
                    network_degraded_state=(True, str(edge_exc)),
                    had_failure=True,
                )
        except Exception as exc:
            if will_use_edge_directly:
                # Edge TTS already executed its attempt budget; defer immediately instead of duplicating 4 more tries
                logger.warning("TTS failed after %d tries for seg %d (%s); deferring to recovery pool", max_attempts, seg.id, exc)
                return _TTSSynthOutcome(
                    seg=seg,
                    new_status="failed",
                    recovered_dst_text=recovered_dst_text,
                    had_failure=True,
                )
            logger.warning("TTS failed for seg %d (%s), retrying with Edge TTS fallback", seg.id, exc)
            try:
                eff_fb_rate = override_rate if override_rate is not None else self._estimate_edge_rate(txt, eff_target)
                clip_path, clip_key, clip_bytes, dur = _do_edge_fb_synth(eff_fb_rate)
                if self._is_stale(gen, token):
                    return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
                return _TTSSynthOutcome(
                    seg=seg,
                    new_status="ready",
                    clip_path=clip_path,
                    clip_key=clip_key,
                    clip_bytes=clip_bytes,
                    clip_duration=dur,
                    recovered_dst_text=recovered_dst_text,
                    engine_used="edge",
                    coverage_span=(seg.src_start, seg.src_end),
                )
            except CancelledError:
                return _TTSSynthOutcome(seg=seg, cancelled_or_stale=True)
            except Exception as final_exc:
                logger.warning("Final TTS fallback failed for seg %d (%s)", seg.id, final_exc)
                return _TTSSynthOutcome(
                    seg=seg,
                    new_status="failed",
                    recovered_dst_text=recovered_dst_text,
                    had_failure=True,
                )

    def _commit_segment_tts(
        self,
        outcome: _TTSSynthOutcome,
        gen: int,
        token: CancellationToken,
    ) -> bool:
        """Apply prepared TTS outcome strictly in chronological commit order."""
        if outcome.cancelled_or_stale or self._is_stale(gen, token):
            return True

        seg = outcome.seg
        if outcome.recovered_dst_text is not None:
            seg.dst_text = outcome.recovered_dst_text
        if outcome.offline_warn_msg is not None and not self._offline_warned:
            self._offline_warned = True
            self.offline_tts_warning.emit(outcome.offline_warn_msg, self._cfg.tts.engine == "mithi")
        if outcome.new_status is not None:
            seg.status = outcome.new_status
        if outcome.clip_path is not None or outcome.clip_key is not None or outcome.clip_bytes is not None:
            seg.clip_path = outcome.clip_path
            seg.clip_key = outcome.clip_key
            seg.clip_bytes = outcome.clip_bytes
            seg.clip_duration = outcome.clip_duration
        if outcome.engine_used is not None:
            self._auto_tts.last_engine_used = outcome.engine_used
            self.tts_engine_changed.emit(outcome.engine_used)
        if outcome.network_degraded_state is not None:
            is_deg, deg_msg = outcome.network_degraded_state
            if is_deg and not self._degraded:
                self._degraded = True
                self.network_degraded.emit(True, deg_msg)
            elif not is_deg and self._degraded:
                self._degraded = False
                self.network_degraded.emit(False, "")
        if outcome.coverage_span is not None:
            self._coverage.add_interval(outcome.coverage_span[0], outcome.coverage_span[1])

        self._timeline.notify_segment_updated(seg)
        self.coverage_changed.emit()

        if not outcome.had_failure and outcome.new_status == "ready":
            with self._lock:
                ep = self._error_pool
            if ep is not None:
                ep.on_network_healthy()
        return not outcome.had_failure

    def _synthesize_one_segment(
        self,
        seg: DubSegment,
        target_dur_s: float | None,
        gen: int,
        token: CancellationToken,
    ) -> bool:
        """Synthesize one segment via AutoTTS with Mithi->Edge fallback. Returns True if TTS succeeded."""
        outcome = self._prepare_segment_tts(seg, target_dur_s, gen, token)
        return self._commit_segment_tts(outcome, gen, token)

    def _synthesize_segments_windowed(
        self,
        segs: list[DubSegment],
        slot_map: dict[int, float | None],
        gen: int,
        token: CancellationToken,
        *,
        window_size: int = 3,
        on_committed: Callable[[int, bool], None] | None = None,
        error_pool: _TTSErrorPool | None = None,
    ) -> bool:
        """Synthesize `segs` through a 3-slot sliding window, committing strictly in order."""
        if not segs:
            return True
        all_ok = True

        def _commit_one(seq: int, seg: DubSegment, outcome: _TTSSynthOutcome) -> None:
            nonlocal all_ok
            ok = self._commit_segment_tts(outcome, gen, token)
            if not ok:
                all_ok = False
                if (
                    error_pool is not None
                    and not self._is_stale(gen, token)
                    and not _is_sound_tag_text(seg.src_text)
                    and (seg.dst_text or seg.src_text).strip()
                ):
                    error_pool.enqueue(seg, slot_map.get(seg.id))
            if on_committed is not None and not self._is_stale(gen, token):
                on_committed(seq, ok)

        window: _OrderedSlidingWindow[DubSegment, _TTSSynthOutcome] = _OrderedSlidingWindow(
            self._tts_executor,
            window_size,
            lambda seg: self._prepare_segment_tts(seg, slot_map.get(seg.id), gen, token),
            _commit_one,
            lambda: self._is_stale(gen, token),
        )
        for seg in segs:
            if self._is_stale(gen, token) or not window.submit(seg):
                break
        window.drain()
        return all_ok

    def _run_from_sidecar(
        self,
        gen: int,
        token: CancellationToken,
        raw_segs: list[dict],
        start_pos: float,
    ) -> None:
        """Synthesize Edge TTS clips directly from a saved .dub script (skips Whisper & AI)."""
        self.stage_changed.emit("dub.stage.tts")
        error_pool = _TTSErrorPool(self, gen, token)
        with self._lock:
            if not self._is_stale(gen, token):
                self._error_pool = error_pool
        all_segs: list[DubSegment] = []
        for item in raw_segs:
            all_segs.append(
                DubSegment(
                    id=self._timeline.allocate_id(),
                    src_start=float(item["src_start"]),
                    src_end=float(item["src_end"]),
                    src_text=str(item.get("src_text", "")),
                    dst_text=str(item.get("dst_text", "")),
                    status="translated",
                )
            )
        self._timeline.add_segments(all_segs)
        self._asr_coverage.add_interval(0.0, self._duration)
        # All ASR segments for the video are known upfront from the complete sidecar;
        # advance ASR frontier so barrier_position() tracks per-segment TTS completion accurately.
        self._timeline.mark_asr_window_done(self._duration, is_last=False)

        forward = [s for s in all_segs if s.src_end > start_pos]
        earlier = [s for s in all_segs if s.src_end <= start_pos]
        startup_end_idx = 2 if (len(forward) >= 2 and (forward[0].src_end - forward[0].src_start) < 1.8) else 1
        slot_map = self._slot_map_for_segments(all_segs)

        def _on_fwd_committed(seq: int, _ok: bool) -> None:
            if (seq + 1) >= startup_end_idx and not self._startup_emitted:
                self._startup_emitted = True
                self.startup_ready.emit(gen)

        self._synthesize_segments_windowed(
            forward,
            slot_map,
            gen,
            token,
            window_size=3,
            on_committed=_on_fwd_committed,
            error_pool=error_pool,
        )
        if self._is_stale(gen, token):
            return

        if not self._startup_emitted:
            self._startup_emitted = True
            self.startup_ready.emit(gen)
        # Keep healthy silence coverage continuous; subtract_intervals keeps failed spans non-green until recovered
        self._coverage.add_interval(start_pos, self._duration)
        self._timeline.mark_forward_done()
        self.coverage_changed.emit()

        self._synthesize_segments_windowed(
            earlier, slot_map, gen, token, window_size=3, error_pool=error_pool
        )
        if self._is_stale(gen, token):
            return

        self._coverage.add_interval(0.0, self._duration)
        self._timeline.mark_asr_window_done(self._duration, True)
        self.coverage_changed.emit()
        error_pool.mark_discovery_done()
        if not error_pool.has_active_items():
            self._maybe_export_dub_audio(gen, token)

    def _estimate_edge_rate(self, txt: str, target_dur_s: float | None) -> str:
        """Estimate EdgeTTS fallback rate using configured voice/video speed limits."""
        rate_fn = getattr(self._auto_tts, "estimate_adaptive_rate", None)
        if not callable(rate_fn):
            return self._cfg.tts.rate
        return rate_fn(
            txt,
            target_dur_s,
            self._cfg.tts.rate,
            self._cfg.tts.voice,
            min_audio_speed=self._cfg.dub.min_audio_speed,
            max_audio_speed=self._cfg.dub.max_audio_speed,
            max_video_speed=self._cfg.dub.max_video_speed,
        )

    def _slot_map_for_segments(self, segs: list[DubSegment]) -> dict[int, float | None]:
        gap_s = self._cfg.dub.inter_sentence_gap_seconds
        bridge_s = self._cfg.dub.max_bridge_gap_seconds
        return {
            s.id: compute_target_slot_seconds(
                s.src_start,
                s.src_end,
                segs[idx + 1].src_start if idx + 1 < len(segs) else None,
                inter_sentence_gap=gap_s,
                max_bridge_gap=bridge_s,
            )
            for idx, s in enumerate(segs)
        }

    def _maybe_export_dub_audio(self, gen: int, token: CancellationToken) -> None:
        with self._export_lock:
            if self._is_stale(gen, token) or self._degraded or self._exported_gen == gen:
                return
            if not self._timeline.is_finished and not self._coverage.is_fully_covered(self._duration):
                return
            opus_path = dub_audio_sidecar_path(self._file_path)
            if opus_path is None:
                return
            all_segs = self._timeline.registry.get_all_ready() or self._timeline.get_all()
            if not all_segs:
                return
            self._exported_gen = gen
            if export_dub_opus(
                self._duration,
                all_segs,
                opus_path,
                max_audio_speed=self._cfg.dub.max_audio_speed,
                min_audio_speed=self._cfg.dub.min_audio_speed,
                inter_sentence_gap=self._cfg.dub.inter_sentence_gap_seconds,
                max_bridge_gap=self._cfg.dub.max_bridge_gap_seconds,
                cache=self._cache,
            ):
                if not self._is_stale(gen, token):
                    self.dub_audio_saved.emit(str(opus_path))
            else:
                self._exported_gen = -1

    def _resume_incomplete_segments(
        self,
        existing_segs: list[DubSegment],
        gen: int,
        token: CancellationToken,
        start_pos: float,
        error_pool: _TTSErrorPool,
    ) -> None:
        """Resume any preserved pending/translated/failed segments cleanly in chronological order."""
        if self._is_stale(gen, token) or not existing_segs:
            return
        ordered = sorted(existing_segs, key=lambda s: s.src_start)
        slot_map = self._slot_map_for_segments(ordered)

        for s in ordered:
            if (
                s.status == "failed"
                and not _is_sound_tag_text(s.src_text)
                and (s.dst_text or s.src_text).strip()
            ):
                error_pool.enqueue(s, slot_map.get(s.id))

        src_lang_eff = self._detected_src_lang or self._cfg.dub.source_language
        range_ctx = _RangeTranslateContext()
        with self._lock:
            if self._is_stale(gen, token):
                return
            self._active_range_ctxs.append(range_ctx)

        partitions = (
            [s for s in ordered if s.src_end > start_pos and s.status in ("pending", "translated")],
            [s for s in ordered if s.src_end <= start_pos and s.status in ("pending", "translated")],
        )
        for part_idx, part in enumerate(partitions):
            if self._is_stale(gen, token) or not part:
                continue
            pending = [s for s in part if s.status == "pending"]
            for i in range(0, len(pending), 5):
                if self._is_stale(gen, token):
                    return
                batch = pending[i : i + 5]
                first_start = batch[0].src_start
                prior = [s.src_text for s in ordered if s.src_end <= first_start][-4:]
                translated = self._translate_batch_only(
                    range_ctx, batch, src_lang_eff, gen, token, prior_source_lines=prior
                )
                if translated is None or self._is_stale(gen, token):
                    return
                for s, tr_text in zip(batch, translated):
                    s.dst_text = tr_text
                    s.status = "translated"
                self._timeline.notify_segments_translated(batch)
                self._translated_coverage.add_interval(batch[0].src_start, batch[-1].src_end)
                self.coverage_changed.emit()
                self._save_dub_state(complete=False, throttle_s=1.5)

            ready_to_synth = [s for s in part if s.status == "translated"]
            if ready_to_synth and not self._is_stale(gen, token):
                self.stage_changed.emit("dub.stage.tts")

                def _on_resumed_tts(_seq: int, _ok: bool, is_fwd=(part_idx == 0)) -> None:
                    if is_fwd and not self._startup_emitted and not self._is_stale(gen, token):
                        self._startup_emitted = True
                        self.startup_ready.emit(gen)

                self._synthesize_segments_windowed(
                    ready_to_synth,
                    slot_map,
                    gen,
                    token,
                    window_size=3,
                    on_committed=_on_resumed_tts,
                    error_pool=error_pool,
                )
                if not self._is_stale(gen, token):
                    self._save_dub_state(complete=False, throttle_s=1.5)

    def _asr_worker(self, gen: int, token: CancellationToken, start_pos: float) -> None:
        try:
            if not self._file_fingerprint and self._file_path:
                self._file_fingerprint = compute_file_fingerprint(self._file_path)
            if self._state_owner_key is None and self._file_fingerprint:
                self._state_owner_key = self._compute_owner_key(self._file_fingerprint, self._audio_track)

            sidecar = self._dub_sidecar_path(self._file_path)
            has_preserved = bool(
                self._timeline.get_all()
                or self._asr_coverage.get_covered_intervals()
                or self._coverage.get_covered_intervals()
                or self._translated_coverage.get_covered_intervals()
            )
            if not has_preserved:
                cached_script = self._load_dub_sidecar(
                    sidecar,
                    self._cfg.dub.target_language,
                    duration=self._duration,
                    require_complete=True,
                )
                if cached_script is not None:
                    logger.info("Loaded complete .dub script: %s (%d segments)", sidecar, len(cached_script))
                    self._run_from_sidecar(gen, token, cached_script, start_pos)
                    return

            error_pool = _TTSErrorPool(self, gen, token)
            error_pool.set_sidecar_path(sidecar)
            with self._lock:
                if self._is_stale(gen, token):
                    return
                self._error_pool = error_pool

            existing_segs = self._timeline.get_all()
            if has_preserved:
                # Immediately unblock playback if the current playhead already has preserved ready audio
                fwd_blocking = [
                    s for s in existing_segs
                    if s.src_end > start_pos and s.status in ("pending", "translated")
                ]
                first_block_t = min((s.src_start for s in fwd_blocking), default=float("inf"))
                has_ready_ahead = any(
                    s.status == "ready"
                    and s.has_audio()
                    and s.src_end > start_pos
                    and s.src_start < first_block_t
                    and s.src_start <= start_pos + max(8.0, float(self._cfg.dub.startup_window_seconds))
                    for s in existing_segs
                )
                cov_ok = self._coverage.is_covered(
                    start_pos, min(self._duration, start_pos + 1.0)
                )
                if (has_ready_ahead or cov_ok) and not self._startup_emitted:
                    self._startup_emitted = True
                    self.startup_ready.emit(gen)
                    self.coverage_changed.emit()

                if existing_segs:
                    self._resume_incomplete_segments(
                        existing_segs, gen, token, start_pos, error_pool
                    )
                    if self._is_stale(gen, token):
                        return

            known_asr = merge_intervals(
                [
                    *((iv.start, iv.end) for iv in self._asr_coverage.get_covered_intervals()),
                    *((iv.start, iv.end) for iv in self._coverage.get_covered_intervals()),
                    *((iv.start, iv.end) for iv in self._translated_coverage.get_covered_intervals()),
                    *((s.src_start, s.src_end) for s in self._timeline.get_all()),
                    *self._skipped_error_spans,
                ],
                tolerance=0.5,
            )
            desired_spans: list[tuple[float, float]] = []
            if self._duration > start_pos + 0.1:
                desired_spans.append((max(0.0, start_pos), self._duration))
            if start_pos > 1.0:
                desired_spans.append((0.0, start_pos))
            raw_uncovered = subtract_intervals(desired_spans, known_asr)
            uncovered_ranges = [(s, e) for s, e in raw_uncovered if (e - s) >= 0.35]

            if uncovered_ranges:
                model_dir = self._resolve_model_dir()
                if not ASREngine.instance().is_loaded:
                    self.stage_changed.emit("dub.stage.model")
                    ASREngine.instance().ensure_loaded(
                        model_dir,
                        device=self._cfg.asr.device,
                        compute_type=self._cfg.asr.compute_type,
                        cpu_threads=self._cfg.asr.cpu_threads,
                    )

            if self._is_stale(gen, token):
                return

            has_forward_uncovered = any(rs >= start_pos - 0.1 for rs, _ in uncovered_ranges)
            if not has_forward_uncovered and not self._is_stale(gen, token):
                self._timeline.mark_forward_done()
                if not self._startup_emitted:
                    self._startup_emitted = True
                    self.startup_ready.emit(gen)
                self.coverage_changed.emit()

            first_window = not has_preserved
            fwd_indices = [idx for idx, (rs, _re) in enumerate(uncovered_ranges) if rs >= start_pos - 0.1]
            last_fwd_idx = fwd_indices[-1] if fwd_indices else -1

            for range_idx, (range_start, range_end) in enumerate(uncovered_ranges):
                is_forward_range = range_start >= start_pos - 0.1
                is_last_forward_range = range_idx == last_fwd_idx
                range_ctx = _RangeTranslateContext()
                with self._lock:
                    if self._is_stale(gen, token):
                        return
                    self._active_range_ctxs.append(range_ctx)

                translate_q: queue.Queue[object] = queue.Queue()
                tts_q: queue.Queue[object] = queue.Queue()
                _STOP = object()
                all_existing = self._timeline.get_all()
                prev_src_tail: list[str] = [
                    s.src_text
                    for s in sorted(all_existing, key=lambda x: x.src_start)
                    if s.src_end <= range_start + 0.5
                ][-4:]
                held_tail: tuple[Sentence, str, float] | None = None
                cursor = range_start

                def _translator_stage_loop() -> None:
                    def _trans_worker(job: tuple) -> list[str] | None:
                        batch_segs, src_lang_arg, _ws, _we, _sb, prior_lines = job
                        if self._is_stale(gen, token):
                            return None
                        return self._translate_batch_only(
                            range_ctx,
                            batch_segs,
                            src_lang_arg,
                            gen,
                            token,
                            prior_source_lines=prior_lines,
                        )

                    def _trans_commit(_seq: int, job: tuple, translated: list[str] | None) -> None:
                        if translated is None or self._is_stale(gen, token):
                            return
                        batch_segs, _src, win_start_t, win_end_t, is_startup_batch, _prior = job
                        for s, tr_text in zip(batch_segs, translated):
                            s.dst_text = tr_text
                            s.status = "translated"
                        self._timeline.notify_segments_translated(batch_segs)
                        if win_end_t > win_start_t:
                            self._translated_coverage.add_interval(win_start_t, win_end_t)
                        self.coverage_changed.emit()
                        self._save_partial_sidecar_throttled()

                        gap_s = self._cfg.dub.inter_sentence_gap_seconds
                        bridge_s = self._cfg.dub.max_bridge_gap_seconds
                        slot_map = {
                            s.id: compute_target_slot_seconds(
                                s.src_start,
                                s.src_end,
                                batch_segs[idx + 1].src_start if idx + 1 < len(batch_segs) else None,
                                inter_sentence_gap=gap_s,
                                max_bridge_gap=bridge_s,
                            )
                            for idx, s in enumerate(batch_segs)
                        }
                        tts_q.put((batch_segs, slot_map, win_start_t, win_end_t, is_startup_batch))

                    trans_window: _OrderedSlidingWindow[tuple, list[str] | None] = _OrderedSlidingWindow(
                        self._post_executor,
                        3,
                        _trans_worker,
                        _trans_commit,
                        lambda: self._is_stale(gen, token),
                    )
                    try:
                        while not self._is_stale(gen, token):
                            try:
                                job = translate_q.get(timeout=0.12)
                            except queue.Empty:
                                continue
                            if job is _STOP:
                                break
                            if not trans_window.submit(job):  # type: ignore[arg-type]
                                break
                        trans_window.drain()
                    except Exception as exc:
                        if not self._is_stale(gen, token):
                            logger.exception("Translator stage error in gen=%d: %s", gen, exc)
                    finally:
                        tts_q.put(_STOP)

                def _tts_stage_loop() -> None:
                    def _tts_worker(titem: tuple) -> _TTSSynthOutcome:
                        seg, target_dur_s, _bstate, _is_batch_last = titem
                        return self._prepare_segment_tts(seg, target_dur_s, gen, token)

                    def _tts_commit(_seq: int, titem: tuple, outcome: _TTSSynthOutcome) -> None:
                        if self._is_stale(gen, token):
                            return
                        seg, target_dur_s, bstate, is_batch_last = titem
                        ok = self._commit_segment_tts(outcome, gen, token)
                        if not ok:
                            bstate["ok"] = False
                            if (
                                not _is_sound_tag_text(seg.src_text)
                                and (seg.dst_text or seg.src_text).strip()
                            ):
                                error_pool.enqueue(seg, target_dur_s)
                        if (
                            bstate["is_startup"]
                            and not self._startup_emitted
                            and not self._is_stale(gen, token)
                            and seg.status in ("ready", "failed")
                        ):
                            self._startup_emitted = True
                            self.startup_ready.emit(gen)
                        if is_batch_last and not self._is_stale(gen, token):
                            win_start_t = float(bstate["win_start"])
                            win_end_t = float(bstate["win_end"])
                            # Always record processed window span so healthy silences stay continuous;
                            # get_dub_progress_intervals subtracts only active unrecovered failed spans.
                            if win_end_t > win_start_t:
                                self._coverage.add_interval(win_start_t, win_end_t)
                                self.coverage_changed.emit()
                            self._save_partial_sidecar_throttled()
                            if is_forward_range:
                                self._timeline.mark_asr_window_done(win_end_t, False)
                            if bstate["is_startup"] and not self._startup_emitted:
                                self._startup_emitted = True
                                self.startup_ready.emit(gen)

                    tts_window: _OrderedSlidingWindow[tuple, _TTSSynthOutcome] = _OrderedSlidingWindow(
                        self._tts_executor,
                        3,
                        _tts_worker,
                        _tts_commit,
                        lambda: self._is_stale(gen, token),
                    )
                    try:
                        while not self._is_stale(gen, token):
                            try:
                                tjob = tts_q.get(timeout=0.12)
                            except queue.Empty:
                                continue
                            if tjob is _STOP:
                                break
                            batch_segs, slot_map, win_start_t, win_end_t, is_startup_batch = tjob  # type: ignore[misc]
                            if self._is_stale(gen, token):
                                break
                            if not batch_segs:
                                continue
                            self.stage_changed.emit("dub.stage.tts")
                            bstate: dict[str, object] = {
                                "ok": True,
                                "win_start": win_start_t,
                                "win_end": win_end_t,
                                "is_startup": is_startup_batch,
                            }
                            n_segs = len(batch_segs)
                            submitted_all = True
                            for idx, seg in enumerate(batch_segs):
                                if not tts_window.submit(
                                    (seg, slot_map.get(seg.id), bstate, idx == n_segs - 1)
                                ):
                                    submitted_all = False
                                    break
                            if not submitted_all:
                                break
                        tts_window.drain()
                    except Exception as exc:
                        if not self._is_stale(gen, token):
                            logger.exception("TTS stage error in gen=%d: %s", gen, exc)

                trans_thread = threading.Thread(
                    target=_translator_stage_loop,
                    name=f"DubTrans-g{gen}-r{range_idx}",
                    daemon=True,
                )
                tts_thread = threading.Thread(
                    target=_tts_stage_loop,
                    name=f"DubTTS-g{gen}-r{range_idx}",
                    daemon=True,
                )
                trans_thread.start()
                tts_thread.start()

                def _dispatch_segments(
                    all_segs: list[DubSegment],
                    src_lang_arg: str,
                    win_start_t: float,
                    win_end_t: float,
                    allow_startup_split: bool,
                ) -> None:
                    nonlocal prev_src_tail
                    if not all_segs:
                        return
                    chunk_size = 5
                    idx = 0
                    chunk_cursor = win_start_t
                    if allow_startup_split and len(all_segs) >= 2:
                        startup_cnt = (
                            2
                            if (all_segs[0].src_end - all_segs[0].src_start) < 1.8
                            else 1
                        )
                        startup_part = all_segs[:startup_cnt]
                        startup_end_t = (
                            win_end_t
                            if startup_cnt == len(all_segs)
                            else startup_part[-1].src_end
                        )
                        translate_q.put((
                            startup_part,
                            src_lang_arg,
                            chunk_cursor,
                            startup_end_t,
                            True,
                            list(prev_src_tail[-4:]),
                        ))
                        prev_src_tail = (prev_src_tail + [s.src_text for s in startup_part])[-4:]
                        chunk_cursor = startup_end_t
                        idx = startup_cnt
                    elif allow_startup_split:
                        translate_q.put((
                            all_segs,
                            src_lang_arg,
                            chunk_cursor,
                            win_end_t,
                            True,
                            list(prev_src_tail[-4:]),
                        ))
                        prev_src_tail = (prev_src_tail + [s.src_text for s in all_segs])[-4:]
                        return

                    while idx < len(all_segs):
                        chunk = all_segs[idx : idx + chunk_size]
                        b_start = chunk_cursor
                        is_tail_end = (idx + chunk_size) >= len(all_segs)
                        b_end = win_end_t if is_tail_end else chunk[-1].src_end
                        translate_q.put((
                            chunk,
                            src_lang_arg,
                            b_start,
                            b_end,
                            False,
                            list(prev_src_tail[-4:]),
                        ))
                        prev_src_tail = (prev_src_tail + [s.src_text for s in chunk])[-4:]
                        chunk_cursor = b_end
                        idx += chunk_size

                def _flush_held_tail() -> None:
                    nonlocal held_tail
                    if held_tail is None or self._is_stale(gen, token):
                        held_tail = None
                        return
                    ht_sent, ht_lang, ht_start = held_tail
                    held_tail = None
                    if ht_sent.text.strip():
                        seg = DubSegment(
                            id=self._timeline.allocate_id(),
                            src_start=ht_sent.start,
                            src_end=ht_sent.end,
                            src_text=ht_sent.text,
                            status="pending",
                        )
                        self._timeline.add_segments([seg])
                        self._asr_coverage.add_interval(ht_start, ht_sent.end)
                        if is_forward_range:
                            self._timeline.mark_asr_window_done(ht_sent.end, is_last=False)
                        _dispatch_segments(
                            [seg],
                            ht_lang,
                            ht_start,
                            ht_sent.end,
                            allow_startup_split=False,
                        )
                    elif ht_sent.end > ht_start:
                        self._asr_coverage.add_interval(ht_start, ht_sent.end)
                        self._coverage.add_interval(ht_start, ht_sent.end)
                        self.coverage_changed.emit()

                try:
                    while cursor < range_end - 0.1 and not self._is_stale(gen, token):
                        # Optional back-pressure: only pause between windows if continuous_processing is False
                        if not first_window and not self._cfg.dub.continuous_processing:
                            while not self._is_stale(gen, token):
                                with self._playhead_cv:
                                    ahead = self._timeline.ready_until - self._playhead
                                    if ahead < float(self._cfg.dub.buffer_seconds):
                                        break
                                    self._playhead_cv.wait(timeout=0.4)

                        if self._is_stale(gen, token):
                            return

                        win_len = (
                            float(self._cfg.dub.startup_window_seconds)
                            if first_window
                            else min(22.0, float(self._cfg.dub.buffer_seconds))
                        )
                        end_t = min(cursor + win_len, range_end)
                        if self._coverage.is_covered(cursor, end_t) or self._asr_coverage.is_covered(cursor, end_t):
                            _flush_held_tail()
                            if is_forward_range:
                                self._timeline.mark_asr_window_done(end_t, is_last=False)
                            if first_window and not self._startup_emitted:
                                self._startup_emitted = True
                                self.startup_ready.emit(gen)
                            cursor = end_t
                            first_window = False
                            continue
                        src_lang_cfg = self._cfg.dub.source_language
                        effective_src = (
                            self._detected_src_lang
                            if (src_lang_cfg == "auto" and self._detected_src_lang)
                            else src_lang_cfg
                        )

                        asr_key = make_asr_key(
                            self._file_fingerprint,
                            self._cfg.model.id,
                            effective_src,
                            self._cfg.dub.buffer_seconds,
                            self._cfg.dub.startup_window_seconds,
                            cursor,
                        )

                        streamed_startup_sents: list[Sentence] = []
                        streamed_lock = threading.Lock()
                        pcm_audible = False
                        attempt_end = end_t
                        cached = self._cache.get_asr_window(asr_key)
                        if cached is not None:
                            sents = [
                                Sentence(
                                    text=s["text"],
                                    start=float(s["start"]),
                                    end=float(s["end"]),
                                    words=[],
                                    ends_with_terminator=bool(s.get("term", True)),
                                )
                                for s in cached["sentences"]
                            ]
                            next_start = float(cached["next_start"])
                            attempt_end = max(end_t, next_start)
                            is_last = bool(cached.get("is_last", next_start >= range_end - 0.25))
                            det_lang = cached.get("detected_lang", effective_src)
                            det_prob = float(cached.get("detected_prob", 1.0))
                        else:
                            attempt_end = end_t
                            max_extend_s = max(90.0, win_len * 3.0)
                            extend_step_s = 15.0
                            extract_retries = 0
                            try:
                                while True:
                                    self.stage_changed.emit("dub.stage.extract")
                                    try:
                                        pcm = extract_audio_slice(
                                            self._file_path,
                                            cursor,
                                            attempt_end - cursor,
                                            audio_track_index=self._audio_track,
                                            cancel_token=token,
                                        )
                                    except CancelledError:
                                        raise
                                    except Exception as ext_exc:
                                        if (
                                            extract_retries < 1
                                            and not self._is_stale(gen, token)
                                            and "ffmpeg binary not found" not in str(ext_exc)
                                        ):
                                            extract_retries += 1
                                            logger.info(
                                                "Transient extract error on [%.1f..%.1fs] (%s); retrying once.",
                                                cursor, attempt_end, ext_exc,
                                            )
                                            token.sleep(0.35)
                                            continue
                                        raise
                                    if self._is_stale(gen, token):
                                        return

                                    pcm_audible = has_audible_signal(pcm)
                                    self.stage_changed.emit("dub.stage.asr")
                                    target_base = self._cfg.dub.target_language.split("-")[0].lower()
                                    abort_lang = (
                                        target_base
                                        if (self._cfg.dub.skip_when_same_language and src_lang_cfg == "auto" and not self._detected_src_lang)
                                        else None
                                    )
                                    asr_inst = ASREngine.instance()

                                    def _on_first_sentences_stream(first_sents: list[Sentence]) -> None:
                                        if self._is_stale(gen, token) or not first_sents:
                                            return
                                        with streamed_lock:
                                            if streamed_startup_sents:
                                                return
                                            take = (
                                                first_sents[:2]
                                                if (len(first_sents) >= 2 and first_sents[0].duration < 1.8)
                                                else first_sents[:1]
                                            )
                                            streamed_startup_sents.extend(take)
                                            early_segs = [
                                                DubSegment(
                                                    id=self._timeline.allocate_id(),
                                                    src_start=s.start,
                                                    src_end=s.end,
                                                    src_text=s.text,
                                                    status="pending",
                                                )
                                                for s in take
                                                if s.text.strip()
                                            ]
                                        if not early_segs or self._is_stale(gen, token):
                                            return
                                        self._timeline.add_segments(early_segs)
                                        self._asr_coverage.add_interval(cursor, early_segs[-1].src_end)
                                        if is_forward_range:
                                            self._timeline.mark_asr_window_done(early_segs[-1].src_end, is_last=False)
                                        _dispatch_segments(
                                            early_segs,
                                            effective_src,
                                            cursor,
                                            early_segs[-1].src_end,
                                            allow_startup_split=True,
                                        )

                                    if (
                                        first_window
                                        and isinstance(asr_inst, ASREngine)
                                        and "on_first_sentences" in inspect.signature(asr_inst.transcribe).parameters
                                    ):
                                        asr_res = asr_inst.transcribe(
                                            pcm,
                                            time_offset=cursor,
                                            language=None if effective_src == "auto" else effective_src,
                                            beam_size=self._cfg.asr.beam_size,
                                            vad_filter=self._cfg.asr.vad_filter,
                                            abort_if_language=abort_lang,
                                            cancel_token=token,
                                            on_first_sentences=_on_first_sentences_stream,
                                            max_sentence_seconds=self._cfg.dub.max_sentence_seconds,
                                        )
                                    else:
                                        asr_res = asr_inst.transcribe(
                                            pcm,
                                            time_offset=cursor,
                                            language=None if effective_src == "auto" else effective_src,
                                            beam_size=self._cfg.asr.beam_size,
                                            vad_filter=self._cfg.asr.vad_filter,
                                            abort_if_language=abort_lang,
                                            cancel_token=token,
                                        )
                                    if self._is_stale(gen, token):
                                        return

                                    det_lang = asr_res.language
                                    det_prob = asr_res.language_probability
                                    skipped_same = bool(
                                        abort_lang
                                        and det_lang
                                        and det_lang.split("-")[0].lower() == abort_lang
                                        and det_prob >= 0.6
                                    )

                                    # Self-healing retry without VAD if real audible speech was filtered out
                                    if (
                                        not skipped_same
                                        and not asr_res.words
                                        and self._cfg.asr.vad_filter
                                        and pcm_audible
                                    ):
                                        logger.info(
                                            "Audible audio [%.1f..%.1fs] yielded 0 words under VAD; retrying without VAD.",
                                            cursor,
                                            attempt_end,
                                        )
                                        asr_res = asr_inst.transcribe(
                                            pcm,
                                            time_offset=cursor,
                                            language=None if effective_src == "auto" else effective_src,
                                            beam_size=self._cfg.asr.beam_size,
                                            vad_filter=False,
                                            abort_if_language=abort_lang,
                                            cancel_token=token,
                                        )
                                        if self._is_stale(gen, token):
                                            return
                                        det_lang = asr_res.language
                                        det_prob = asr_res.language_probability
                                        skipped_same = bool(
                                            abort_lang
                                            and det_lang
                                            and det_lang.split("-")[0].lower() == abort_lang
                                            and det_prob >= 0.6
                                        )

                                    if skipped_same:
                                        sents = []
                                        next_start = attempt_end
                                        is_last = attempt_end >= range_end - 0.25
                                        break

                                    raw_sents = group_into_sentences(
                                        asr_res.words,
                                        max_sentence_seconds=self._cfg.dub.max_sentence_seconds,
                                    )
                                    commit_sents, next_start, is_last = compute_window_commit(
                                        raw_sents,
                                        cursor,
                                        attempt_end,
                                        range_end,
                                        allow_incomplete=False,
                                        boundary_guard_s=1.6,
                                    )
                                    has_unterminated = any(not s.ends_with_terminator for s in raw_sents)
                                    needs_full_stop = (
                                        not is_last
                                        and bool(raw_sents)
                                        and has_unterminated
                                        and (not commit_sents or next_start <= cursor + 1.0)
                                    )
                                    can_extend = (
                                        attempt_end < range_end - 0.25
                                        and (attempt_end - cursor) < max_extend_s - 0.5
                                    )
                                    if needs_full_stop and can_extend:
                                        new_end = min(range_end, attempt_end + extend_step_s, cursor + max_extend_s)
                                        if new_end > attempt_end + 0.25:
                                            logger.debug(
                                                "Window [%.1f..%.1fs] ended before full stop; extending to %.1fs.",
                                                cursor,
                                                attempt_end,
                                                new_end,
                                            )
                                            attempt_end = new_end
                                            continue

                                    if needs_full_stop:
                                        commit_sents, next_start, is_last = compute_window_commit(
                                            raw_sents,
                                            cursor,
                                            attempt_end,
                                            range_end,
                                            allow_incomplete=True,
                                            boundary_guard_s=1.6,
                                        )

                                    sents = commit_sents
                                    if sents or not pcm_audible:
                                        self._cache.put_asr_window(
                                            asr_key,
                                            {
                                                "sentences": [
                                                    {"text": s.text, "start": s.start, "end": s.end, "term": s.ends_with_terminator}
                                                    for s in sents
                                                ],
                                                "next_start": next_start,
                                                "is_last": is_last,
                                                "detected_lang": det_lang,
                                                "detected_prob": det_prob,
                                            },
                                        )
                                    break
                            except CancelledError:
                                raise
                            except Exception as win_exc:
                                if self._is_stale(gen, token):
                                    return
                                # Never paint a failed/errored window green — skip slice cleanly so rest continues
                                if not first_window and "ffmpeg binary not found" not in str(win_exc):
                                    logger.warning(
                                        "Window [%.1f..%.1fs] extract/ASR failed (%s); skipping slice to keep pipeline alive.",
                                        cursor,
                                        attempt_end,
                                        win_exc,
                                    )
                                    _flush_held_tail()
                                    with self._lock:
                                        self._skipped_error_spans.append((cursor, attempt_end))
                                    sents = []
                                    next_start = attempt_end
                                    is_last = attempt_end >= range_end - 0.25
                                    det_lang = effective_src
                                    det_prob = 0.0
                                    if is_forward_range:
                                        self._timeline.mark_asr_window_done(next_start, is_last=False)
                                    cursor = next_start
                                    first_window = False
                                    if is_last:
                                        break
                                    continue
                                raise

                        # Language detection tracking (§7.4)
                        if src_lang_cfg == "auto" and det_lang:
                            self._lang_votes[det_lang] = self._lang_votes.get(det_lang, 0) + 1
                            if first_window and det_prob >= 0.6:
                                self._detected_src_lang = det_lang
                            else:
                                self._detected_src_lang = max(
                                    self._lang_votes.items(), key=lambda kv: kv[1]
                                )[0]

                            target_base = self._cfg.dub.target_language.split("-")[0].lower()
                            det_base = self._detected_src_lang.split("-")[0].lower()
                            if self._cfg.dub.skip_when_same_language and det_base == target_base:
                                _flush_held_tail()
                                lang_label = LANGUAGE_NAMES.get(det_base, self._detected_src_lang)
                                self.same_language_detected.emit(lang_label)
                                self._timeline.mark_asr_window_done(self._duration, True)
                                if not self._startup_emitted:
                                    self._startup_emitted = True
                                    self.startup_ready.emit(gen)
                                return

                        if self._is_stale(gen, token):
                            return

                        with streamed_lock:
                            already_streamed = list(streamed_startup_sents)

                        eff_lang = det_lang or effective_src
                        if already_streamed:
                            _flush_held_tail()
                            last_end = already_streamed[-1].end
                            tail_sents = [
                                s
                                for s in sents
                                if not (
                                    s.end <= (last_end + 0.05)
                                    or any((a.start - 0.05) <= 0.5 * (s.start + s.end) <= (a.end + 0.05) for a in already_streamed)
                                )
                            ]
                            dispatch_win_start = last_end
                            allow_split = False
                        else:
                            tail_sents = sents
                            dispatch_win_start = cursor
                            allow_split = first_window
                            if held_tail is not None:
                                if tail_sents:
                                    ht_sent, _ht_lang, ht_start = held_tail
                                    held_tail = None
                                    tail_sents = reconcile_cross_window_boundary(
                                        ht_sent,
                                        tail_sents,
                                        max_sentence_seconds=self._cfg.dub.max_sentence_seconds,
                                    )
                                    dispatch_win_start = ht_start
                                else:
                                    _flush_held_tail()

                        tail_sents = [s for s in tail_sents if s.text.strip()]
                        should_hold_last = (
                            bool(tail_sents)
                            and not first_window
                            and not is_last
                            and not already_streamed
                            and (
                                tail_sents[-1].text.rstrip().endswith(".")
                                or tail_sents[-1].end > (attempt_end - 1.8)
                                or tail_sents[-1].duration <= 1.2
                                or len(tail_sents[-1].text.split()) <= 3
                            )
                        )
                        if should_hold_last:
                            held_sent = tail_sents[-1]
                            dispatch_sents = tail_sents[:-1]
                            if dispatch_sents:
                                dispatch_end = dispatch_sents[-1].end
                                held_tail = (held_sent, eff_lang, dispatch_end)
                            else:
                                dispatch_end = dispatch_win_start
                                held_tail = (held_sent, eff_lang, dispatch_win_start)
                        else:
                            dispatch_sents = tail_sents
                            dispatch_end = next_start

                        # Create pending DubSegments and queue translation -> TTS strictly in order
                        new_segs = [
                            DubSegment(
                                id=self._timeline.allocate_id(),
                                src_start=s.start,
                                src_end=s.end,
                                src_text=s.text,
                                status="pending",
                            )
                            for s in dispatch_sents
                        ]
                        if new_segs:
                            self._timeline.add_segments(new_segs)

                        if not new_segs and held_tail is None and not already_streamed:
                            self._asr_coverage.add_interval(cursor, next_start)
                            if not pcm_audible:
                                self._coverage.add_interval(cursor, next_start)
                            else:
                                # Even without VAD Whisper found no speech (likely instrumental/music):
                                # record non-blocking [Music] placeholder so original music stays audible if unmuted
                                ph = DubSegment(
                                    id=self._timeline.allocate_id(),
                                    src_start=cursor,
                                    src_end=next_start,
                                    src_text="[Music]",
                                    dst_text="",
                                    status="failed",
                                )
                                self._timeline.add_segments([ph])
                                self._coverage.add_interval(cursor, next_start)
                            self._save_partial_sidecar_throttled()
                            if is_forward_range:
                                self._timeline.mark_asr_window_done(next_start, is_last=False)
                            self.coverage_changed.emit()
                            if first_window and not self._startup_emitted:
                                self._startup_emitted = True
                                self.startup_ready.emit(gen)
                        else:
                            if new_segs:
                                self._asr_coverage.add_interval(dispatch_win_start, dispatch_end)
                                self._save_partial_sidecar_throttled()
                                if is_forward_range:
                                    self._timeline.mark_asr_window_done(dispatch_end, is_last=False)
                                _dispatch_segments(
                                    new_segs,
                                    eff_lang,
                                    dispatch_win_start,
                                    dispatch_end,
                                    allow_startup_split=allow_split,
                                )
                            elif already_streamed and next_start > already_streamed[-1].end:
                                self._asr_coverage.add_interval(already_streamed[-1].end, next_start)
                                if is_forward_range:
                                    self._timeline.mark_asr_window_done(next_start, is_last=False)
                                self._coverage.add_interval(already_streamed[-1].end, next_start)
                                self.coverage_changed.emit()

                        cursor = next_start
                        first_window = False
                        if is_last:
                            break
                    _flush_held_tail()
                finally:
                    translate_q.put(_STOP)
                    while trans_thread.is_alive() and not self._is_stale(gen, token):
                        trans_thread.join(timeout=0.12)
                    while tts_thread.is_alive() and not self._is_stale(gen, token):
                        tts_thread.join(timeout=0.12)

                if is_last_forward_range and not self._is_stale(gen, token):
                    self._timeline.mark_forward_done()
                    self.coverage_changed.emit()

            with self._lock:
                if gen == self._generation:
                    self._active_range_ctxs.clear()

            # All ranges (forward + prefix backfill) completed cleanly
            if not self._is_stale(gen, token):
                self._timeline.mark_asr_window_done(self._duration, True)
                error_pool.mark_discovery_done()
                if error_pool.has_active_items():
                    self._save_partial_sidecar_throttled()
                elif not self._degraded:
                    self._finalize_sidecar_and_export(gen, token, sidecar)

            # Guarantee startup_ready is emitted even if cursor >= duration (e.g. near EOF)
            if not self._is_stale(gen, token) and not self._startup_emitted:
                self._startup_emitted = True
                self.startup_ready.emit(gen)

        except CancelledError:
            logger.debug("Pipeline gen=%d cancelled cleanly", gen)
        except Exception as exc:
            if not self._is_stale(gen, token):
                logger.exception("Pipeline error in gen=%d", gen)
                self.error_occurred.emit(str(exc))

    def _translator_config_sig(self) -> tuple:
        tr = self._cfg.translate
        return (
            tr.provider,
            tr.timeout_s,
            tr.libretranslate_url,
            tr.libretranslate_key,
            tr.ai_provider,
            tr.ai_base_url,
            tr.ai_model,
            tr.ai_api_key,
            tr.ai_system_prompt,
            tr.ai_fallback_enabled,
            tr.ai_fallback_provider,
            tr.ai_fallback_base_url,
            tr.ai_fallback_model,
            tr.ai_fallback_api_key,
            tr.ai_recovery_check_seconds,
        )

    def _get_or_update_range_translator(self, range_ctx: _RangeTranslateContext) -> Translator:
        sig = self._translator_config_sig()
        with range_ctx.lock:
            if range_ctx.translator is not None and range_ctx.cfg_sig == sig:
                return range_ctx.translator

            prev = range_ctx.translator
            tr = self._cfg.translate
            new_impl = build_translator(
                tr.provider,
                timeout_s=tr.timeout_s,
                libretranslate_url=tr.libretranslate_url,
                libretranslate_key=tr.libretranslate_key,
                ai_provider=tr.ai_provider,
                ai_base_url=tr.ai_base_url,
                ai_model=tr.ai_model,
                ai_api_key=tr.ai_api_key,
                ai_system_prompt=tr.ai_system_prompt,
                ai_fallback_enabled=tr.ai_fallback_enabled,
                ai_fallback_provider=tr.ai_fallback_provider,
                ai_fallback_base_url=tr.ai_fallback_base_url,
                ai_fallback_model=tr.ai_fallback_model,
                ai_fallback_api_key=tr.ai_fallback_api_key,
                ai_recovery_check_seconds=tr.ai_recovery_check_seconds,
            )
            # Preserve sliding context across live settings tweaks within the same range
            if (
                prev is not None
                and hasattr(prev, "get_context_window")
                and hasattr(new_impl, "push_context")
            ):
                for batch in prev.get_context_window():  # type: ignore[attr-defined]
                    new_impl.push_context(batch)  # type: ignore[attr-defined]
            range_ctx.translator = new_impl
            range_ctx.cfg_sig = sig
            return new_impl

    def _save_partial_sidecar_throttled(self) -> None:
        self._save_dub_state(complete=False, throttle_s=1.5)

    def _translate_batch_only(
        self,
        range_ctx: _RangeTranslateContext,
        segs: list[DubSegment],
        src_lang: str,
        gen: int,
        token: CancellationToken,
        prior_source_lines: list[str] | None = None,
    ) -> list[str] | None:
        """Translate one ordered batch using CachedTranslator + sliding context, returning texts or None on cancel."""
        dst_lang = self._cfg.dub.target_language
        texts = [s.src_text for s in segs]
        translator_impl = self._get_or_update_range_translator(range_ctx)
        translator = CachedTranslator(
            translator_impl, self._cache, retries=self._cfg.translate.retries
        )
        self.stage_changed.emit("dub.stage.translate")
        try:
            if prior_source_lines:
                translated = translator.translate_batch(
                    texts, src_lang, dst_lang, cancel_token=token, prior_source_lines=prior_source_lines
                )
            else:
                translated = translator.translate_batch(
                    texts, src_lang, dst_lang, cancel_token=token
                )
            if self._degraded:
                self._degraded = False
                self.network_degraded.emit(False, "")
            self.translation_provider_changed.emit(translator.active_provider_name)
            return translated
        except CancelledError:
            return None
        except Exception as exc:
            if self._is_stale(gen, token):
                return None
            logger.warning(
                "Translation failed (%s); falling back to source text to prevent speech drop",
                exc,
            )
            return list(texts)

    def _translate_and_tts_window(
        self,
        gen: int,
        token: CancellationToken,
        segs: list[DubSegment],
        src_lang: str,
        next_start: float,
        is_last: bool,
        is_first_window: bool,
        range_ctx: _RangeTranslateContext | None = None,
        window_seq: int = 0,
        window_start: float | None = None,
        is_forward: bool = True,
        *,
        serialize_translation: bool = True,
        prior_source_lines: list[str] | None = None,
    ) -> None:
        if self._is_stale(gen, token):
            return

        if range_ctx is None:
            range_ctx = _RangeTranslateContext()

        if serialize_translation:
            # Per-range gate preserving strict sliding context across ordered callers
            with range_ctx.cv:
                while range_ctx.next_seq != window_seq and not self._is_stale(gen, token):
                    range_ctx.cv.wait(timeout=0.2)

            if self._is_stale(gen, token):
                with range_ctx.cv:
                    if range_ctx.next_seq <= window_seq:
                        range_ctx.next_seq = window_seq + 1
                    range_ctx.cv.notify_all()
                return

        try:
            translated = self._translate_batch_only(
                range_ctx, segs, src_lang, gen, token, prior_source_lines=prior_source_lines
            )
            if translated is None or self._is_stale(gen, token):
                return
        finally:
            if serialize_translation:
                with range_ctx.cv:
                    if range_ctx.next_seq <= window_seq:
                        range_ctx.next_seq = window_seq + 1
                    range_ctx.cv.notify_all()

        for s, tr_text in zip(segs, translated):
            s.dst_text = tr_text
            s.status = "translated"
        self._timeline.notify_segments_translated(segs)
        self.coverage_changed.emit()

        # Strictly sequential ordered TTS synthesis within the batch
        self.stage_changed.emit("dub.stage.tts")
        gap_s = self._cfg.dub.inter_sentence_gap_seconds
        bridge_s = self._cfg.dub.max_bridge_gap_seconds
        slot_map = {
            s.id: compute_target_slot_seconds(
                s.src_start,
                s.src_end,
                segs[idx + 1].src_start if idx + 1 < len(segs) else None,
                inter_sentence_gap=gap_s,
                max_bridge_gap=bridge_s,
            )
            for idx, s in enumerate(segs)
        }

        batch_ok = True
        for seg in segs:
            if self._is_stale(gen, token):
                return
            if not self._synthesize_one_segment(seg, slot_map.get(seg.id), gen, token):
                batch_ok = False
            if is_first_window and not self._startup_emitted and seg.status in ("ready", "failed"):
                self._startup_emitted = True
                self.startup_ready.emit(gen)

        if not self._is_stale(gen, token):
            if batch_ok:
                win_start = window_start if window_start is not None else (segs[0].src_start if segs else 0.0)
                if next_start > win_start:
                    self._coverage.add_interval(win_start, next_start)
                    self.coverage_changed.emit()
            self._save_partial_sidecar_throttled()
            if is_forward:
                self._timeline.mark_asr_window_done(next_start, is_last)
            if is_first_window and not self._startup_emitted:
                self._startup_emitted = True
                self.startup_ready.emit(gen)
