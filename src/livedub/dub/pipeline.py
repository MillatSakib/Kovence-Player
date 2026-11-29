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

from PySide6.QtCore import QObject, Signal

from ..config import AppConfig
from ..constants import LANGUAGE_NAMES
from ..utils.cancel import CancellationToken, CancelledError
from .asr import ASREngine
from .audio_export import dub_audio_sidecar_path, export_dub_opus
from .audio_extract import compute_file_fingerprint, extract_audio_slice
from .cache import CacheManager, make_asr_key
from .ledger import CoverageLedger, merge_intervals
from .planner import compute_target_slot_seconds
from .sentences import CLAUSE_PUNCT, Sentence, Word, compute_window_commit, group_into_sentences
from .timeline import DubSegment, DubTimeline
from .translate import CachedTranslator, Translator, build_translator
from .tts import AutoTTSProvider, EdgeTTSProvider, OfflineTTSUnavailableError

logger = logging.getLogger(__name__)


@dataclass
class _RangeTranslateContext:
    """Per-range sequential gate and reusable translator preserving sliding context."""

    cv: threading.Condition = field(default_factory=threading.Condition)
    next_seq: int = 0
    translator: Translator | None = None
    cfg_sig: tuple | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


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
        self._post_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="DubTrans")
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
        self._coverage = CoverageLedger()
        self._active_range_ctxs: list[_RangeTranslateContext] = []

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

    def update_config(self, cfg: AppConfig) -> None:
        self._cfg = cfg

    def _wake_range_contexts_locked(self) -> None:
        for rctx in self._active_range_ctxs:
            with rctx.cv:
                rctx.cv.notify_all()
        self._active_range_ctxs.clear()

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

        translated_raw = [
            (s.src_start, s.src_end)
            for s in self._timeline.get_all()
            if s.status == "translated"
        ]
        translated_merged = merge_intervals(translated_raw, tolerance=0.5)
        return ready_merged, translated_merged

    def start(
        self,
        file_path: str,
        duration: float,
        start_pos: float = 0.0,
        audio_track: int = 0,
        keep_existing_before: float | None = None,
    ) -> int:
        """Start (or re-anchor) the dubbing pipeline at `start_pos`. Returns new generation."""
        with self._lock:
            self._cancel_token.cancel()
            self._generation += 1
            self._wake_range_contexts_locked()
            gen = self._generation
            token = CancellationToken(gen)
            self._cancel_token = token

            self._file_path = file_path
            self._file_fingerprint = compute_file_fingerprint(file_path)
            self._duration = max(0.0, float(duration))
            self._audio_track = max(0, int(audio_track))
            self._playhead = max(0.0, float(start_pos))
            self._degraded = False
            self._startup_emitted = False

            if keep_existing_before is not None:
                covered_end = self._coverage.covered_end_from(start_pos)
                self._timeline.clear_from(start_pos, covered_until=covered_end)
            else:
                self._timeline.reset(window_start=start_pos)
                self._detected_src_lang = None
                self._lang_votes.clear()
                self._coverage.clear()
                self._exported_gen = -1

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

    def _should_use_mithi_for_cfg(self) -> bool:
        return self._cfg.tts.engine == "mithi" or (
            self._cfg.tts.engine == "auto"
            and self._auto_tts._mithi.is_available(self._cfg.dub.target_language)
        )

    def _synthesize_one_segment(
        self,
        seg: DubSegment,
        target_dur_s: float | None,
        gen: int,
        token: CancellationToken,
    ) -> bool:
        """Synthesize one segment via AutoTTS with Mithi->Edge fallback. Returns True if TTS succeeded."""
        if self._is_stale(gen, token):
            return True
        txt = seg.dst_text or ""
        if not txt.strip():
            # Intentional empty string (e.g. [Music]/[Applause] sound tag) -> mark covered & non-blocking
            seg.status = "failed"
            self._coverage.add_interval(seg.src_start, seg.src_end)
            self._timeline.notify_segment_updated(seg)
            self.coverage_changed.emit()
            return True

        had_failure = False
        use_mithi_sem = self._should_use_mithi_for_cfg()
        try:
            if use_mithi_sem:
                with self._mithi_tts_sem:
                    if self._is_stale(gen, token):
                        return True
                    clip_path, dur = self._auto_tts.synthesize_cached(
                        self._cache,
                        txt,
                        self._cfg.tts.voice,
                        self._cfg.tts.rate,
                        self._cfg.tts.pitch,
                        self._cfg.tts.volume,
                        engine=self._cfg.tts.engine,
                        lang_code=self._cfg.dub.target_language,
                        mithi_voice=self._cfg.tts.mithi_voice,
                        cancel_token=token,
                        target_duration_s=target_dur_s,
                        min_audio_speed=self._cfg.dub.min_audio_speed,
                        max_audio_speed=self._cfg.dub.max_audio_speed,
                        max_video_speed=self._cfg.dub.max_video_speed,
                    )
            else:
                clip_path, dur = self._auto_tts.synthesize_cached(
                    self._cache,
                    txt,
                    self._cfg.tts.voice,
                    self._cfg.tts.rate,
                    self._cfg.tts.pitch,
                    self._cfg.tts.volume,
                    engine=self._cfg.tts.engine,
                    lang_code=self._cfg.dub.target_language,
                    mithi_voice=self._cfg.tts.mithi_voice,
                    cancel_token=token,
                    target_duration_s=target_dur_s,
                    min_audio_speed=self._cfg.dub.min_audio_speed,
                    max_audio_speed=self._cfg.dub.max_audio_speed,
                    max_video_speed=self._cfg.dub.max_video_speed,
                )
            if self._is_stale(gen, token):
                return True
            seg.clip_path = clip_path
            seg.clip_duration = dur
            seg.status = "ready"
            if self._degraded:
                self._degraded = False
                self.network_degraded.emit(False, "")
            self.tts_engine_changed.emit(self._auto_tts.last_engine_used)
        except CancelledError:
            return True
        except OfflineTTSUnavailableError as exc:
            if not self._offline_warned:
                self._offline_warned = True
                self.offline_tts_warning.emit(str(exc), self._cfg.tts.engine == "mithi")
            try:
                eff_rate = self._estimate_edge_rate(txt, target_dur_s)
                clip_path, dur = self._auto_tts.edge.synthesize_cached(
                    self._cache, txt,
                    self._cfg.tts.voice, eff_rate,
                    self._cfg.tts.pitch, self._cfg.tts.volume,
                    cancel_token=token,
                )
                if not self._is_stale(gen, token):
                    seg.clip_path = clip_path
                    seg.clip_duration = dur
                    seg.status = "ready"
                    self._auto_tts.last_engine_used = "edge"
                    self.tts_engine_changed.emit("edge")
                    if self._degraded:
                        self._degraded = False
                        self.network_degraded.emit(False, "")
            except CancelledError:
                return True
            except Exception as edge_exc:
                logger.warning("Edge TTS fallback also failed for seg %d (%s)", seg.id, edge_exc)
                seg.status = "failed"
                had_failure = True
                if not self._degraded:
                    self._degraded = True
                    self.network_degraded.emit(True, str(edge_exc))
        except Exception as exc:
            logger.warning("TTS failed for seg %d (%s), retrying with Edge TTS fallback", seg.id, exc)
            try:
                eff_rate = self._estimate_edge_rate(txt, target_dur_s)
                clip_path, dur = self._auto_tts.edge.synthesize_cached(
                    self._cache, txt,
                    self._cfg.tts.voice, eff_rate,
                    self._cfg.tts.pitch, self._cfg.tts.volume,
                    cancel_token=token,
                )
                if not self._is_stale(gen, token):
                    seg.clip_path = clip_path
                    seg.clip_duration = dur
                    seg.status = "ready"
                    self._auto_tts.last_engine_used = "edge"
                    self.tts_engine_changed.emit("edge")
            except CancelledError:
                return True
            except Exception as final_exc:
                logger.warning("Final TTS fallback failed for seg %d (%s)", seg.id, final_exc)
                seg.status = "failed"
                had_failure = True

        if not self._is_stale(gen, token):
            if seg.status == "ready":
                self._coverage.add_interval(seg.src_start, seg.src_end)
            self._timeline.notify_segment_updated(seg)
            self.coverage_changed.emit()
        return not had_failure

    def _run_from_sidecar(
        self,
        gen: int,
        token: CancellationToken,
        raw_segs: list[dict],
        start_pos: float,
    ) -> None:
        """Synthesize Edge TTS clips directly from a saved .dub script (skips Whisper & AI)."""
        self.stage_changed.emit("dub.stage.tts")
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
        # All ASR segments for the video are known upfront from the complete sidecar;
        # advance ASR frontier so barrier_position() tracks per-segment TTS completion accurately.
        self._timeline.mark_asr_window_done(self._duration, is_last=False)

        # Prioritize the very first 1-2 sentences at start_pos so video begins immediately
        forward = [s for s in all_segs if s.src_end > start_pos]
        earlier = [s for s in all_segs if s.src_end <= start_pos]
        if len(forward) >= 2 and (forward[0].src_end - forward[0].src_start) < 1.8:
            startup_group = forward[:2]
        else:
            startup_group = forward[:1]
        rest_forward = forward[len(startup_group) :]

        gap = self._cfg.dub.inter_sentence_gap_seconds
        bridge = self._cfg.dub.max_bridge_gap_seconds
        slot_map = {
            item.id: compute_target_slot_seconds(
                item.src_start,
                item.src_end,
                all_segs[idx + 1].src_start if idx + 1 < len(all_segs) else None,
                inter_sentence_gap=gap,
                max_bridge_gap=bridge,
            )
            for idx, item in enumerate(all_segs)
        }

        def _synth(seg: DubSegment) -> None:
            self._synthesize_one_segment(seg, slot_map.get(seg.id), gen, token)

        startup_futs = [self._tts_executor.submit(_synth, s) for s in startup_group if not self._is_stale(gen, token)]
        rest_futs = [self._tts_executor.submit(_synth, s) for s in rest_forward if not self._is_stale(gen, token)]
        for f in startup_futs:
            if self._is_stale(gen, token):
                break
            f.result()
        if not self._is_stale(gen, token) and not self._startup_emitted:
            self._startup_emitted = True
            self.startup_ready.emit(gen)
        for f in rest_futs:
            if self._is_stale(gen, token):
                break
            f.result()
        if not self._is_stale(gen, token):
            self._coverage.add_interval(start_pos, self._duration)
            self._timeline.mark_forward_done()
            self.coverage_changed.emit()

        earlier_futs = [self._tts_executor.submit(_synth, s) for s in earlier if not self._is_stale(gen, token)]
        for f in earlier_futs:
            if self._is_stale(gen, token):
                break
            f.result()

        if not self._is_stale(gen, token):
            self._coverage.add_interval(0.0, self._duration)
            self._timeline.mark_asr_window_done(self._duration, True)
            self.coverage_changed.emit()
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
            ):
                if not self._is_stale(gen, token):
                    self.dub_audio_saved.emit(str(opus_path))
            else:
                self._exported_gen = -1

    def _asr_worker(self, gen: int, token: CancellationToken, start_pos: float) -> None:
        try:
            sidecar = self._dub_sidecar_path(self._file_path)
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

            cursor = max(0.0, start_pos)
            first_window = True
            startup_trans_gate = threading.Event()
            ranges: list[tuple[float, float]] = [(cursor, self._duration)]
            if cursor > 1.0:
                # Started from middle: after reaching end, wrap around for 0..start_pos
                ranges.append((0.0, cursor))

            for range_idx, (range_start, range_end) in enumerate(ranges):
                is_forward_range = range_idx == 0
                range_ctx = _RangeTranslateContext()
                range_trans_futures: list[Future] = []
                range_tts_futures: list[Future] = []
                fut_lock = threading.Lock()
                with self._lock:
                    if self._is_stale(gen, token):
                        return
                    self._active_range_ctxs.append(range_ctx)
                window_seq = 0
                prev_src_tail: list[str] = []
                cursor = range_start

                def _enqueue_batch(
                    batch_segs: list[DubSegment],
                    src_lang_arg: str,
                    win_start_t: float,
                    win_end_t: float,
                    is_startup_batch: bool,
                    prior_lines: list[str],
                ) -> None:
                    nonlocal window_seq
                    with fut_lock:
                        seq = window_seq
                        window_seq += 1
                    fut = self._post_executor.submit(
                        self._translate_and_tts_window,
                        gen,
                        token,
                        batch_segs,
                        src_lang_arg,
                        win_end_t,
                        False,
                        is_startup_batch,
                        range_ctx,
                        seq,
                        win_start_t,
                        is_forward_range,
                        serialize_translation=False,
                        tts_futures_sink=range_tts_futures,
                        tts_futures_lock=fut_lock,
                        prior_source_lines=prior_lines,
                        wait_for_gate=None if is_startup_batch else startup_trans_gate,
                        signal_gate=startup_trans_gate if is_startup_batch else None,
                    )
                    with fut_lock:
                        range_trans_futures.append(fut)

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
                        _enqueue_batch(
                            startup_part,
                            src_lang_arg,
                            win_start_t,
                            startup_end_t,
                            True,
                            list(prev_src_tail[-4:]),
                        )
                        prev_src_tail = (prev_src_tail + [s.src_text for s in startup_part])[-4:]
                        idx = startup_cnt
                    elif allow_startup_split:
                        # Single segment startup window
                        _enqueue_batch(
                            all_segs,
                            src_lang_arg,
                            win_start_t,
                            win_end_t,
                            True,
                            list(prev_src_tail[-4:]),
                        )
                        prev_src_tail = (prev_src_tail + [s.src_text for s in all_segs])[-4:]
                        return

                    while idx < len(all_segs):
                        chunk = all_segs[idx : idx + chunk_size]
                        b_start = chunk[0].src_start if idx > 0 else win_start_t
                        is_tail_end = (idx + chunk_size) >= len(all_segs)
                        b_end = win_end_t if is_tail_end else chunk[-1].src_end
                        _enqueue_batch(
                            chunk,
                            src_lang_arg,
                            b_start,
                            b_end,
                            False,
                            list(prev_src_tail[-4:]),
                        )
                        prev_src_tail = (prev_src_tail + [s.src_text for s in chunk])[-4:]
                        idx += chunk_size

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
                    if self._coverage.is_covered(cursor, end_t):
                        if is_forward_range:
                            self._timeline.mark_asr_window_done(end_t, is_last=False)
                        if first_window:
                            startup_trans_gate.set()
                            if not self._startup_emitted:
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
                        is_last = bool(cached.get("is_last", next_start >= range_end - 0.25))
                        det_lang = cached.get("detected_lang", effective_src)
                        det_prob = float(cached.get("detected_prob", 1.0))
                    else:
                        attempt_end = end_t
                        max_extend_s = max(90.0, win_len * 3.0)
                        extend_step_s = 15.0
                        try:
                            while True:
                                self.stage_changed.emit("dub.stage.extract")
                                pcm = extract_audio_slice(
                                    self._file_path,
                                    cursor,
                                    attempt_end - cursor,
                                    audio_track_index=self._audio_track,
                                    cancel_token=token,
                                )
                                if self._is_stale(gen, token):
                                    return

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
                                    )

                                sents = commit_sents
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
                            # If a trailing/non-startup slice has corrupt container frames or transient
                            # decode error, skip this window cleanly so the rest of the video keeps dubbing.
                            if not first_window and "ffmpeg binary not found" not in str(win_exc):
                                logger.warning(
                                    "Window [%.1f..%.1fs] extract/ASR failed (%s); skipping slice to keep pipeline alive.",
                                    cursor,
                                    attempt_end,
                                    win_exc,
                                )
                                sents = []
                                next_start = attempt_end
                                is_last = attempt_end >= range_end - 0.25
                                det_lang = effective_src
                                det_prob = 0.0
                                self._coverage.add_interval(cursor, next_start)
                                if is_forward_range:
                                    self._timeline.mark_asr_window_done(next_start, is_last=False)
                                self.coverage_changed.emit()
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

                    if already_streamed:
                        cutoff_end = already_streamed[-1].end
                        tail_sents = [s for s in sents if s.start >= (cutoff_end - 0.05) and s.end > (cutoff_end + 0.05)]
                        dispatch_win_start = tail_sents[0].start if tail_sents else next_start
                        allow_split = False
                    else:
                        tail_sents = sents
                        dispatch_win_start = cursor
                        allow_split = first_window

                    # Create pending DubSegments and dispatch translate+TTS in parallel micro-batches
                    new_segs = [
                        DubSegment(
                            id=self._timeline.allocate_id(),
                            src_start=s.start,
                            src_end=s.end,
                            src_text=s.text,
                            status="pending",
                        )
                        for s in tail_sents
                        if s.text.strip()
                    ]
                    if new_segs:
                        self._timeline.add_segments(new_segs)

                    if not new_segs and not already_streamed:
                        self._coverage.add_interval(cursor, next_start)
                        if is_forward_range:
                            self._timeline.mark_asr_window_done(next_start, is_last=False)
                        self.coverage_changed.emit()
                        if first_window:
                            startup_trans_gate.set()
                            if not self._startup_emitted:
                                self._startup_emitted = True
                                self.startup_ready.emit(gen)
                    else:
                        if not first_window and not is_forward_range:
                            startup_trans_gate.set()
                        if is_forward_range:
                            self._timeline.mark_asr_window_done(next_start, is_last=False)
                        if new_segs:
                            _dispatch_segments(
                                new_segs,
                                det_lang or effective_src,
                                dispatch_win_start,
                                next_start,
                                allow_startup_split=allow_split,
                            )
                        elif already_streamed and next_start > already_streamed[-1].end:
                            # Trailing silence after streamed first sentence
                            self._coverage.add_interval(already_streamed[-1].end, next_start)
                            self.coverage_changed.emit()

                    cursor = next_start
                    first_window = False
                    if is_last:
                        break

                if is_forward_range and not range_trans_futures:
                    startup_trans_gate.set()

                # Wait for this range's translation futures, then remaining TTS futures
                while not self._is_stale(gen, token):
                    with fut_lock:
                        pending_trans = [f for f in range_trans_futures if not f.done()]
                    if not pending_trans:
                        break
                    for fut in pending_trans:
                        if self._is_stale(gen, token):
                            break
                        try:
                            fut.result()
                        except Exception as exc:
                            logger.debug("Post-window translate future error: %s", exc)

                while not self._is_stale(gen, token):
                    with fut_lock:
                        pending_tts = [f for f in range_tts_futures if not f.done()]
                    if not pending_tts:
                        break
                    for fut in pending_tts:
                        if self._is_stale(gen, token):
                            break
                        try:
                            fut.result()
                        except Exception as exc:
                            logger.debug("Post-window TTS future error: %s", exc)

                if is_forward_range and not self._is_stale(gen, token):
                    self._timeline.mark_forward_done()
                    self.coverage_changed.emit()

            with self._lock:
                if gen == self._generation:
                    self._active_range_ctxs.clear()

            # All ranges (forward + prefix backfill) completed cleanly
            if not self._is_stale(gen, token):
                self._timeline.mark_asr_window_done(self._duration, True)
                if not self._degraded:
                    all_segs = self._timeline.registry.get_all_ready() or self._timeline.get_all()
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
        now = time.monotonic()
        with self._sidecar_save_lock:
            if (now - self._last_sidecar_save_ts) < 4.0:
                return
            self._last_sidecar_save_ts = now
        try:
            sidecar = self._dub_sidecar_path(self._file_path)
            all_ready = self._timeline.registry.get_all_ready()
            if sidecar and all_ready:
                self._save_dub_sidecar(
                    sidecar,
                    self._cfg.dub.target_language,
                    self._detected_src_lang or self._cfg.dub.source_language,
                    self._duration,
                    all_ready,
                    complete=False,
                )
        except Exception as save_exc:
            logger.debug("Incremental sidecar save error: %s", save_exc)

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
        tts_futures_sink: list[Future] | None = None,
        tts_futures_lock: threading.Lock | None = None,
        prior_source_lines: list[str] | None = None,
        wait_for_gate: threading.Event | None = None,
        signal_gate: threading.Event | None = None,
    ) -> None:
        if self._is_stale(gen, token):
            if signal_gate is not None:
                signal_gate.set()
            return

        if range_ctx is None:
            range_ctx = _RangeTranslateContext()

        if wait_for_gate is not None:
            while not wait_for_gate.is_set() and not self._is_stale(gen, token):
                wait_for_gate.wait(timeout=0.1)

        if self._is_stale(gen, token):
            if signal_gate is not None:
                signal_gate.set()
            return

        if serialize_translation:
            # Optional per-range gate preserving strict sliding context across ordered callers
            with range_ctx.cv:
                while range_ctx.next_seq != window_seq and not self._is_stale(gen, token):
                    range_ctx.cv.wait(timeout=0.2)

            if self._is_stale(gen, token):
                with range_ctx.cv:
                    if range_ctx.next_seq <= window_seq:
                        range_ctx.next_seq = window_seq + 1
                    range_ctx.cv.notify_all()
                if signal_gate is not None:
                    signal_gate.set()
                return

        dst_lang = self._cfg.dub.target_language
        texts = [s.src_text for s in segs]
        translated: list[str] = []
        try:
            translator_impl = self._get_or_update_range_translator(range_ctx)
            translator = CachedTranslator(
                translator_impl, self._cache, retries=self._cfg.translate.retries
            )

            # 1. Translate (cancellable; provider + CachedTranslator own bounded retries/fallback)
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
            except CancelledError:
                return
            except Exception as exc:
                if self._is_stale(gen, token):
                    return
                logger.warning(
                    "Translation failed (%s); falling back to source text to prevent speech drop",
                    exc,
                )
                translated = list(texts)
        finally:
            if signal_gate is not None:
                signal_gate.set()
            if serialize_translation:
                with range_ctx.cv:
                    if range_ctx.next_seq <= window_seq:
                        range_ctx.next_seq = window_seq + 1
                    range_ctx.cv.notify_all()

        if self._is_stale(gen, token):
            return

        for s, tr_text in zip(segs, translated):
            s.dst_text = tr_text
            s.status = "translated"
        self._timeline.notify_segments_translated(segs)
        self.coverage_changed.emit()

        # 2. TTS synthesis (async concurrent via persistent _tts_executor -> Edge/Mithi TTS)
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

        batch_state = {"remaining": len(segs), "had_failure": False, "lock": threading.Lock()}

        def _synth_and_finalize(seg: DubSegment) -> None:
            ok = self._synthesize_one_segment(seg, slot_map.get(seg.id), gen, token)
            if self._is_stale(gen, token):
                return
            if is_first_window and not self._startup_emitted and seg.status in ("ready", "failed"):
                self._startup_emitted = True
                self.startup_ready.emit(gen)
            with batch_state["lock"]:
                if not ok:
                    batch_state["had_failure"] = True
                batch_state["remaining"] -= 1
                finished_batch = batch_state["remaining"] <= 0
                batch_ok = not batch_state["had_failure"]

            if finished_batch and not self._is_stale(gen, token):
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

        local_tts_futures: list[Future] = []
        for seg in segs:
            if self._is_stale(gen, token):
                break
            fut = self._tts_executor.submit(_synth_and_finalize, seg)
            local_tts_futures.append(fut)

        if tts_futures_sink is not None:
            if tts_futures_lock is not None:
                with tts_futures_lock:
                    tts_futures_sink.extend(local_tts_futures)
            else:
                tts_futures_sink.extend(local_tts_futures)
            return

        # Synchronous compatibility mode (e.g. direct unit test invocations)
        for fut in local_tts_futures:
            if self._is_stale(gen, token):
                break
            try:
                fut.result()
            except Exception as exc:
                logger.debug("TTS future error: %s", exc)
