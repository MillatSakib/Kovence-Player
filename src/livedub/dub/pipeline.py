"""Dubbing pipeline orchestrator: windows, back-pressure, concurrent translate+TTS, cancellation."""

from __future__ import annotations

import json
import logging
import os
import queue
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
from .ledger import CoverageLedger
from .sentences import Sentence, Word, compute_window_commit, group_into_sentences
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


class DubPipeline(QObject):
    """
    Runs ASR (1 window at a time) + concurrent Translation & Edge TTS for committed sentences.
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
        self._post_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="DubPost")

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
                self._timeline.clear_from(keep_existing_before)
            else:
                self._timeline.reset(window_start=start_pos)
                self._detected_src_lang = None
                self._lang_votes.clear()
                self._coverage.clear()
                sidecar = self._dub_sidecar_path(file_path)
                cached = self._load_dub_sidecar(sidecar, self._cfg.dub.target_language)
                if cached:
                    for s in cached:
                        self._coverage.add_interval(float(s["src_start"]), float(s["src_end"]))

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
    def _load_dub_sidecar(sidecar: Path | None, target_lang: str) -> list[dict] | None:
        if sidecar is None or not sidecar.exists():
            return None
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if data.get("version", 1) < 3:
                return None
            if data.get("target_language") != target_lang:
                return None
            segs = data.get("segments")
            if isinstance(segs, list) and segs:
                return segs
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
    ) -> bool:
        if sidecar is None or not segments:
            return False
        try:
            ordered = sorted(segments, key=lambda s: s.src_start)
            payload = {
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
                    if s.src_text.strip()
                ],
            }
            fd, tmp_name = tempfile.mkstemp(prefix=f".{sidecar.name}.", suffix=".tmp", dir=str(sidecar.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
            os.replace(tmp_name, sidecar)
            return True
        except Exception as exc:
            logger.warning("Failed to save .dub sidecar %s: %s", sidecar, exc)
            return False

    def _effective_tts_concurrency(self) -> int:
        configured = max(1, self._cfg.tts.concurrency)
        is_mithi = self._cfg.tts.engine == "mithi" or (
            self._cfg.tts.engine == "auto"
            and self._auto_tts._mithi.is_available(self._cfg.dub.target_language)
        )
        if is_mithi:
            # Mithi uses 6 PyTorch CPU threads per worker. Cap offline concurrency
            # to min(2, configured) to avoid CPU contention across P-cores.
            return min(2, configured)
        return configured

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

        # Order synthesis: segments from start_pos onward first, then 0..start_pos
        forward = [s for s in all_segs if s.src_end > start_pos]
        earlier = [s for s in all_segs if s.src_end <= start_pos]
        startup_end = start_pos + float(self._cfg.dub.startup_window_seconds)
        startup_group = [s for s in forward if s.src_start <= startup_end] or forward[:3]
        rest_group = [s for s in forward if s not in startup_group] + earlier

        def _synth_one(seg: DubSegment) -> None:
            if self._is_stale(gen, token):
                return
            txt = seg.dst_text or ""
            if not txt.strip():
                seg.status = "failed"
                self._timeline.notify_segment_updated(seg)
                return
            try:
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
                )
                if self._is_stale(gen, token):
                    return
                seg.clip_path = clip_path
                seg.clip_duration = dur
                seg.status = "ready"
                self.tts_engine_changed.emit(self._auto_tts.last_engine_used)
            except OfflineTTSUnavailableError as exc:
                # Offline TTS (Mithi) selected but unavailable — warn once then fall back to Edge TTS
                if not self._offline_warned:
                    self._offline_warned = True
                    self.offline_tts_warning.emit(str(exc), self._cfg.tts.engine == "mithi")
                try:
                    clip_path, dur = self._auto_tts.edge.synthesize_cached(
                        self._cache, txt,
                        self._cfg.tts.voice, self._cfg.tts.rate,
                        self._cfg.tts.pitch, self._cfg.tts.volume,
                    )
                    if not self._is_stale(gen, token):
                        seg.clip_path = clip_path
                        seg.clip_duration = dur
                        seg.status = "ready"
                        self._auto_tts.last_engine_used = "edge"
                        self.tts_engine_changed.emit("edge")
                except Exception as edge_exc:
                    logger.warning("Edge TTS fallback also failed for sidecar seg %d (%s)", seg.id, edge_exc)
                    seg.status = "failed"
            except Exception as exc:
                logger.warning("TTS failed for sidecar seg %d (%s)", seg.id, exc)
                seg.status = "failed"
            self._timeline.notify_segment_updated(seg)

        with ThreadPoolExecutor(max_workers=self._effective_tts_concurrency()) as pool:
            if startup_group and not self._is_stale(gen, token):
                list(pool.map(_synth_one, startup_group))
            if not self._is_stale(gen, token) and not self._startup_emitted:
                self._startup_emitted = True
                self.startup_ready.emit(gen)
            if rest_group and not self._is_stale(gen, token):
                list(pool.map(_synth_one, rest_group))

        if not self._is_stale(gen, token):
            self._timeline.mark_asr_window_done(self._duration, True)
            self._maybe_export_dub_audio(gen, token)

    def _maybe_export_dub_audio(self, gen: int, token: CancellationToken) -> None:
        if self._is_stale(gen, token) or self._degraded:
            return
        opus_path = dub_audio_sidecar_path(self._file_path)
        if opus_path is None:
            return
        all_segs = self._timeline.registry.get_all_ready() or self._timeline.get_all()
        if all_segs and export_dub_opus(
            self._duration,
            all_segs,
            opus_path,
            max_audio_speed=self._cfg.dub.max_audio_speed,
        ):
            if not self._is_stale(gen, token):
                self.dub_audio_saved.emit(str(opus_path))

    def _asr_worker(self, gen: int, token: CancellationToken, start_pos: float) -> None:
        try:
            sidecar = self._dub_sidecar_path(self._file_path)
            cached_script = self._load_dub_sidecar(sidecar, self._cfg.dub.target_language)
            if cached_script is not None:
                logger.info("Loaded existing .dub script: %s (%d segments)", sidecar, len(cached_script))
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
            pending_post_futures = []
            ranges: list[tuple[float, float]] = [(cursor, self._duration)]
            if cursor > 1.0:
                # Started from middle: after reaching end, wrap around for 0..start_pos
                ranges.append((0.0, cursor))

            for range_start, range_end in ranges:
                range_ctx = _RangeTranslateContext()
                with self._lock:
                    if self._is_stale(gen, token):
                        return
                    self._active_range_ctxs.append(range_ctx)
                window_seq = 0
                cursor = range_start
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
                        else min(35.0, float(self._cfg.dub.buffer_seconds))
                    )
                    end_t = min(cursor + win_len, range_end)
                    if not first_window and self._coverage.is_covered(cursor, end_t):
                        cursor = end_t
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
                        is_last = end_t >= range_end - 0.25
                        det_lang = cached.get("detected_lang", effective_src)
                        det_prob = float(cached.get("detected_prob", 1.0))
                    else:
                        self.stage_changed.emit("dub.stage.extract")
                        pcm = extract_audio_slice(
                            self._file_path,
                            cursor,
                            end_t - cursor,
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
                        asr_res = ASREngine.instance().transcribe(
                            pcm,
                            time_offset=cursor,
                            language=None if effective_src == "auto" else effective_src,
                            beam_size=self._cfg.asr.beam_size,
                            vad_filter=self._cfg.asr.vad_filter,
                            abort_if_language=abort_lang,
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
                            next_start = end_t
                            is_last = end_t >= range_end - 0.25
                        else:
                            sents = group_into_sentences(
                                asr_res.words,
                                max_sentence_seconds=self._cfg.dub.max_sentence_seconds,
                            )
                            sents, next_start, is_last = compute_window_commit(
                                sents, cursor, end_t, range_end
                            )
                            self._cache.put_asr_window(
                                asr_key,
                                {
                                    "sentences": [
                                        {"text": s.text, "start": s.start, "end": s.end, "term": s.ends_with_terminator}
                                        for s in sents
                                    ],
                                    "next_start": next_start,
                                    "detected_lang": det_lang,
                                    "detected_prob": det_prob,
                                },
                            )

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

                    # Create pending DubSegments and dispatch translate+TTS concurrently with next ASR window
                    new_segs = [
                        DubSegment(
                            id=self._timeline.allocate_id(),
                            src_start=s.start,
                            src_end=s.end,
                            src_text=s.text,
                            status="pending",
                        )
                        for s in sents
                        if s.text.strip()
                    ]
                    if new_segs:
                        self._timeline.add_segments(new_segs)

                    # Mark ASR progress; ready_until will advance as segments finish TTS
                    if not new_segs:
                        self._timeline.mark_asr_window_done(next_start, is_last and range_end >= self._duration - 0.25)
                        if first_window and not self._startup_emitted:
                            self._startup_emitted = True
                            self.startup_ready.emit(gen)
                    else:
                        seq = window_seq
                        window_seq += 1
                        fut = self._post_executor.submit(
                            self._translate_and_tts_window,
                            gen,
                            token,
                            new_segs,
                            det_lang or effective_src,
                            next_start,
                            is_last and range_end >= self._duration - 0.25,
                            first_window,
                            range_ctx,
                            seq,
                        )
                        pending_post_futures.append(fut)

                    cursor = next_start
                    first_window = False
                    if is_last:
                        break

            for fut in pending_post_futures:
                if self._is_stale(gen, token):
                    break
                try:
                    fut.result()
                except Exception as exc:
                    logger.debug("Post-window future error: %s", exc)
            with self._lock:
                if gen == self._generation:
                    self._active_range_ctxs.clear()

            # Save full .dub sidecar script if whole video completed cleanly
            if not self._is_stale(gen, token) and not self._degraded:
                all_segs = self._timeline.get_all()
                if all_segs and self._save_dub_sidecar(
                    sidecar,
                    self._cfg.dub.target_language,
                    self._detected_src_lang or self._cfg.dub.source_language,
                    self._duration,
                    all_segs,
                ):
                    self.dub_script_saved.emit(str(sidecar))
                self._maybe_export_dub_audio(gen, token)

            # Guarantee startup_ready is emitted even if cursor >= duration (e.g. near EOF)
            if not self._is_stale(gen, token) and not self._startup_emitted:
                self._timeline.mark_asr_window_done(self._duration, True)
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
        )

    def _get_or_update_range_translator(self, range_ctx: _RangeTranslateContext) -> Translator:
        sig = self._translator_config_sig()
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
    ) -> None:
        if self._is_stale(gen, token):
            return

        if range_ctx is None:
            range_ctx = _RangeTranslateContext()

        # Serialize only translation per range so each request receives up to the
        # previous 2 responses as sliding context, while TTS continues concurrently.
        with range_ctx.cv:
            while range_ctx.next_seq != window_seq and not self._is_stale(gen, token):
                range_ctx.cv.wait(timeout=0.2)

        if self._is_stale(gen, token):
            with range_ctx.cv:
                if range_ctx.next_seq <= window_seq:
                    range_ctx.next_seq = window_seq + 1
                range_ctx.cv.notify_all()
            return

        dst_lang = self._cfg.dub.target_language
        texts = [s.src_text for s in segs]
        translated: list[str] = []
        try:
            translator_impl = self._get_or_update_range_translator(range_ctx)
            translator = CachedTranslator(
                translator_impl, self._cache, retries=self._cfg.translate.retries
            )

            # 1. Translate
            self.stage_changed.emit("dub.stage.translate")
            for attempt in range(4):
                if self._is_stale(gen, token):
                    return
                try:
                    translated = translator.translate_batch(texts, src_lang, dst_lang)
                    if self._degraded:
                        self._degraded = False
                        self.network_degraded.emit(False, "")
                    self.translation_provider_changed.emit(translator.provider_name)
                    break
                except Exception as exc:
                    logger.warning("Translation attempt %d/4 failed: %s", attempt + 1, exc)
                    if attempt == 3:
                        logger.warning("All translation attempts failed; falling back to source text to prevent speech drop")
                        translated = list(texts)
                    else:
                        time.sleep(2.0 * (attempt + 1))
        finally:
            with range_ctx.cv:
                if range_ctx.next_seq <= window_seq:
                    range_ctx.next_seq = window_seq + 1
                range_ctx.cv.notify_all()

        if self._is_stale(gen, token):
            return

        for s, tr_text in zip(segs, translated):
            s.dst_text = tr_text
            s.status = "translated"

        # 2. TTS synthesis (concurrent via ThreadPoolExecutor -> EdgeTTS asyncio loop)
        self.stage_changed.emit("dub.stage.tts")

        def _synth_one(seg: DubSegment) -> None:
            if self._is_stale(gen, token):
                return
            txt = seg.dst_text or ""
            if not txt.strip():
                seg.status = "failed"
                self._timeline.notify_segment_updated(seg)
                return
            try:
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
                )
                if self._is_stale(gen, token):
                    return
                seg.clip_path = clip_path
                seg.clip_duration = dur
                seg.status = "ready"
                if self._degraded:
                    self._degraded = False
                    self.network_degraded.emit(False, "")
                self.tts_engine_changed.emit(self._auto_tts.last_engine_used)
            except OfflineTTSUnavailableError as exc:
                # Offline TTS (Mithi) selected but unavailable — warn once then fall back to Edge TTS
                if not self._offline_warned:
                    self._offline_warned = True
                    self.offline_tts_warning.emit(str(exc), self._cfg.tts.engine == "mithi")
                try:
                    clip_path, dur = self._auto_tts.edge.synthesize_cached(
                        self._cache, txt,
                        self._cfg.tts.voice, self._cfg.tts.rate,
                        self._cfg.tts.pitch, self._cfg.tts.volume,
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
                except Exception as edge_exc:
                    logger.warning("Edge TTS fallback also failed for seg %d (%s)", seg.id, edge_exc)
                    seg.status = "failed"
                    if not self._degraded:
                        self._degraded = True
                        self.network_degraded.emit(True, str(edge_exc))
            except Exception as exc:
                logger.warning("TTS failed for seg %d (%s), retrying with Edge TTS fallback", seg.id, exc)
                try:
                    clip_path, dur = self._auto_tts.edge.synthesize_cached(
                        self._cache, txt,
                        self._cfg.tts.voice, self._cfg.tts.rate,
                        self._cfg.tts.pitch, self._cfg.tts.volume,
                    )
                    if not self._is_stale(gen, token):
                        seg.clip_path = clip_path
                        seg.clip_duration = dur
                        seg.status = "ready"
                        self._auto_tts.last_engine_used = "edge"
                        self.tts_engine_changed.emit("edge")
                except Exception as final_exc:
                    logger.warning("Final TTS fallback failed for seg %d (%s)", seg.id, final_exc)
                    seg.status = "failed"
            if seg.status == "ready":
                self._coverage.add_interval(seg.src_start, seg.src_end)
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
                        )
                    if self._coverage.is_fully_covered(self._duration):
                        self._maybe_export_dub_audio(gen, token)
                except Exception as save_exc:
                    logger.debug("Incremental sidecar save error: %s", save_exc)
            self._timeline.notify_segment_updated(seg)

        with ThreadPoolExecutor(max_workers=self._effective_tts_concurrency()) as pool:
            list(pool.map(_synth_one, segs))

        if not self._is_stale(gen, token):
            self._timeline.mark_asr_window_done(next_start, is_last)
            if is_first_window and not self._startup_emitted:
                self._startup_emitted = True
                self.startup_ready.emit(gen)
