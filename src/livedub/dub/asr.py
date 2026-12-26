"""faster-whisper ASR wrapper (singleton model with CUDA -> CPU int8 fallback)."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from ..utils.cancel import CancellationToken
from .sentences import (
    RawSegment,
    Sentence,
    Word,
    filter_hallucinations,
    group_into_sentences,
    is_gibberish_text,
)

logger = logging.getLogger(__name__)

# Niche/low-resource languages that Whisper-small frequently mis-fires on for accented
# English or noisy intros (causing byte-loop gibberish and runaway compression retries).
_NICHE_CONFUSABLE_LANGS = frozenset({
    "as", "la", "cy", "sn", "jw", "haw", "mi", "fo", "oc", "br",
    "nn", "ba", "tt", "tk", "ps", "sd", "si", "km", "lo", "my",
    "bo", "yi", "ht", "mg",
})


@dataclass
class ASRResult:
    words: list[Word]
    language: str
    language_probability: float
    raw_segments: list[RawSegment]
    all_language_probs: list[tuple[str, float]] | None = None


class ASREngine:
    """Thread-safe singleton wrapper around faster_whisper.WhisperModel."""

    _instance: ASREngine | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._loaded_dir: str = ""
        self._loaded_sig: tuple[str, str, str, int] | None = None
        self._active_device: str = "cpu"
        self._active_compute_type: str = "int8"
        self._last_error: str = ""

    @classmethod
    def instance(cls) -> ASREngine:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def active_device(self) -> str:
        return self._active_device

    @property
    def active_compute_type(self) -> str:
        return self._active_compute_type

    @property
    def last_error(self) -> str:
        return self._last_error

    @staticmethod
    def _reclaim_model_memory(was_cuda: bool) -> None:
        gc.collect()
        if was_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def unload(self, *, non_blocking: bool = False) -> bool:
        """Release cached WhisperModel weights.

        When `non_blocking=True` (used on app shutdown), returns immediately without waiting
        if an active transcription holds `self._lock`, preventing multi-second UI close freezes.
        """
        if non_blocking:
            if not self._lock.acquire(blocking=False):
                return False
            try:
                had_model = self._model is not None
                was_cuda = self._active_device == "cuda"
                self._model = None
                self._loaded_dir = ""
                self._loaded_sig = None
            finally:
                self._lock.release()
            if had_model:
                self._reclaim_model_memory(was_cuda)
            return had_model

        with self._lock:
            had_model = self._model is not None
            was_cuda = self._active_device == "cuda"
            self._model = None
            self._loaded_dir = ""
            self._loaded_sig = None
        if had_model:
            self._reclaim_model_memory(was_cuda)
        return had_model

    def _resolve_device_and_compute(self, device: str, compute_type: str) -> tuple[str, str]:
        if device == "auto":
            cuda_ok = False
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() > 0:
                    cuda_ok = True
            except Exception:
                cuda_ok = False
            resolved_dev = "cuda" if cuda_ok else "cpu"
        else:
            resolved_dev = device

        if compute_type == "auto":
            resolved_ct = "float16" if resolved_dev == "cuda" else "int8"
        else:
            resolved_ct = compute_type

        return resolved_dev, resolved_ct

    def ensure_loaded(
        self,
        model_dir: Path,
        device: str = "auto",
        compute_type: str = "auto",
        cpu_threads: int = 0,
    ) -> None:
        with self._lock:
            dir_str = str(model_dir)
            req_sig = (dir_str, str(device), str(compute_type), int(cpu_threads))
            if self._model is not None and self._loaded_sig == req_sig:
                return

            # Release existing weights before allocating replacements so RAM/VRAM never spikes 2x.
            if self._model is not None:
                prev_cuda = self._active_device == "cuda"
                self._model = None
                self._loaded_dir = ""
                self._loaded_sig = None
                self._reclaim_model_memory(prev_cuda)

            from faster_whisper import WhisperModel

            dev, ct = self._resolve_device_and_compute(device, compute_type)
            kwargs: dict = {"device": dev, "compute_type": ct, "local_files_only": True}
            if cpu_threads > 0:
                kwargs["cpu_threads"] = cpu_threads

            try:
                logger.info("Loading WhisperModel from %s (device=%s, compute_type=%s)", dir_str, dev, ct)
                self._model = WhisperModel(dir_str, **kwargs)
                self._loaded_dir = dir_str
                self._loaded_sig = req_sig
                self._active_device = dev
                self._active_compute_type = ct
                self._last_error = ""
            except Exception as exc:
                if device == "auto" and dev == "cuda":
                    logger.warning("CUDA load failed (%s); falling back to CPU int8.", exc)
                    cpu_kwargs = {"device": "cpu", "compute_type": "int8", "local_files_only": True}
                    if cpu_threads > 0:
                        cpu_kwargs["cpu_threads"] = cpu_threads
                    self._model = WhisperModel(dir_str, **cpu_kwargs)
                    self._loaded_dir = dir_str
                    self._loaded_sig = req_sig
                    self._active_device = "cpu"
                    self._active_compute_type = "int8"
                    self._last_error = ""
                else:
                    self._last_error = str(exc)
                    raise

    def test_load(
        self,
        model_dir: Path,
        device: str = "auto",
        compute_type: str = "auto",
        cpu_threads: int = 0,
    ) -> None:
        """Load the model and run a tiny silent clip to verify integrity."""
        import numpy as np

        self.ensure_loaded(model_dir, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        silence = np.zeros(8000, dtype=np.float32)  # 0.5 s at 16 kHz
        with self._lock:
            assert self._model is not None
            segs, _ = self._model.transcribe(silence, beam_size=1, vad_filter=False)
            list(segs)

    def transcribe(
        self,
        pcm: np.ndarray,
        time_offset: float = 0.0,
        language: str | None = None,
        beam_size: int = 1,
        vad_filter: bool = True,
        abort_if_language: str | None = None,
        cancel_token: CancellationToken | None = None,
        on_first_sentences: Callable[[list[Sentence]], None] | None = None,
        max_sentence_seconds: float = 12.0,
    ) -> ASRResult:
        """Transcribe 16 kHz mono float32 PCM and return words shifted by `time_offset`."""
        import numpy as np

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        with self._lock:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if self._model is None:
                raise RuntimeError("Whisper model is not loaded")

            if pcm.size == 0:
                return ASRResult(words=[], language=language or "en", language_probability=0.0, raw_segments=[])

            if not np.all(np.isfinite(pcm)):
                pcm = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0)
            if pcm.dtype != np.float32:
                pcm = pcm.astype(np.float32, copy=False)
            # Silero VAD & Whisper expect at least ~100ms (1600 samples at 16 kHz);
            # return empty cleanly on tiny end-of-file remnants so VAD never raises.
            if pcm.size < 1600:
                return ASRResult(words=[], language=language or "en", language_probability=0.0, raw_segments=[])

            lang_arg = None if (not language or language == "auto") else language
            # Cap best_of=1 and temperature=(0.0, 0.2) + no_repeat_ngram_size=5 so noisy or
            # wrong-language chunks never spiral into faster-whisper's default 26-pass
            # (6 temperatures x best_of=5) CPU hang.
            base_kw: dict = {
                "language": lang_arg,
                "beam_size": max(1, int(beam_size)),
                "best_of": 1,
                "temperature": (0.0, 0.2),
                "no_repeat_ngram_size": 5,
                "vad_filter": bool(vad_filter),
                "word_timestamps": True,
                "condition_on_previous_text": False,
            }
            if vad_filter:
                base_kw["vad_parameters"] = {
                    "threshold": 0.32,
                    "min_speech_duration_ms": 120,
                    "min_silence_duration_ms": 500,
                    "speech_pad_ms": 250,
                }

            def _run_model_transcribe(eff_lang: str | None) -> tuple[object, object]:
                kw = dict(base_kw)
                kw["language"] = eff_lang
                try:
                    return self._model.transcribe(pcm, **kw)
                except TypeError:
                    for opt in ("vad_parameters", "no_repeat_ngram_size", "temperature", "best_of"):
                        kw.pop(opt, None)
                    return self._model.transcribe(pcm, **kw)

            def _extract_top_probs(info_obj: object) -> list[tuple[str, float]] | None:
                raw_probs = getattr(info_obj, "all_language_probs", None)
                if not raw_probs:
                    return None
                cleaned: list[tuple[str, float]] = []
                for pair in raw_probs:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        try:
                            cleaned.append((str(pair[0]), float(pair[1])))
                        except (TypeError, ValueError):
                            continue
                cleaned.sort(key=lambda kv: kv[1], reverse=True)
                return cleaned[:5] or None

            def _consume_segments(
                segments_iter: object,
                *,
                expected_lang: str,
                allow_early_stream: bool,
            ) -> tuple[list[RawSegment], list[RawSegment]]:
                raw_list: list[RawSegment] = []
                first_dispatched = False
                for seg in segments_iter:  # type: ignore[union-attr]
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled()
                    seg_words: list[Word] = []
                    if getattr(seg, "words", None):
                        for w in seg.words:
                            seg_words.append(
                                Word(
                                    text=w.word,
                                    start=float(w.start) + time_offset,
                                    end=float(w.end) + time_offset,
                                    probability=float(getattr(w, "probability", 1.0) or 1.0),
                                )
                            )
                    else:
                        seg_words.append(
                            Word(
                                text=seg.text,
                                start=float(seg.start) + time_offset,
                                end=float(seg.end) + time_offset,
                                probability=1.0,
                            )
                        )
                    raw_list.append(
                        RawSegment(
                            text=seg.text,
                            start=float(seg.start) + time_offset,
                            end=float(seg.end) + time_offset,
                            words=seg_words,
                            no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                            avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                            compression_ratio=float(getattr(seg, "compression_ratio", 1.0) or 1.0),
                        )
                    )
                    if allow_early_stream and on_first_sentences is not None and not first_dispatched:
                        so_far_filtered = filter_hallucinations(raw_list, expected_lang=expected_lang)
                        so_far_words = [w for rs in so_far_filtered for w in rs.words]
                        grouped = group_into_sentences(
                            so_far_words, max_sentence_seconds=max_sentence_seconds
                        )
                        terminated_prefix: list[Sentence] = []
                        for sent in grouped:
                            if sent.ends_with_terminator and sent.text.strip():
                                terminated_prefix.append(sent)
                            else:
                                break
                        if terminated_prefix:
                            last_t = terminated_prefix[-1]
                            n_words = len(last_t.words) if last_t.words else len(last_t.text.split())
                            if len(terminated_prefix) >= 2 or (last_t.duration > 1.2 and n_words >= 3):
                                first_dispatched = True
                                try:
                                    on_first_sentences(list(terminated_prefix))
                                except Exception:
                                    logger.debug("on_first_sentences callback error", exc_info=True)
                return raw_list, filter_hallucinations(raw_list, expected_lang=expected_lang)

            def _pick_rescue_lang(
                det_l: str,
                det_p: float,
                top_probs: list[tuple[str, float]] | None,
                raw_list: list[RawSegment],
                filtered_list: list[RawSegment],
            ) -> str | None:
                if lang_arg is not None:
                    return None
                det_base = det_l.split("-")[0].strip().lower()
                is_bad = False
                if raw_list:
                    dropped_ratio = 1.0 - (len(filtered_list) / len(raw_list))
                    avg_lp = sum(r.avg_logprob for r in raw_list) / len(raw_list)
                    max_cr = max(r.compression_ratio for r in raw_list)
                    gib_cnt = sum(1 for r in raw_list if is_gibberish_text(r.text, expected_lang=det_base))
                    if dropped_ratio >= 0.5 or avg_lp < -1.05 or max_cr > 2.4 or gib_cnt > 0:
                        is_bad = True
                if not is_bad and not (det_base in _NICHE_CONFUSABLE_LANGS and det_p < 0.78):
                    return None
                if top_probs:
                    # Pick the strongest non-niche runner-up fairly (preferring 'en' only on ties/high prob).
                    candidates = [
                        (cand, prob, cand.split("-")[0].strip().lower())
                        for cand, prob in top_probs
                        if cand.split("-")[0].strip().lower() != det_base
                        and cand.split("-")[0].strip().lower() not in _NICHE_CONFUSABLE_LANGS
                    ]
                    candidates.sort(key=lambda item: (item[1], 1 if item[2] == "en" else 0), reverse=True)
                    if candidates:
                        best_cand, best_prob, best_cb = candidates[0]
                        if (
                            best_prob >= 0.25
                            or (det_base in _NICHE_CONFUSABLE_LANGS and best_cb == "en" and best_prob >= 0.20)
                            or (is_bad and best_prob >= 0.18)
                        ):
                            return best_cand
                return None

            def _quality_score(raw_list: list[RawSegment], filtered_list: list[RawSegment]) -> tuple[int, float, float, float]:
                word_cnt = sum(len(r.words) for r in filtered_list)
                kept_ratio = (len(filtered_list) / len(raw_list)) if raw_list else 0.0
                avg_lp = (
                    sum(r.avg_logprob for r in filtered_list) / len(filtered_list)
                    if filtered_list
                    else -9.0
                )
                return (1 if word_cnt >= 2 else 0, round(kept_ratio, 2), avg_lp, float(word_cnt))

            segments_iter, info = _run_model_transcribe(lang_arg)
            det_lang = str(getattr(info, "language", language or "en") or "en")
            det_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
            top_probs = _extract_top_probs(info)
            if (
                abort_if_language
                and det_lang.split("-")[0].lower() == abort_if_language.split("-")[0].lower()
                and (lang_arg is not None or det_prob >= 0.6)
            ):
                return ASRResult(
                    words=[],
                    language=det_lang,
                    language_probability=det_prob,
                    raw_segments=[],
                    all_language_probs=top_probs,
                )

            det_base = det_lang.split("-")[0].strip().lower()
            defer_early_stream = (
                lang_arg is None
                and det_base in _NICHE_CONFUSABLE_LANGS
                and det_prob < 0.78
            )
            raw_segments, filtered = _consume_segments(
                segments_iter,
                expected_lang=det_base,
                allow_early_stream=not defer_early_stream,
            )

            rescue_lang = _pick_rescue_lang(det_lang, det_prob, top_probs, raw_segments, filtered)
            if rescue_lang and rescue_lang != det_lang:
                logger.info(
                    "Auto-detected '%s' (prob=%.2f) looked shaky/garbled; retrying once with '%s'.",
                    det_lang,
                    det_prob,
                    rescue_lang,
                )
                r_iter, r_info = _run_model_transcribe(rescue_lang)
                rescue_base = rescue_lang.split("-")[0].strip().lower()
                if abort_if_language and rescue_base == abort_if_language.split("-")[0].strip().lower():
                    return ASRResult(
                        words=[],
                        language=rescue_lang,
                        language_probability=max(
                            0.6,
                            float(getattr(r_info, "language_probability", 0.0) or 0.0),
                        ),
                        raw_segments=[],
                        all_language_probs=top_probs,
                    )
                r_raw, r_filtered = _consume_segments(
                    r_iter,
                    expected_lang=rescue_lang,
                    allow_early_stream=defer_early_stream,
                )
                if r_filtered and (
                    not filtered
                    or _quality_score(r_raw, r_filtered) > _quality_score(raw_segments, filtered)
                ):
                    raw_segments, filtered = r_raw, r_filtered
                    det_lang = rescue_lang
                    rescue_prob = next(
                        (p for l_code, p in (top_probs or ()) if l_code.split("-")[0].lower() == rescue_base),
                        0.0,
                    )
                    r_avg_lp = (
                        sum(r.avg_logprob for r in r_filtered) / len(r_filtered)
                        if r_filtered
                        else -9.0
                    )
                    kept_ratio = (len(r_filtered) / len(r_raw)) if r_raw else 0.0
                    if rescue_base not in _NICHE_CONFUSABLE_LANGS and rescue_prob >= 0.25 and kept_ratio >= 0.8 and r_avg_lp >= -0.95:
                        det_prob = max(rescue_prob, 0.75)
                    elif rescue_base not in _NICHE_CONFUSABLE_LANGS and rescue_prob >= 0.18 and r_avg_lp >= -0.95:
                        det_prob = max(rescue_prob, 0.55)
                    else:
                        det_prob = rescue_prob

            all_words: list[Word] = []
            for rs in filtered:
                all_words.extend(rs.words)

            return ASRResult(
                words=all_words,
                language=det_lang,
                language_probability=det_prob,
                raw_segments=filtered,
                all_language_probs=top_probs,
            )
