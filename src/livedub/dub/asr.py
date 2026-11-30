"""faster-whisper ASR wrapper (singleton model with CUDA -> CPU int8 fallback)."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.cancel import CancellationToken
from .sentences import RawSegment, Sentence, Word, filter_hallucinations, group_into_sentences

logger = logging.getLogger(__name__)


@dataclass
class ASRResult:
    words: list[Word]
    language: str
    language_probability: float
    raw_segments: list[RawSegment]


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

    def unload(self) -> None:
        with self._lock:
            had_model = self._model is not None
            was_cuda = self._active_device == "cuda"
            self._model = None
            self._loaded_dir = ""
            self._loaded_sig = None
        if had_model:
            self._reclaim_model_memory(was_cuda)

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
            transcribe_kw: dict = {
                "language": lang_arg,
                "beam_size": max(1, int(beam_size)),
                "vad_filter": bool(vad_filter),
                "word_timestamps": True,
                "condition_on_previous_text": False,
            }
            if vad_filter:
                transcribe_kw["vad_parameters"] = {
                    "threshold": 0.32,
                    "min_speech_duration_ms": 120,
                    "min_silence_duration_ms": 500,
                    "speech_pad_ms": 250,
                }
            try:
                segments_iter, info = self._model.transcribe(pcm, **transcribe_kw)
            except TypeError:
                transcribe_kw.pop("vad_parameters", None)
                segments_iter, info = self._model.transcribe(pcm, **transcribe_kw)

            det_lang = str(getattr(info, "language", language or "en") or "en")
            det_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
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
                )

            raw_segments: list[RawSegment] = []
            first_dispatched = False
            for seg in segments_iter:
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
                    # Fallback if word timestamps absent
                    seg_words.append(
                        Word(
                            text=seg.text,
                            start=float(seg.start) + time_offset,
                            end=float(seg.end) + time_offset,
                            probability=1.0,
                        )
                    )

                raw_segments.append(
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

                if on_first_sentences is not None and not first_dispatched:
                    so_far_filtered = filter_hallucinations(raw_segments)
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

            filtered = filter_hallucinations(raw_segments)
            all_words: list[Word] = []
            for rs in filtered:
                all_words.extend(rs.words)

            return ASRResult(
                words=all_words,
                language=det_lang,
                language_probability=det_prob,
                raw_segments=filtered,
            )
