"""TTSProvider interface, EdgeTTSProvider with dedicated asyncio loop, voice list cache & fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from ..constants import FALLBACK_VOICES, SUPPORTED_LANGUAGES, XTTS_SUPPORTED_LANGUAGES
from ..utils.net import apply_ssl_env_for_windows
from .audio_extract import find_ffmpeg
from .cache import CacheManager, make_tts_key, measure_mp3_duration

logger = logging.getLogger(__name__)

# Strip emoji / music symbols while keeping normal punctuation and Unicode letters
_MUSIC_AND_SYMBOL_RE = re.compile(r"[♪♫♬♩★☆✦✧✨🎤🎧🎵🎶🎬🎭]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "]+",
    flags=re.UNICODE,
)


def normalize_tts_text(text: str) -> str:
    """Strip emoji/music symbols and collapse whitespace before TTS."""
    cleaned = _MUSIC_AND_SYMBOL_RE.sub(" ", text)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


@dataclass
class VoiceInfo:
    short_name: str
    friendly_name: str
    locale: str
    gender: str


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        out_path: Path,
    ) -> float:
        """Synthesize speech to `out_path` and return duration in seconds."""

    @abstractmethod
    def list_voices(self) -> list[VoiceInfo]:
        """Return available voices."""


class EdgeTTSProvider(TTSProvider):
    """Edge TTS running on a dedicated background asyncio event loop thread."""

    _RETRY_DELAYS = (0.5, 1.5, 3.0)

    def __init__(self, concurrency: int = 3) -> None:
        apply_ssl_env_for_windows()
        self._concurrency = max(1, int(concurrency))
        self._loop = asyncio.new_event_loop()
        self._sem: asyncio.Semaphore | None = None
        self._thread = threading.Thread(
            target=self._run_loop, name="EdgeTTSLoop", daemon=True
        )
        self._thread.start()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._sem = asyncio.Semaphore(self._concurrency)
        self._loop.run_forever()

    def _submit(self, coro) -> Future:
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def shutdown(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

    async def _synth_async(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        out_path: Path,
    ) -> float:
        import edge_tts

        assert self._sem is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".mp3.part")

        last_exc: Exception | None = None
        for attempt in range(len(self._RETRY_DELAYS) + 1):
            try:
                async with self._sem:
                    comm = edge_tts.Communicate(
                        text=text,
                        voice=voice,
                        rate=rate or "+0%",
                        pitch=pitch or "+0Hz",
                        volume=volume or "+0%",
                    )
                    await asyncio.wait_for(comm.save(str(tmp_path)), timeout=25.0)

                dur = measure_mp3_duration(tmp_path)
                if dur <= 0.0:
                    raise RuntimeError("Generated MP3 is empty or corrupt")
                tmp_path.replace(out_path)
                return dur
            except Exception as exc:
                last_exc = exc
                tmp_path.unlink(missing_ok=True)
                if attempt < len(self._RETRY_DELAYS):
                    delay = self._RETRY_DELAYS[attempt]
                    logger.warning(
                        "EdgeTTS attempt %d failed (%s); retrying in %.1fs",
                        attempt + 1, exc, delay,
                    )
                    await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def synthesize(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        out_path: Path,
    ) -> float:
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        fut = self._submit(self._synth_async(cleaned, voice, rate, pitch, volume, out_path))
        return float(fut.result(timeout=90.0))

    def synthesize_cached(
        self,
        cache: CacheManager,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
    ) -> tuple[Path, float]:
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        key = make_tts_key(cleaned, voice, rate, pitch, volume)
        cached = cache.get_tts_clip(key)
        if cached is not None:
            return cached
        out_path = cache.tts_clip_path(key)
        dur = self.synthesize(cleaned, voice, rate, pitch, volume, out_path)
        cache.put_tts_clip(key, out_path, dur)
        return out_path, dur

    async def _list_voices_async(self) -> list[VoiceInfo]:
        import edge_tts

        raw = await asyncio.wait_for(edge_tts.list_voices(), timeout=15.0)
        voices: list[VoiceInfo] = []
        for v in raw:
            voices.append(
                VoiceInfo(
                    short_name=str(v.get("ShortName", "")),
                    friendly_name=str(v.get("FriendlyName", v.get("ShortName", ""))),
                    locale=str(v.get("Locale", "")),
                    gender=str(v.get("Gender", "")),
                )
            )
        return voices

    def list_voices(self) -> list[VoiceInfo]:
        fut = self._submit(self._list_voices_async())
        return fut.result(timeout=20.0)


class XTTSProvider:
    """Offline Coqui XTTS-v2 provider using downloaded `xtts-v2` model."""

    _lock = threading.Lock()
    _model = None
    _loaded_dir: str = ""

    def __init__(self, models_dir: Path) -> None:
        self._model_dir = Path(models_dir) / "xtts-v2"

    def is_available(self, lang_code: str) -> bool:
        base_lang = lang_code.split("-")[0].lower()
        if base_lang not in XTTS_SUPPORTED_LANGUAGES:
            return False
        if not (self._model_dir / "model.pth").exists() or not (self._model_dir / "config.json").exists():
            return False
        try:
            import TTS  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure_loaded(self):
        with self._lock:
            d_str = str(self._model_dir)
            if self._model is not None and self._loaded_dir == d_str:
                return self._model

            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts

            cfg = XttsConfig()
            cfg.load_json(str(self._model_dir / "config.json"))
            model = Xtts.init_from_config(cfg)
            model.load_checkpoint(cfg, checkpoint_dir=d_str, eval=True)
            try:
                import torch
                if torch.cuda.is_available():
                    model.cuda()
            except Exception:
                pass
            XTTSProvider._model = model
            XTTSProvider._loaded_dir = d_str
            return model

    def synthesize(
        self,
        text: str,
        lang_code: str,
        speaker_wav: str,
        out_path: Path,
    ) -> float:
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("ffmpeg required to encode XTTS output")

        base_lang = lang_code.split("-")[0].lower()
        if base_lang == "zh":
            base_lang = "zh-cn"

        model = self._ensure_loaded()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd_wav, wav_str = tempfile.mkstemp(prefix="xtts_", suffix=".wav")
        import os
        os.close(fd_wav)
        wav_path = Path(wav_str)
        tmp_mp3 = out_path.with_suffix(".mp3.part")

        try:
            with self._lock:
                if speaker_wav and Path(speaker_wav).exists():
                    gpt_cond, spk_emb = model.get_conditioning_latents(audio_path=[speaker_wav])
                else:
                    # Use built-in default speaker from speakers_xtts.pth if available
                    speakers_file = self._model_dir / "speakers_xtts.pth"
                    if speakers_file.exists() and hasattr(model, "speaker_manager") and model.speaker_manager:
                        first_spk = next(iter(model.speaker_manager.speakers.values()))
                        gpt_cond = first_spk["gpt_cond_latent"]
                        spk_emb = first_spk["speaker_embedding"]
                    else:
                        raise RuntimeError("XTTS-v2 requires a speaker reference WAV in Settings -> Voice")

                out = model.inference(cleaned, base_lang, gpt_cond, spk_emb)
                import soundfile as sf
                sf.write(str(wav_path), out["wav"], 24000)

            subprocess.check_call(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path), "-b:a", "64k", str(tmp_mp3)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            dur = measure_mp3_duration(tmp_mp3)
            if dur <= 0.0:
                raise RuntimeError("XTTS generated invalid MP3")
            tmp_mp3.replace(out_path)
            return dur
        finally:
            wav_path.unlink(missing_ok=True)
            tmp_mp3.unlink(missing_ok=True)


class AutoTTSProvider:
    """Uses native offline XTTS-v2 when installed & supported, falling back to Edge TTS."""

    def __init__(self, edge: EdgeTTSProvider, models_dir: Path) -> None:
        self.edge = edge
        self.xtts = XTTSProvider(models_dir)

    def synthesize_cached(
        self,
        cache: CacheManager,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        engine: str = "auto",
        lang_code: str = "bn",
        speaker_wav: str = "",
    ) -> tuple[Path, float]:
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")

        use_xtts = engine in ("auto", "xtts") and self.xtts.is_available(lang_code)
        if use_xtts:
            key = make_tts_key(cleaned, f"xtts:{lang_code}:{speaker_wav}", "+0%", "+0Hz", "+0%")
            cached = cache.get_tts_clip(key)
            if cached is not None:
                return cached
            out_path = cache.tts_clip_path(key)
            try:
                dur = self.xtts.synthesize(cleaned, lang_code, speaker_wav, out_path)
                cache.put_tts_clip(key, out_path, dur)
                return out_path, dur
            except Exception as exc:
                logger.warning("XTTS-v2 failed (%s); falling back to Edge TTS.", exc)

        return self.edge.synthesize_cached(cache, cleaned, voice, rate, pitch, volume)


def fallback_voices_list() -> list[VoiceInfo]:
    out: list[VoiceInfo] = []
    for entries in FALLBACK_VOICES.values():
        for short_name, friendly, locale, gender in entries:
            out.append(VoiceInfo(short_name, friendly, locale, gender))
    return out


def list_voices_cached(provider: TTSProvider, cache_dir: Path, force_refresh: bool = False) -> list[VoiceInfo]:
    """Return Edge TTS voices, cached for 7 days, falling back to FALLBACK_VOICES on error."""
    cache_file = cache_dir / "edge_voices.json"
    max_age_s = 7 * 24 * 3600

    if not force_refresh and cache_file.exists():
        try:
            age = time.time() - cache_file.stat().st_mtime
            if age < max_age_s:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(raw, list) and raw:
                    return [VoiceInfo(**item) for item in raw]
        except Exception:
            pass

    try:
        voices = provider.list_voices()
        if voices:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps([v.__dict__ for v in voices], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return voices
    except Exception as exc:
        logger.warning("Failed to fetch Edge TTS voice list (%s); using fallback.", exc)

    # Try stale cache before built-in fallback
    if cache_file.exists():
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                return [VoiceInfo(**item) for item in raw]
        except Exception:
            pass

    return fallback_voices_list()


def filter_voices_for_language(voices: list[VoiceInfo], lang_code: str) -> list[VoiceInfo]:
    """Filter voices matching `lang_code` locale prefixes."""
    prefixes: tuple[str, ...] = (f"{lang_code}-",)
    for code, _name, pref in SUPPORTED_LANGUAGES:
        if code == lang_code:
            prefixes = pref
            break
    matched = [v for v in voices if any(v.locale.startswith(p) for p in prefixes)]
    return matched


def pick_default_voice(
    lang_code: str,
    voice_by_language: dict[str, str],
    voices: list[VoiceInfo],
) -> str:
    """Pick remembered voice for `lang_code`, else first female voice of first matching locale."""
    remembered = voice_by_language.get(lang_code)
    if remembered:
        return remembered

    if lang_code == "bn":
        return "bn-BD-NabanitaNeural"

    matched = filter_voices_for_language(voices, lang_code)
    if not matched:
        matched = fallback_voices_list()

    females = [v for v in matched if v.gender.lower() == "female"]
    if females:
        return females[0].short_name
    return matched[0].short_name
