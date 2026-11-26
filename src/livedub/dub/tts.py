"""TTSProvider interface, EdgeTTSProvider with dedicated asyncio loop, voice list cache & fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from ..constants import FALLBACK_VOICES, MITHI_SUPPORTED_LANGUAGES, SUPPORTED_LANGUAGES
from ..utils.net import apply_ssl_env_for_windows
from .audio_extract import find_ffmpeg
from .cache import CacheManager, make_tts_key, measure_mp3_duration

logger = logging.getLogger(__name__)


class OfflineTTSUnavailableError(RuntimeError):
    """Raised when offline TTS (Mithi) is selected but cannot synthesize (unavailable or crashed).
    Catching this lets the caller decide whether to warn the user and fall back to Edge TTS."""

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


_MARKDOWN_NOISE_RE = re.compile(r"[*_`~]+")
_PAUSE_PUNCT_RE = re.compile(r"\s*[—–;]\s*")


def normalize_tts_text(text: str) -> str:
    """Strip emoji/music/markdown noise, turn dashes into spoken pauses, and collapse whitespace."""
    cleaned = _MUSIC_AND_SYMBOL_RE.sub(" ", text)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_NOISE_RE.sub("", cleaned)
    cleaned = _PAUSE_PUNCT_RE.sub(", ", cleaned)
    cleaned = re.sub(r"\s+([,?!।.])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not any(ch.isalnum() for ch in cleaned):
        return ""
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


class MithiProvider:
    """Offline Mithi v1 Flash TTS provider — 11 Indian languages including native Bengali.
    Downloads model from HuggingFace on first use and caches locally."""

    _lock = threading.Lock()
    _model: Any = None
    _loaded_dir: str = ""

    # Languages natively supported by Mithi v1 Flash
    SUPPORTED_LANGUAGES = MITHI_SUPPORTED_LANGUAGES

    # Default voice: charvi (female). Can be "satvik" (male).
    DEFAULT_VOICE = "charvi"

    def __init__(self, models_dir: Path) -> None:
        self._model_dir = Path(models_dir) / "mithi-v1-flash"
        self.patch_model_dir(self._model_dir)

    @staticmethod
    def get_optimal_threads() -> int:
        """Return optimal PyTorch CPU thread count.
        On hybrid P-core/E-core CPUs (e.g. Intel 12th-14th Gen) and high-core CPUs,
        oversubscribing threads across E-cores causes OpenMP barrier latency.
        The empirical sweet spot for PyTorch audio/transformer CPU inference is 4 to 6 threads."""
        count = os.cpu_count() or 4
        if count >= 8:
            return 6
        return max(1, min(count, 4))

    def _ensure_loaded(self):
        """Load and cache Mithi model in memory for ultra-fast in-process inference (~0.6s per sentence)."""
        with self._lock:
            d_str = str(self._model_dir)
            if MithiProvider._model is not None and MithiProvider._loaded_dir == d_str:
                return MithiProvider._model

            import sys
            import torch

            opt_threads = self.get_optimal_threads()
            torch.set_num_threads(opt_threads)

            if d_str not in sys.path:
                sys.path.insert(0, d_str)

            from mithi_tts import Mithi
            model = Mithi(d_str, device="cpu")
            MithiProvider._model = model
            MithiProvider._loaded_dir = d_str
            logger.info("Mithi v1 Flash loaded in-process with %d CPU threads", opt_threads)
            return model

    @classmethod
    def patch_model_dir(cls, model_dir: Path) -> None:
        """Fix upstream G2P result indexing bug in mithi_tts/frontend.py.
        In misaki<=0.7.4 or any environment where EspeakG2P returns a str,
        doing _g2p[...](...)[0] took only the first character of each word/phrase,
        causing all output to become tiny phonetic clicks ('put put')."""
        frontend_py = Path(model_dir) / "mithi_tts" / "frontend.py"
        if not frontend_py.exists():
            return
        try:
            content = frontend_py.read_text(encoding="utf-8")
            buggy_patterns = [
                'ps = _g2p["hi"](chunk)[0]',
                'words.append(_g2p["en"](run)[0])',
                'words.append(_g2p[lang](run)[0])',
            ]
            if any(p in content for p in buggy_patterns):
                logger.info("Patching Mithi frontend.py to fix G2P string indexing bug...")
                new_content = content
                if "def _unwrap_g2p_result" not in new_content:
                    helper = (
                        "def _unwrap_g2p_result(res):\n"
                        '    """Safely extract phoneme string from G2P result."""\n'
                        "    if isinstance(res, (tuple, list)):\n"
                        "        return res[0]\n"
                        "    return res\n\n\n"
                    )
                    new_content = new_content.replace("def _phonemize_hi(", helper + "def _phonemize_hi(")

                new_content = new_content.replace(
                    'ps = _g2p["hi"](chunk)[0]',
                    'ps = _unwrap_g2p_result(_g2p["hi"](chunk))',
                )
                new_content = new_content.replace(
                    'words.append(_g2p["en"](run)[0])',
                    'words.append(_unwrap_g2p_result(_g2p["en"](run)))',
                )
                new_content = new_content.replace(
                    'words.append(_g2p[lang](run)[0])',
                    'words.append(_unwrap_g2p_result(_g2p[lang](run)))',
                )
                if new_content != content:
                    frontend_py.write_text(new_content, encoding="utf-8")
                    logger.info("Successfully patched Mithi frontend.py")
        except Exception as exc:
            logger.warning("Could not auto-patch Mithi frontend.py: %s", exc)

    def is_available(self, lang_code: str) -> bool:
        """Return True if Mithi supports this language, model is downloaded, and torch is installed."""
        base_lang = lang_code.split("-")[0].lower()
        if base_lang not in self.SUPPORTED_LANGUAGES:
            return False
        return self._model_downloaded() and self._torch_available()

    def unavailable_reason(self, lang_code: str) -> str:
        """Return a human-readable explanation of why Mithi is unavailable, or '' if available."""
        base_lang = lang_code.split("-")[0].lower()
        if base_lang not in self.SUPPORTED_LANGUAGES:
            return (
                f"Language '{lang_code}' is not supported by Mithi v1 Flash.\n"
                f"Supported: {', '.join(sorted(self.SUPPORTED_LANGUAGES))}"
            )
        if not self._model_downloaded():
            return "Mithi v1 Flash model not downloaded. Download from Tools → Model Manager."
        if not self._torch_available():
            return (
                "PyTorch is not installed. Install it with:\n"
                "  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu"
            )
        return ""

    def _model_downloaded(self) -> bool:
        """Check that inference.py and mithi_tts package are present."""
        downloaded = (
            (self._model_dir / "inference.py").exists()
            and (self._model_dir / "mithi_tts" / "__init__.py").exists()
        )
        if downloaded:
            self.patch_model_dir(self._model_dir)
        return downloaded

    @staticmethod
    def _torch_available() -> bool:
        """Return True if torch is importable in the current venv."""
        try:
            import importlib.util
            return importlib.util.find_spec("torch") is not None
        except Exception:
            return False

    def synthesize(
        self,
        text: str,
        lang_code: str,
        voice: str,
        out_path: Path,
    ) -> float:
        """Synthesize `text` to `out_path` (MP3). Uses in-process cached model (~0.6s) with subprocess fallback."""
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("ffmpeg required to encode Mithi output")

        base_lang = lang_code.split("-")[0].lower()
        if base_lang not in self.SUPPORTED_LANGUAGES:
            raise OfflineTTSUnavailableError(
                f"Mithi v1 Flash does not support language '{lang_code}'."
            )

        inference_py = self._model_dir / "inference.py"
        if not inference_py.exists():
            raise OfflineTTSUnavailableError(
                "Mithi v1 Flash not downloaded. Download from Tools → Model Manager."
            )
        if not self._torch_available():
            raise OfflineTTSUnavailableError(
                "PyTorch not installed. Run:\n"
                "  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu"
            )

        mithi_voice = voice if voice in ("satvik", "charvi") else self.DEFAULT_VOICE
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = out_path.with_suffix(".mp3.part")

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        # 1. Fast in-process synthesis using cached model (avoids ~2.3s startup/model load overhead)
        try:
            model = self._ensure_loaded()
            with self._lock:
                audio = model.synthesize(cleaned, lang=base_lang, voice=mithi_voice)

            # Direct stream into ffmpeg pipe (eliminates disk WAV I/O)
            proc = subprocess.Popen(
                [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-f", "f32le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                    "-f", "mp3", "-b:a", "64k", "-y", str(tmp_mp3),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
            _, err = proc.communicate(input=audio.astype("float32").tobytes())
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg encoding failed: {err.decode('utf-8', 'replace')}")

            dur = measure_mp3_duration(tmp_mp3)
            if dur <= 0.0:
                raise RuntimeError("Mithi generated invalid MP3")
            if dur <= 0.25 and len(cleaned.strip()) > 1:
                raise OfflineTTSUnavailableError(
                    f"Mithi generated suspiciously short audio ({dur:.2f}s) for '{cleaned[:30]}'"
                )
            tmp_mp3.replace(out_path)
            return dur
        except OfflineTTSUnavailableError:
            raise
        except Exception as in_proc_exc:
            logger.warning("In-process Mithi synthesis failed (%s); falling back to subprocess.", in_proc_exc)

        # 2. Subprocess fallback
        import os
        import sys

        fd_wav, wav_str = tempfile.mkstemp(prefix="mithi_", suffix=".wav")
        os.close(fd_wav)
        wav_path = Path(wav_str)

        # Build a clean subprocess environment: venv python only, no Anaconda/Conda leakage
        venv_dir = Path(sys.executable).parent.parent  # .venv/
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in {
                "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_EXE", "CONDA_PYTHON_EXE",
                "CONDA_SHLVL", "_CONDA_SET_MAMBA_ROOT_PREFIX", "MAMBA_ROOT_PREFIX",
                "PYTHONPATH", "PYTHONHOME",  # will set our own below
            }
        }
        clean_env["PYTHONPATH"] = ""
        clean_env["VIRTUAL_ENV"] = str(venv_dir)
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        clean_parts = [str(venv_dir / "bin")] + [
            p for p in path_parts
            if "anaconda" not in p.lower() and "conda" not in p.lower()
            and "miniforge" not in p.lower() and "mambaforge" not in p.lower()
        ]
        clean_env["PATH"] = os.pathsep.join(dict.fromkeys(clean_parts))  # deduplicate

        try:
            with self._lock:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(inference_py),
                        "--lang", base_lang,
                        "--voice", mithi_voice,
                        "--text", cleaned,
                        "--out", str(wav_path),
                        "--device", "cpu",
                        "--threads", str(self.get_optimal_threads()),
                    ],
                    cwd=str(self._model_dir),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    creationflags=creationflags,
                )
                if result.returncode != 0:
                    err = (result.stderr or result.stdout or "").strip()
                    raise OfflineTTSUnavailableError(
                        f"Mithi synthesis failed (exit {result.returncode}): {err[:300]}"
                    )
                if not wav_path.exists() or wav_path.stat().st_size < 100:
                    raise OfflineTTSUnavailableError("Mithi produced an empty WAV file.")

            subprocess.check_call(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-y", "-i", str(wav_path), "-f", "mp3", "-b:a", "64k", str(tmp_mp3)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            dur = measure_mp3_duration(tmp_mp3)
            if dur <= 0.0:
                raise RuntimeError("Mithi generated invalid MP3")
            if dur <= 0.25 and len(cleaned.strip()) > 1:
                raise OfflineTTSUnavailableError(
                    f"Mithi generated suspiciously short audio ({dur:.2f}s) for '{cleaned[:30]}'"
                )
            tmp_mp3.replace(out_path)
            return dur
        finally:
            wav_path.unlink(missing_ok=True)
            tmp_mp3.unlink(missing_ok=True)

    def download(self, models_dir: Path | None = None) -> None:
        """Download/update Mithi v1 Flash model from HuggingFace Hub."""
        from huggingface_hub import snapshot_download
        target = models_dir or self._model_dir
        target.mkdir(parents=True, exist_ok=True)
        logger.info("Mithi v1 Flash: downloading from Oomni/mithi-v1-flash → %s", target)
        snapshot_download(
            repo_id="Oomni/mithi-v1-flash",
            local_dir=str(target),
            ignore_patterns=["*.md", "*.txt", ".gitattributes"],
        )
        self.patch_model_dir(target)
        logger.info("Mithi v1 Flash: download complete.")


class AutoTTSProvider:
    """Uses offline Mithi v1 Flash when available & language supported, falling back to Edge TTS."""

    def __init__(self, edge: EdgeTTSProvider, models_dir: Path) -> None:
        self.edge = edge
        self.mithi = MithiProvider(models_dir)
        self.last_engine_used: str = "edge"  # "mithi" or "edge"
        self._notified_offline_missing: bool = False  # notify once when offline TTS not ready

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
        mithi_voice: str = "charvi",
    ) -> tuple[Path, float]:
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")

        use_mithi = engine in ("auto", "mithi") and self.mithi.is_available(lang_code)
        if use_mithi:
            key = make_tts_key(cleaned, f"mithi:{lang_code}:{mithi_voice}", "+0%", "+0Hz", "+0%")
            cached = cache.get_tts_clip(key)
            if cached is not None:
                self.last_engine_used = "mithi"
                return cached
            out_path = cache.tts_clip_path(key)
            try:
                dur = self.mithi.synthesize(cleaned, lang_code, mithi_voice, out_path)
                cache.put_tts_clip(key, out_path, dur)
                self.last_engine_used = "mithi"
                return out_path, dur
            except Exception as exc:
                # Raise so pipeline can warn user and fall back to Edge TTS
                raise OfflineTTSUnavailableError(str(exc)) from exc
        elif engine == "mithi":
            # Explicitly chose Mithi but it's not ready
            reason = self.mithi.unavailable_reason(lang_code)
            raise OfflineTTSUnavailableError(
                reason or "Mithi v1 Flash is not available. Download the model from Tools → Model Manager."
            )
        elif engine == "auto":
            # auto mode + Mithi not available: notify user once
            reason = self.mithi.unavailable_reason(lang_code)
            if reason and not self._notified_offline_missing:
                self._notified_offline_missing = True
                raise OfflineTTSUnavailableError(
                    f"Mithi v1 Flash unavailable — using Edge TTS instead.\nReason: {reason}"
                )

        self.last_engine_used = "edge"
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
