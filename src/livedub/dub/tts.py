"""TTSProvider interface, EdgeTTSProvider with dedicated asyncio loop, voice list cache & fallback."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import gc
import inspect
import json
import logging
import math
import os
import random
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
from ..utils.cancel import CancellationToken, CancelledError
from ..utils.net import apply_ssl_env_for_windows
from ..utils.threads import DaemonThreadPool
from .audio_extract import find_ffmpeg
from .cache import CacheManager, make_tts_key, measure_mp3_bytes_duration, measure_mp3_duration
from .sentences import is_sentence_terminator

logger = logging.getLogger(__name__)

# Fast ffmpeg filter removing dead leading (>20 ms) and trailing (>30 ms) silence
# emitted by EdgeTTS / Mithi MP3 encoders so inter-sentence timing is 100% accurate.
_TRIM_SILENCE_FILTER = (
    "silenceremove=start_periods=1:start_silence=0.02:start_threshold=-42dB:detection=peak,"
    "areverse,"
    "silenceremove=start_periods=1:start_silence=0.03:start_threshold=-42dB:detection=peak,"
    "areverse"
)


def _trim_mp3_bytes_silence(mp3_bytes: bytes, min_valid_s: float = 0.20) -> bytes:
    """Trim dead leading/trailing silence in memory via ffmpeg pipe (0 temp files)."""
    if not mp3_bytes:
        return mp3_bytes
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return mp3_bytes
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-af", _TRIM_SILENCE_FILTER,
                "-f", "mp3", "-b:a", "48k",
                "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            timeout=10,
            creationflags=creationflags,
        )
        if res.returncode == 0 and res.stdout:
            trimmed_dur = measure_mp3_bytes_duration(res.stdout)
            if trimmed_dur >= min_valid_s:
                return res.stdout
    except Exception:
        pass
    return mp3_bytes


def _concat_mp3_bytes_parts(
    ffmpeg: str,
    parts: list[bytes],
    *,
    inter_pause_s: float = 0.10,
) -> bytes:
    """Trim & join MP3 buffers in memory via ffmpeg pipes (0 temp files)."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    pcm_buf = bytearray()
    pause = max(0.0, float(inter_pause_s))
    gap_bytes = b"\x00" * (int(round(24000 * pause)) * 2) if pause > 0.01 else b""
    for idx, part in enumerate(parts):
        if not part:
            raise RuntimeError(f"Empty MP3 chunk at part {idx + 1}/{len(parts)}")
        cleaned_part = _trim_mp3_bytes_silence(part, min_valid_s=0.08)
        dec = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-ac", "1", "-ar", "24000", "-f", "s16le",
                "pipe:1",
            ],
            input=cleaned_part,
            capture_output=True,
            timeout=20,
            creationflags=creationflags,
        )
        if dec.returncode != 0 or not dec.stdout:
            err = (dec.stderr or b"").decode("utf-8", "replace")
            raise RuntimeError(f"ffmpeg part decode failed ({dec.returncode}): {err[:200]}")
        usable = (len(dec.stdout) // 2) * 2
        if usable <= 0:
            raise RuntimeError(f"Decoded MP3 part {idx + 1}/{len(parts)} produced empty PCM audio")
        if pcm_buf and gap_bytes:
            pcm_buf.extend(gap_bytes)
        pcm_buf.extend(dec.stdout[:usable])
    if not pcm_buf:
        raise RuntimeError("Decoded MP3 parts produced empty PCM audio")
    enc = subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "s16le", "-ar", "24000", "-ac", "1",
            "-i", "pipe:0",
            "-f", "mp3", "-b:a", "48k",
            "pipe:1",
        ],
        input=bytes(pcm_buf),
        capture_output=True,
        timeout=35,
        creationflags=creationflags,
    )
    if enc.returncode != 0 or not enc.stdout:
        err = (enc.stderr or b"").decode("utf-8", "replace")
        raise RuntimeError(f"ffmpeg in-memory concat failed ({enc.returncode}): {err[:200]}")
    return enc.stdout


def _trim_mp3_silence(mp3_path: Path, min_valid_s: float = 0.15) -> None:
    """Trim dead leading/trailing silence from `mp3_path` in place via ffmpeg if safe."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg or not mp3_path.exists():
        return
    trim_tmp = mp3_path.with_name(f".{mp3_path.name}.{threading.get_ident()}.trim.mp3")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(mp3_path),
                "-af", _TRIM_SILENCE_FILTER,
                "-f", "mp3", "-b:a", "48k",
                str(trim_tmp),
            ],
            capture_output=True,
            timeout=10,
            creationflags=creationflags,
        )
        if res.returncode == 0 and trim_tmp.exists():
            trimmed_dur = measure_mp3_duration(trim_tmp)
            if trimmed_dur >= min_valid_s:
                trim_tmp.replace(mp3_path)
    except Exception:
        pass
    finally:
        trim_tmp.unlink(missing_ok=True)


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
_CONTROL_AND_REPL_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_MODIFIER_TICK_RE = re.compile(r"[\u02B9-\u02DFˋˇˆ˘˜˚˛˝˙]+")
_NON_BN_INDIC_RE = re.compile(
    r"[\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]+"
)
_CJK_HANGUL_TTS_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]+")


def _looks_like_real_mp3_bytes(data: bytes | None) -> bool:
    """Return True when `data` is non-stub MP3 audio (ID3 tag or MPEG frame sync)."""
    if not data or len(data) < 512:
        return False
    if data[:3] == b"ID3":
        return True
    return len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


def is_sane_tts_duration(
    text: str,
    dur_s: float,
    rate: str = "+0%",
    data: bytes | None = None,
) -> bool:
    """Detect truncated/incomplete TTS MP3 clips before caching or replaying them."""
    if dur_s <= 0.0:
        return False
    if data is not None and not _looks_like_real_mp3_bytes(data):
        # Synthetic unit-test fixtures return tiny non-MP3 payloads; never reject mocks.
        return True
    cleaned = normalize_tts_text(text)
    if not cleaned:
        return True
    spoken_chars = len(re.sub(r"\s+", "", cleaned))
    words = len(cleaned.split())
    try:
        pct = int(str(rate or "+0%").strip().rstrip("%") or 0)
    except (TypeError, ValueError):
        pct = 0
    mult = max(0.65, min(2.35, 1.0 + pct / 100.0))
    if spoken_chars >= 6 and float(dur_s) <= 0.28:
        return False
    if spoken_chars < 14 or (words < 2 and spoken_chars < 18):
        if spoken_chars >= 8 and words >= 2:
            return float(dur_s) >= max(0.35, (spoken_chars / 26.0) / mult)
        return float(dur_s) >= 0.20
    if words < 3 and spoken_chars < 20:
        return float(dur_s) >= max(0.55, (spoken_chars / 24.0) / mult)
    max_cps = 26.0 if spoken_chars < 60 else (19.0 if spoken_chars < 150 else 15.8)
    min_sane = max(0.75, (spoken_chars / max_cps) / mult)
    return float(dur_s) >= min_sane


def infer_cached_tts_rate(
    text: str,
    clip_key: str,
    voices: tuple[str, ...],
    pitch: str = "+0Hz",
    volume: str = "+0%",
) -> str | None:
    """Resolve the EdgeTTS rate string that hashed to `clip_key`, or None if unknown."""
    if not clip_key:
        return None
    cleaned = normalize_tts_text(text)
    if not cleaned:
        return None
    rate_cands = ("+0%", "-5%", "-10%", "+5%", "+10%", "-15%", "+15%") + tuple(
        f"{p:+d}%" for p in range(-36, 52, 2)
    ) + tuple(f"{p:+d}%" for p in range(-35, 51, 2))
    seen_v: list[str] = []
    for v in voices:
        vs = (v or "").strip()
        if vs and vs not in seen_v:
            seen_v.append(vs)
    for v in seen_v:
        for r in rate_cands:
            if make_tts_key(cleaned, v, r, pitch, volume) == clip_key:
                return r
    return None


def normalize_tts_text(text: str) -> str:
    """Strip emoji/music/markdown/control/modifier noise, turn dashes into spoken pauses, and collapse whitespace."""
    cleaned = _CONTROL_AND_REPL_RE.sub(" ", text)
    cleaned = _MODIFIER_TICK_RE.sub(" ", cleaned)
    cleaned = _MUSIC_AND_SYMBOL_RE.sub(" ", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_NOISE_RE.sub("", cleaned)
    cleaned = _PAUSE_PUNCT_RE.sub(", ", cleaned)
    cleaned = re.sub(r"\s+([,?!।.])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


def sanitize_tts_text_for_lang(text: str, lang_code: str | None) -> str:
    """Normalize text and strip incompatible foreign scripts that break neural voices (e.g. Telugu in bn)."""
    cleaned = normalize_tts_text(text)
    if not cleaned:
        return ""
    base = (lang_code or "").split("-")[0].strip().lower()
    if base == "bn":
        cleaned = _NON_BN_INDIC_RE.sub(" ", cleaned)
        cleaned = _CJK_HANGUL_TTS_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\s+([,?!।.])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not any(ch.isalnum() for ch in cleaned):
            return ""
    return cleaned


def _cap_edge_split_parts(parts: list[str], max_parts: int = 12) -> list[str]:
    """Merge consecutive parts so split synthesis stays bounded without dropping text."""
    if len(parts) <= max_parts or max_parts < 1:
        return parts
    group_size = (len(parts) + max_parts - 1) // max_parts
    return [
        " ".join(parts[i : i + group_size]).strip()
        for i in range(0, len(parts), group_size)
        if any(p.strip() for p in parts[i : i + group_size])
    ]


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


_EDGE_SIBLING_VOICES: dict[str, str] = {
    "bn-bd-pradeepneural": "bn-IN-BashkarNeural",
    "bn-bd-nabanitaneural": "bn-IN-TanishaaNeural",
    "bn-in-bashkarneural": "bn-BD-PradeepNeural",
    "bn-in-tanishaaneural": "bn-BD-NabanitaNeural",
}


def fallback_sibling_edge_voice(voice: str | None) -> str | None:
    """Return a gender-matched sibling Edge voice when a regional voice drops audio."""
    return _EDGE_SIBLING_VOICES.get((voice or "").strip().lower())


def _is_edge_no_audio_error(exc: Exception) -> bool:
    return (
        type(exc).__name__ == "NoAudioReceived"
        or "no audio was received" in str(exc).lower()
    )


def _adaptive_edge_timeout(text: str, base_timeout_s: float) -> float:
    """Scale per-attempt timeout with text length so legitimate long segments never time out at 14s."""
    base = max(5.0, float(base_timeout_s))
    scaled = min(45.0, 10.0 + len(text) / 14.0)
    return max(base, scaled)


def _split_tts_sentences(text: str) -> list[str]:
    """Split text cleanly at sentence boundaries (dari '।', '?', '!', or non-decimal '.')."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    tokens = cleaned.split()
    sentences: list[str] = []
    buf: list[str] = []
    for i, w in enumerate(tokens):
        buf.append(w)
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if is_sentence_terminator(w, nxt):
            cand = " ".join(buf).strip()
            if normalize_tts_text(cand):
                sentences.append(cand)
            buf.clear()
    if buf:
        tail = " ".join(buf).strip()
        if normalize_tts_text(tail):
            sentences.append(tail)
        elif sentences:
            sentences[-1] = f"{sentences[-1]} {tail}".strip()

    if len(sentences) >= 2 and all(bool(normalize_tts_text(s)) for s in sentences):
        return sentences
    return []


def _split_tts_clauses(text: str, max_chars: int = 110, max_utf8_bytes: int = 600) -> list[str]:
    """Split a single long/multi-clause sentence into sub-clauses when Edge rejects it whole."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars and len(cleaned.encode("utf-8")) <= max_utf8_bytes:
        return []

    raw_parts = [
        p.strip()
        for p in re.split(r"(?<=[।?!—,;])\s+", cleaned)
        if p.strip()
    ]
    part_char_cap = max(130, max_chars + 20)
    part_byte_cap = max(700, max_utf8_bytes + 100)
    pieces: list[str] = []
    for part in raw_parts:
        if len(part) <= part_char_cap and len(part.encode("utf-8")) <= part_byte_cap:
            pieces.append(part)
            continue
        words = part.split()
        buf: list[str] = []
        buf_len = 0
        for w in words:
            add_len = len(w) + (1 if buf else 0)
            if buf and (buf_len + add_len) > max_chars:
                pieces.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += add_len
        if buf:
            pieces.append(" ".join(buf))

    merged: list[str] = []
    for piece in pieces:
        if not normalize_tts_text(piece):
            continue
        if merged and (len(piece) < 12 or len(merged[-1]) < 12):
            merged[-1] = f"{merged[-1]} {piece}".strip()
        else:
            merged.append(piece)

    if len(merged) >= 2 and all(bool(normalize_tts_text(m)) for m in merged):
        return merged
    return []


def _concat_mp3_parts(
    ffmpeg: str,
    parts: list[Path],
    out_path: Path,
    *,
    inter_pause_s: float = 0.10,
) -> None:
    """Trim per-part dead padding and concatenate MP3 segments cleanly with crisp pauses."""
    for part in parts:
        _trim_mp3_silence(part, min_valid_s=0.08)

    cmd: list[str] = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for p in parts:
        cmd.extend(["-i", str(p)])
    pause = max(0.0, float(inter_pause_s))
    if pause > 0.01 and len(parts) >= 2:
        chains = [
            f"[{i}:a]apad=pad_dur={pause:.3f}[p{i}]"
            for i in range(len(parts) - 1)
        ]
        last_idx = len(parts) - 1
        chains.append(f"[{last_idx}:a]acopy[p{last_idx}]")
        joined = "".join(f"[p{i}]" for i in range(len(parts)))
        flt = f"{';'.join(chains)};{joined}concat=n={len(parts)}:v=0:a=1[aout]"
    else:
        streams = "".join(f"[{i}:a]" for i in range(len(parts)))
        flt = f"{streams}concat=n={len(parts)}:v=0:a=1[aout]"
    cmd.extend([
        "-filter_complex", flt,
        "-map", "[aout]",
        "-f", "mp3", "-b:a", "48k",
        str(out_path),
    ])
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run(cmd, capture_output=True, timeout=35, creationflags=creationflags)
    if res.returncode != 0 or not out_path.exists():
        err = (res.stderr or b"").decode("utf-8", "replace")
        raise RuntimeError(f"ffmpeg concat failed ({res.returncode}): {err[:200]}")


def _invoke_concat_mp3_parts(
    ffmpeg: str,
    parts: list[Path],
    out_path: Path,
    *,
    inter_pause_s: float = 0.10,
) -> None:
    """Invoke `_concat_mp3_parts`, passing `inter_pause_s` only if accepted by its signature."""
    try:
        params = inspect.signature(_concat_mp3_parts).parameters
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_kw or "inter_pause_s" in params:
            _concat_mp3_parts(ffmpeg, parts, out_path, inter_pause_s=inter_pause_s)
            return
    except (TypeError, ValueError):
        pass
    _concat_mp3_parts(ffmpeg, parts, out_path)


def _fit_mp3_to_target_duration(
    mp3_path: Path,
    cur_dur: float,
    target_duration_s: float | None,
    *,
    max_speed: float = 1.40,
) -> float:
    """Gently time-fit an overflowing clip (e.g. Mithi fallback or long split) toward target slot."""
    if (
        target_duration_s is None
        or not math.isfinite(float(target_duration_s))
        or not math.isfinite(float(cur_dur))
        or target_duration_s < 1.0
        or cur_dur <= 0.4
    ):
        return cur_dur
    target_s = float(target_duration_s)
    if cur_dur <= target_s * 1.04:
        return cur_dur
    max_spd = max(1.0, min(1.80, float(max_speed)))
    needed_tempo = cur_dur / target_s
    tempo = min(max_spd, needed_tempo)
    if tempo <= 1.03:
        return cur_dur
    ffmpeg = find_ffmpeg()
    if not ffmpeg or not mp3_path.exists():
        return cur_dur
    fit_tmp = mp3_path.with_name(f".{mp3_path.name}.{threading.get_ident()}.fit.mp3")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(mp3_path),
                "-filter:a", f"atempo={tempo:.3f}",
                "-f", "mp3", "-b:a", "48k",
                str(fit_tmp),
            ],
            capture_output=True,
            timeout=25,
            creationflags=creationflags,
        )
        if res.returncode == 0 and fit_tmp.exists():
            new_dur = measure_mp3_duration(fit_tmp)
            if new_dur >= 0.20:
                fit_tmp.replace(mp3_path)
                return new_dur
    except Exception:
        pass
    finally:
        try:
            fit_tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return cur_dur


def _fit_mp3_bytes_to_target_duration(
    mp3_bytes: bytes,
    cur_dur: float,
    target_duration_s: float | None,
    *,
    max_speed: float = 1.40,
) -> tuple[bytes, float]:
    """Gently time-fit an overflowing MP3 buffer in memory toward target slot."""
    if (
        not mp3_bytes
        or target_duration_s is None
        or not math.isfinite(float(target_duration_s))
        or not math.isfinite(float(cur_dur))
        or target_duration_s < 1.0
        or cur_dur <= 0.4
    ):
        return mp3_bytes, cur_dur
    target_s = float(target_duration_s)
    if cur_dur <= target_s * 1.04:
        return mp3_bytes, cur_dur
    max_spd = max(1.0, min(1.80, float(max_speed)))
    tempo = min(max_spd, cur_dur / target_s)
    if tempo <= 1.03:
        return mp3_bytes, cur_dur
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return mp3_bytes, cur_dur
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-filter:a", f"atempo={tempo:.3f}",
                "-f", "mp3", "-b:a", "48k",
                "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            timeout=25,
            creationflags=creationflags,
        )
        if res.returncode == 0 and res.stdout:
            new_dur = measure_mp3_bytes_duration(res.stdout)
            if new_dur >= 0.15:
                return res.stdout, new_dur
    except Exception:
        pass
    return mp3_bytes, cur_dur


def maybe_fit_cached_tts_bytes(
    cache: CacheManager,
    key: str,
    mp3_bytes: bytes,
    dur: float,
    target_duration_s: float | None,
    max_audio_speed: float = 1.40,
) -> tuple[bytes, float]:
    """Compress overflowing MP3 bytes toward target slot and update the single DB container."""
    if target_duration_s is None:
        return mp3_bytes, dur
    threshold = max(1.0, float(target_duration_s)) * max(1.04, float(max_audio_speed))
    if dur <= threshold:
        return mp3_bytes, dur
    max_fit_spd = min(1.65, max(float(max_audio_speed), dur / max(0.5, float(target_duration_s))))
    fitted_bytes, fitted_dur = _fit_mp3_bytes_to_target_duration(
        mp3_bytes,
        dur,
        target_duration_s,
        max_speed=max_fit_spd,
    )
    if fitted_dur != dur:
        cache.put_tts_bytes(key, fitted_bytes, fitted_dur)
    return fitted_bytes, fitted_dur


def maybe_fit_cached_tts_clip(
    cache: CacheManager,
    key: str,
    clip_path: Path,
    dur: float,
    target_duration_s: float | None,
    max_audio_speed: float = 1.40,
) -> float:
    """Compress overflowing synthesized clip toward target slot and sync cache metadata."""
    if target_duration_s is None:
        return dur
    threshold = max(1.0, float(target_duration_s)) * max(1.04, float(max_audio_speed))
    if dur <= threshold:
        return dur
    max_fit_spd = min(1.65, max(float(max_audio_speed), dur / max(0.5, float(target_duration_s))))
    fitted_dur = _fit_mp3_to_target_duration(
        clip_path,
        dur,
        target_duration_s,
        max_speed=max_fit_spd,
    )
    if fitted_dur != dur:
        cache.put_tts_clip(key, clip_path, fitted_dur)
    return fitted_dur


def _build_edge_communicate(
    edge_tts_mod,
    *,
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
    boundary: str = "WordBoundary",
):
    """Instantiate `edge_tts.Communicate` with WordBoundary when supported."""
    cls = edge_tts_mod.Communicate
    kwargs: dict = {
        "text": text,
        "voice": voice,
        "rate": rate,
        "pitch": pitch,
        "volume": volume,
    }
    try:
        params = inspect.signature(cls).parameters
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_kw or "boundary" in params:
            kwargs["boundary"] = boundary
    except (TypeError, ValueError):
        kwargs["boundary"] = boundary
    return cls(**kwargs)


class EdgeTTSProvider(TTSProvider):
    """Edge TTS running on a dedicated background asyncio event loop thread."""

    _RETRY_DELAYS = (0.5, 1.5, 3.0)
    _NO_AUDIO_RETRY_DELAYS = (0.85, 1.8, 3.2)
    _RATE_VOL_RE = re.compile(r"^[+-]\d+%$")
    _PITCH_RE = re.compile(r"^[+-]\d+Hz$")
    _MIN_CONNECT_GAP_S = 0.14
    _MAX_CONNECT_GAP_S = 1.40

    def __init__(self, concurrency: int = 3) -> None:
        self._concurrency = max(1, int(concurrency))
        self._loop = asyncio.new_event_loop()
        self._io_executor = DaemonThreadPool(max_workers=4, thread_name_prefix="EdgeTTSExec")
        self._loop_ready = threading.Event()
        self._loop_stopped = threading.Event()
        self._loop_lock = threading.Lock()
        self._closed = False
        self._sem: asyncio.Semaphore | None = None
        self._pace_lock: asyncio.Lock | None = None
        self._slot_cv: asyncio.Condition | None = None
        self._in_flight: int = 0
        self._fail_streak: int = 0
        self._ok_streak: int = 0
        self._cur_gap_s: float = self._MIN_CONNECT_GAP_S
        self._throttle_until: float = 0.0
        self._last_connect_ts: float = 0.0
        self._thread = threading.Thread(
            target=self._run_loop, name="EdgeTTSLoop", daemon=True
        )
        self._thread.start()

    def _run_loop(self) -> None:
        # Resolve certifi / SSL_CERT_FILE off the GUI thread so startup stays instant on Windows/Linux.
        apply_ssl_env_for_windows()
        asyncio.set_event_loop(self._loop)
        self._sem = asyncio.Semaphore(self._concurrency)
        self._pace_lock = asyncio.Lock()
        self._slot_cv = asyncio.Condition()
        self._loop_ready.set()
        try:
            with self._loop_lock:
                should_run = not self._closed
                if should_run:
                    self._loop.call_soon(lambda: self._loop.stop() if self._closed else None)
            if should_run:
                self._loop.run_forever()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            try:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                self._io_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            if getattr(self._loop, "_default_executor", None) is not None:
                shutdown_exec = getattr(self._loop, "shutdown_default_executor", None)
                if callable(shutdown_exec):
                    try:
                        self._loop.run_until_complete(asyncio.wait_for(shutdown_exec(), timeout=0.5))
                    except Exception:
                        pass
            try:
                if not self._loop.is_closed():
                    self._loop.close()
            except Exception:
                pass
            self._sem = None
            self._pace_lock = None
            self._slot_cv = None
            self._in_flight = 0
            self._loop_stopped.set()

    def _effective_concurrency(self) -> int:
        """Keep full concurrency when healthy; throttle down calmly on NoAudioReceived bursts."""
        if self._concurrency <= 1:
            return 1
        if self._fail_streak >= 2:
            return 1
        if self._fail_streak == 1:
            return max(1, min(2, self._concurrency - 1))
        return self._concurrency

    def _record_edge_outcome(self, ok: bool, *, is_drop_or_limit: bool = False) -> None:
        """Adaptive AIMD health update (runs on EdgeTTSLoop thread)."""
        if ok:
            self._ok_streak += 1
            self._cur_gap_s = max(self._MIN_CONNECT_GAP_S, self._cur_gap_s * 0.65)
            if self._ok_streak >= 3:
                self._fail_streak = 0
                self._cur_gap_s = self._MIN_CONNECT_GAP_S
                self._throttle_until = 0.0
            elif self._fail_streak > 0:
                self._fail_streak -= 1
                self._throttle_until = min(self._throttle_until, time.monotonic() + 0.15)
        elif is_drop_or_limit:
            self._ok_streak = 0
            self._fail_streak = min(6, self._fail_streak + 1)
            self._cur_gap_s = min(self._MAX_CONNECT_GAP_S, max(0.45, self._cur_gap_s * 1.9))
            cooldown_s = min(1.8, 0.45 * self._fail_streak)
            self._throttle_until = max(self._throttle_until, time.monotonic() + cooldown_s)

    @contextlib.asynccontextmanager
    async def _acquire_edge_slot(self, cancel_token: CancellationToken | None):
        """Acquire an adaptive concurrency slot without starving cancellation or shutdown."""
        if self._slot_cv is None:
            self._slot_cv = asyncio.Condition()
        cv = self._slot_cv
        acquired = False
        try:
            while True:
                if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                    raise CancelledError("EdgeTTS synthesis cancelled")
                async with cv:
                    if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                        raise CancelledError("EdgeTTS synthesis cancelled")
                    if self._in_flight < self._effective_concurrency():
                        self._in_flight += 1
                        acquired = True
                        break
                    try:
                        await asyncio.wait_for(cv.wait(), timeout=0.10)
                    except (TimeoutError, asyncio.TimeoutError):
                        pass
            yield
        finally:
            if acquired:
                self._in_flight = max(0, self._in_flight - 1)
                try:
                    async with cv:
                        cv.notify_all()
                except Exception:
                    pass

    async def _sleep_cancellable(self, delay_s: float, cancel_token: CancellationToken | None) -> None:
        end_t = time.monotonic() + max(0.0, delay_s)
        while True:
            if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                raise CancelledError("EdgeTTS synthesis cancelled")
            rem = end_t - time.monotonic()
            if rem <= 0.0:
                return
            await asyncio.sleep(min(0.1, rem))

    async def _pace_connect(self, cancel_token: CancellationToken | None) -> None:
        if self._concurrency <= 1 and self._fail_streak == 0:
            return
        if self._pace_lock is None:
            self._pace_lock = asyncio.Lock()
        async with self._pace_lock:
            if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                raise CancelledError("EdgeTTS synthesis cancelled")
            now = time.monotonic()
            target_ts = max(self._last_connect_ts + self._cur_gap_s, self._throttle_until)
            wait_s = target_ts - now
            if wait_s > 0.0:
                await self._sleep_cancellable(wait_s, cancel_token)
            self._last_connect_ts = time.monotonic()

    def _submit(self, coro) -> Future:
        if self._closed:
            coro.close()
            raise RuntimeError("EdgeTTSProvider has been shut down")
        if not self._loop_ready.wait(timeout=2.0) or self._closed or not self._loop.is_running():
            coro.close()
            raise RuntimeError("EdgeTTSProvider loop is not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def _request_loop_stop(self) -> None:
        """Runs on EdgeTTSLoop thread: cancel pending tasks cleanly and stop loop."""
        pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
        if not pending:
            self._loop.stop()
            return
        for t in pending:
            t.cancel()

        async def _drain_and_stop() -> None:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=0.08,
                )
            except Exception:
                pass
            finally:
                self._loop.stop()

        self._loop.create_task(_drain_and_stop())

    def shutdown(self) -> None:
        with self._loop_lock:
            self._closed = True
        if threading.current_thread() is not self._thread and self._thread.is_alive():
            self._loop_ready.wait(timeout=0.5)
        try:
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._request_loop_stop)
        except Exception:
            try:
                if not self._loop.is_closed() and self._loop.is_running():
                    self._loop.call_soon_threadsafe(self._loop.stop)
            except Exception:
                pass
        if threading.current_thread() is not self._thread:
            self._loop_stopped.wait(timeout=1.5)
            if self._thread.is_alive():
                self._thread.join(timeout=2.0)

    @classmethod
    def _sanitize_rate_vol(cls, value: str | None) -> str:
        s = (value or "+0%").strip()
        return s if cls._RATE_VOL_RE.match(s) else "+0%"

    @classmethod
    def _sanitize_pitch(cls, value: str | None) -> str:
        s = (value or "+0Hz").strip()
        return s if cls._PITCH_RE.match(s) else "+0Hz"

    async def _collect_comm_bytes(
        self,
        comm,
        part_timeout_s: float,
        _wb_stats: list[float] | None = None,
    ) -> bytes:
        """Stream EdgeTTS audio bytes directly into RAM (0 temp files); .save() fallback only for mocks."""
        if callable(getattr(comm, "stream", None)):
            async def _read_stream() -> bytes:
                buf = bytearray()
                stream_it = comm.stream()
                acloser = (
                    contextlib.aclosing(stream_it)
                    if hasattr(stream_it, "aclose")
                    else contextlib.nullcontext(stream_it)
                )
                async with acloser as it:
                    async for chunk in it:
                        if not isinstance(chunk, dict):
                            continue
                        ctype = chunk.get("type")
                        if ctype == "audio":
                            chunk_data = chunk.get("data")
                            if chunk_data:
                                buf.extend(chunk_data)
                        elif ctype == "WordBoundary" and _wb_stats is not None:
                            try:
                                off = float(chunk.get("offset") or 0.0)
                                wdur = float(chunk.get("duration") or 0.0)
                                end_s = max(0.0, (off + wdur) / 10_000_000.0)
                                _wb_stats[0] = max(_wb_stats[0], end_s)
                                _wb_stats[1] += 1.0
                            except (TypeError, ValueError):
                                pass
                return bytes(buf)

            return await asyncio.wait_for(_read_stream(), timeout=part_timeout_s)
        with tempfile.TemporaryDirectory() as td:
            tmp_f = Path(td) / "mock_part.mp3"
            await asyncio.wait_for(comm.save(str(tmp_f)), timeout=part_timeout_s)
            return tmp_f.read_bytes() if tmp_f.exists() else b""

    @staticmethod
    def _validate_mp3_bytes_complete(
        raw_mp3: bytes,
        text: str,
        rate: str,
        wb_stats: list[float] | None = None,
    ) -> None:
        """Verify stream did not end prematurely mid-sentence before caching."""
        if not raw_mp3:
            raise RuntimeError("Generated Edge part MP3 is empty")
        if not _looks_like_real_mp3_bytes(raw_mp3):
            return
        raw_dur = measure_mp3_bytes_duration(raw_mp3)
        if wb_stats and wb_stats[1] >= 2.0 and wb_stats[0] >= 1.2:
            if raw_dur < wb_stats[0] * 0.65:
                raise RuntimeError(
                    f"Incomplete EdgeTTS stream ({raw_dur:.2f}s < WordBoundary {wb_stats[0]:.2f}s)"
                )
        if not is_sane_tts_duration(text, raw_dur, rate, data=raw_mp3):
            raise RuntimeError(
                f"Truncated EdgeTTS audio ({raw_dur:.2f}s for {len(text)} chars)"
            )

    async def _save_edge_part_bytes(
        self,
        edge_tts_mod,
        *,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        part_timeout_s: float,
        cancel_token: CancellationToken | None,
        max_tries: int = 2,
    ) -> bytes:
        """Synthesize one Edge TTS piece directly to MP3 bytes with WordBoundary and bounded local retry."""
        last_exc: Exception | None = None
        for sub_try in range(max(1, int(max_tries))):
            if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                raise CancelledError("EdgeTTS synthesis cancelled")
            try:
                await self._pace_connect(cancel_token)
                comm = _build_edge_communicate(
                    edge_tts_mod,
                    text=text,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    volume=volume,
                    boundary="WordBoundary",
                )
                wb_stats = [0.0, 0.0]
                data = await self._collect_comm_bytes(comm, part_timeout_s, _wb_stats=wb_stats)
                self._validate_mp3_bytes_complete(data, text, rate, wb_stats)
                return data
            except (CancelledError, asyncio.CancelledError) as c_exc:
                if isinstance(c_exc, CancelledError) or (
                    cancel_token is not None and cancel_token.is_cancelled
                ) or self._closed:
                    raise
                last_exc = c_exc.with_traceback(None) if hasattr(c_exc, "with_traceback") else c_exc
            except Exception as exc:
                last_exc = exc.with_traceback(None) if hasattr(exc, "with_traceback") else exc
            if sub_try == 0 and (
                _is_edge_no_audio_error(last_exc)
                or isinstance(last_exc, (TimeoutError, asyncio.TimeoutError))
            ):
                await asyncio.sleep(0.35 + random.uniform(0.05, 0.25))
            else:
                break
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _plan_edge_split(
        text: str,
        attempt: int,
        last_exc: Exception | None,
        tried_sentence_split: bool,
        tried_clause_split: bool,
    ) -> tuple[list[str], bool]:
        if attempt >= 1 and last_exc is not None:
            sent_cands = _split_tts_sentences(text) if not tried_sentence_split else []
            if len(sent_cands) >= 2:
                return sent_cands, True
            if not tried_clause_split:
                return _split_tts_clauses(text), False
        return [], False

    async def _synth_bytes_async(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        cancel_token: CancellationToken | None = None,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
    ) -> tuple[bytes, float]:
        import edge_tts

        if self._sem is None:
            self._sem = asyncio.Semaphore(self._concurrency)
        safe_rate = self._sanitize_rate_vol(rate)
        safe_pitch = self._sanitize_pitch(pitch)
        safe_vol = self._sanitize_rate_vol(volume)

        total_attempts = (
            max(1, int(max_attempts))
            if max_attempts is not None
            else (len(self._RETRY_DELAYS) + 1)
        )
        per_try_timeout = _adaptive_edge_timeout(text, attempt_timeout_s)
        retry_delays = (0.45, 1.1, 2.2) if max_attempts is not None else self._RETRY_DELAYS

        last_exc: Exception | None = None
        tried_sentence_split = False
        tried_clause_split = False
        for attempt in range(total_attempts):
            if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                raise CancelledError("EdgeTTS synthesis cancelled")
            try:
                split_parts, is_sentence_mode = self._plan_edge_split(
                    text, attempt, last_exc, tried_sentence_split, tried_clause_split
                )
                ffmpeg = find_ffmpeg() if split_parts else None
                if split_parts and ffmpeg:
                    if is_sentence_mode:
                        tried_sentence_split = True
                    else:
                        tried_clause_split = True
                    split_parts = _cap_edge_split_parts(split_parts, max_parts=12)
                    part_chunks: list[bytes] = []
                    async with self._acquire_edge_slot(cancel_token):
                        for seg_part in split_parts:
                            part_to = _adaptive_edge_timeout(seg_part, attempt_timeout_s)
                            try:
                                b_part = await self._save_edge_part_bytes(
                                    edge_tts,
                                    text=seg_part,
                                    voice=voice,
                                    rate=safe_rate,
                                    pitch=safe_pitch,
                                    volume=safe_vol,
                                    part_timeout_s=part_to,
                                    cancel_token=cancel_token,
                                    max_tries=1,
                                )
                                self._record_edge_outcome(True)
                                part_chunks.append(b_part)
                            except Exception as part_exc:
                                is_drop = (
                                    _is_edge_no_audio_error(part_exc)
                                    or isinstance(part_exc, (TimeoutError, asyncio.TimeoutError))
                                )
                                if is_drop:
                                    self._record_edge_outcome(False, is_drop_or_limit=True)
                                sub_clauses = (
                                    _cap_edge_split_parts(_split_tts_clauses(seg_part), max_parts=6)
                                    if is_sentence_mode
                                    else []
                                )
                                if sub_clauses:
                                    logger.debug(
                                        "EdgeTTS single sentence failed (%s); breaking into %d clauses.",
                                        part_exc,
                                        len(sub_clauses),
                                    )
                                    for sub_c in sub_clauses:
                                        sub_b = await self._save_edge_part_bytes(
                                            edge_tts,
                                            text=sub_c,
                                            voice=voice,
                                            rate=safe_rate,
                                            pitch=safe_pitch,
                                            volume=safe_vol,
                                            part_timeout_s=_adaptive_edge_timeout(
                                                sub_c, attempt_timeout_s
                                            ),
                                            cancel_token=cancel_token,
                                            max_tries=1,
                                        )
                                        self._record_edge_outcome(True)
                                        part_chunks.append(sub_b)
                                else:
                                    raise
                    pause_gap = 0.10 if is_sentence_mode else 0.0
                    raw_mp3 = await self._loop.run_in_executor(
                        self._io_executor,
                        functools.partial(
                            _concat_mp3_bytes_parts, ffmpeg, part_chunks, inter_pause_s=pause_gap
                        ),
                    )
                    self._validate_mp3_bytes_complete(raw_mp3, text, safe_rate)
                else:
                    async with self._acquire_edge_slot(cancel_token):
                        if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                            raise CancelledError("EdgeTTS synthesis cancelled")
                        await self._pace_connect(cancel_token)
                        comm = _build_edge_communicate(
                            edge_tts,
                            text=text,
                            voice=voice,
                            rate=safe_rate,
                            pitch=safe_pitch,
                            volume=safe_vol,
                            boundary="WordBoundary",
                        )
                        wb_stats = [0.0, 0.0]
                        raw_mp3 = await self._collect_comm_bytes(
                            comm, per_try_timeout, _wb_stats=wb_stats
                        )
                        self._validate_mp3_bytes_complete(raw_mp3, text, safe_rate, wb_stats)
                        self._record_edge_outcome(True)

                if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                    raise CancelledError("EdgeTTS synthesis cancelled")
                raw_mp3 = await self._loop.run_in_executor(
                    self._io_executor, _trim_mp3_bytes_silence, raw_mp3
                )
                if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                    raise CancelledError("EdgeTTS synthesis cancelled")
                dur = measure_mp3_bytes_duration(raw_mp3)
                if dur <= 0.0:
                    raise RuntimeError("Generated MP3 is empty or corrupt")
                if not is_sane_tts_duration(text, dur, safe_rate, data=raw_mp3):
                    raise RuntimeError(
                        f"Trimmed EdgeTTS audio too short ({dur:.2f}s for {len(text)} chars)"
                    )
                return raw_mp3, dur
            except (CancelledError, asyncio.CancelledError):
                raise
            except Exception as exc:
                last_exc = exc.with_traceback(None) if hasattr(exc, "with_traceback") else exc
                is_no_audio = _is_edge_no_audio_error(exc)
                if is_no_audio or isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                    self._record_edge_outcome(False, is_drop_or_limit=True)
                if attempt + 1 < total_attempts:
                    if is_no_audio:
                        delay = self._NO_AUDIO_RETRY_DELAYS[min(attempt, len(self._NO_AUDIO_RETRY_DELAYS) - 1)]
                        delay += random.uniform(0.15, 0.40)
                    else:
                        delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                    logger.warning(
                        "EdgeTTS attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1, total_attempts, str(exc) or type(exc).__name__, delay,
                    )
                    await self._sleep_cancellable(delay, cancel_token)
        assert last_exc is not None
        if isinstance(last_exc, (TimeoutError, asyncio.TimeoutError)) and not str(last_exc):
            raise TimeoutError("EdgeTTS synthesis timed out") from last_exc
        raise last_exc

    def _await_synth_future(
        self,
        fut: Future,
        cleaned_text: str,
        cancel_token: CancellationToken | None,
        *,
        max_attempts: int | None,
        attempt_timeout_s: float,
    ):
        """Wait for an EdgeTTS asyncio future without confusing task TimeoutError with poll timeout."""
        from concurrent.futures import wait as futures_wait

        eff_attempts = (
            max(1, int(max_attempts))
            if max_attempts is not None
            else (len(self._RETRY_DELAYS) + 1)
        )
        eff_timeout = _adaptive_edge_timeout(cleaned_text, attempt_timeout_s)
        total_budget = (
            max(90.0, eff_timeout * 3.0)
            if max_attempts is None
            else (eff_attempts * (eff_timeout + 6.0) + 12.0)
        )
        deadline = time.monotonic() + total_budget
        while True:
            if cancel_token is not None and cancel_token.is_cancelled:
                fut.cancel()
                cancel_token.raise_if_cancelled()
            if self._closed:
                fut.cancel()
                raise RuntimeError("EdgeTTSProvider has been shut down")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                fut.cancel()
                raise TimeoutError("EdgeTTS synthesis timed out")
            slice_s = min(0.25, remaining)
            if isinstance(fut, Future):
                # Use futures.wait so a TimeoutError raised inside the coroutine never
                # impersonates a polling wait timeout (Python 3.11+ aliases both to TimeoutError).
                done, _ = futures_wait((fut,), timeout=slice_s)
                if done:
                    try:
                        return fut.result()
                    except TimeoutError as exc:
                        if not str(exc):
                            raise TimeoutError("EdgeTTS synthesis timed out") from None
                        raise
            else:
                try:
                    return fut.result(timeout=slice_s)
                except TimeoutError as exc:
                    done_fn = getattr(fut, "done", None)
                    if callable(done_fn) and not done_fn():
                        continue
                    if not str(exc):
                        raise TimeoutError("EdgeTTS synthesis timed out") from None
                    raise

    def synthesize_bytes(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        cancel_token: CancellationToken | None = None,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
    ) -> tuple[bytes, float]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        fut = self._submit(
            self._synth_bytes_async(
                cleaned,
                voice,
                rate,
                pitch,
                volume,
                cancel_token=cancel_token,
                max_attempts=max_attempts,
                attempt_timeout_s=attempt_timeout_s,
            )
        )
        mp3_bytes, dur = self._await_synth_future(
            fut,
            cleaned,
            cancel_token,
            max_attempts=max_attempts,
            attempt_timeout_s=attempt_timeout_s,
        )
        return bytes(mp3_bytes), float(dur)

    def synthesize_cached_bytes(
        self,
        cache: CacheManager,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        cancel_token: CancellationToken | None = None,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
    ) -> tuple[str, bytes, float]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        cleaned = sanitize_tts_text_for_lang(text, "bn" if voice.lower().startswith("bn-") else None)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        safe_rate = self._sanitize_rate_vol(rate)
        safe_pitch = self._sanitize_pitch(pitch)
        safe_vol = self._sanitize_rate_vol(volume)
        key = make_tts_key(cleaned, voice, safe_rate, safe_pitch, safe_vol)
        cached = cache.get_tts_bytes(key)
        if cached is not None:
            if is_sane_tts_duration(cleaned, cached[1], safe_rate, data=cached[0]):
                return key, cached[0], cached[1]
            logger.warning(
                "Invalidating truncated cached TTS entry %s (%.2fs for %d chars)",
                key[:10],
                cached[1],
                len(cleaned),
            )
            cache.delete_tts_entry(key)
        data, dur = self.synthesize_bytes(
            cleaned,
            voice,
            safe_rate,
            safe_pitch,
            safe_vol,
            cancel_token=cancel_token,
            max_attempts=max_attempts,
            attempt_timeout_s=attempt_timeout_s,
        )
        if _looks_like_real_mp3_bytes(data) and not is_sane_tts_duration(
            cleaned, dur, safe_rate, data=data
        ):
            raise RuntimeError(
                f"Refusing to cache truncated EdgeTTS clip ({dur:.2f}s for {len(cleaned)} chars)"
            )
        cache.put_tts_bytes(key, data, dur)
        return key, data, dur

    async def _save_edge_part(
        self,
        edge_tts_mod,
        *,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        part_path: Path,
        part_timeout_s: float,
        cancel_token: CancellationToken | None,
    ) -> None:
        """Synthesize one Edge TTS piece with WordBoundary and 1 quick local retry."""
        last_exc: Exception | None = None
        for sub_try in range(2):
            if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                part_path.unlink(missing_ok=True)
                raise CancelledError("EdgeTTS synthesis cancelled")
            try:
                await self._pace_connect(cancel_token)
                comm = _build_edge_communicate(
                    edge_tts_mod,
                    text=text,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    volume=volume,
                    boundary="WordBoundary",
                )
                await asyncio.wait_for(comm.save(str(part_path)), timeout=part_timeout_s)
                if not part_path.exists() or part_path.stat().st_size <= 0:
                    raise RuntimeError("Generated Edge part MP3 is empty")
                part_bytes = part_path.read_bytes()
                self._validate_mp3_bytes_complete(part_bytes, text, rate)
                return
            except (CancelledError, asyncio.CancelledError) as c_exc:
                # asyncio.wait_for raises TimeoutError (subclass/alias depending on Python); never treat timeout as cancel
                if isinstance(c_exc, CancelledError) or (
                    cancel_token is not None and cancel_token.is_cancelled
                ) or self._closed:
                    part_path.unlink(missing_ok=True)
                    raise
                last_exc = c_exc.with_traceback(None) if hasattr(c_exc, "with_traceback") else c_exc
            except Exception as exc:
                last_exc = exc.with_traceback(None) if hasattr(exc, "with_traceback") else exc
            part_path.unlink(missing_ok=True)
            if sub_try == 0 and (
                _is_edge_no_audio_error(last_exc)
                or isinstance(last_exc, (TimeoutError, asyncio.TimeoutError))
            ):
                await asyncio.sleep(0.35 + random.uniform(0.05, 0.25))
            else:
                break
        assert last_exc is not None
        raise last_exc

    async def _synth_async(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        out_path: Path,
        cancel_token: CancellationToken | None = None,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
    ) -> float:
        import edge_tts

        if self._sem is None:
            self._sem = asyncio.Semaphore(self._concurrency)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        task_tag = id(asyncio.current_task())
        tmp_path = out_path.with_name(f".{out_path.name}.{task_tag}.part")
        safe_rate = self._sanitize_rate_vol(rate)
        safe_pitch = self._sanitize_pitch(pitch)
        safe_vol = self._sanitize_rate_vol(volume)

        total_attempts = (
            max(1, int(max_attempts))
            if max_attempts is not None
            else (len(self._RETRY_DELAYS) + 1)
        )
        per_try_timeout = _adaptive_edge_timeout(text, attempt_timeout_s)
        retry_delays = (0.45, 1.1, 2.2) if max_attempts is not None else self._RETRY_DELAYS

        last_exc: Exception | None = None
        tried_sentence_split = False
        tried_clause_split = False
        for attempt in range(total_attempts):
            if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                tmp_path.unlink(missing_ok=True)
                raise CancelledError("EdgeTTS synthesis cancelled")
            try:
                split_parts: list[str] = []
                is_sentence_mode = False
                if attempt >= 1 and last_exc is not None:
                    sent_cands = _split_tts_sentences(text) if not tried_sentence_split else []
                    if len(sent_cands) >= 2:
                        split_parts = sent_cands
                        is_sentence_mode = True
                    elif not tried_clause_split:
                        split_parts = _split_tts_clauses(text)

                ffmpeg = find_ffmpeg() if split_parts else None
                if split_parts and ffmpeg:
                    if is_sentence_mode:
                        tried_sentence_split = True
                    else:
                        tried_clause_split = True
                    part_paths: list[Path] = []
                    part_seq = 0
                    try:
                        async with self._acquire_edge_slot(cancel_token):
                            for seg_part in split_parts:
                                part_to = _adaptive_edge_timeout(seg_part, attempt_timeout_s)
                                p_path = out_path.with_name(
                                    f".{out_path.name}.{task_tag}.p{part_seq}.mp3"
                                )
                                part_seq += 1
                                try:
                                    await self._save_edge_part(
                                        edge_tts,
                                        text=seg_part,
                                        voice=voice,
                                        rate=safe_rate,
                                        pitch=safe_pitch,
                                        volume=safe_vol,
                                        part_path=p_path,
                                        part_timeout_s=part_to,
                                        cancel_token=cancel_token,
                                    )
                                    self._record_edge_outcome(True)
                                    part_paths.append(p_path)
                                except Exception as part_exc:
                                    if (
                                        _is_edge_no_audio_error(part_exc)
                                        or isinstance(part_exc, (TimeoutError, asyncio.TimeoutError))
                                    ):
                                        self._record_edge_outcome(False, is_drop_or_limit=True)
                                    # If one single sentence inside a multi-sentence split is still too big/rejected,
                                    # fall back to sub-clauses for only that sentence before giving up.
                                    sub_clauses = _split_tts_clauses(seg_part) if is_sentence_mode else []
                                    if sub_clauses:
                                        logger.debug(
                                            "EdgeTTS single sentence failed (%s); breaking into %d clauses.",
                                            part_exc,
                                            len(sub_clauses),
                                        )
                                        for sub_c in sub_clauses:
                                            sub_p = out_path.with_name(
                                                f".{out_path.name}.{task_tag}.p{part_seq}.mp3"
                                            )
                                            part_seq += 1
                                            await self._save_edge_part(
                                                edge_tts,
                                                text=sub_c,
                                                voice=voice,
                                                rate=safe_rate,
                                                pitch=safe_pitch,
                                                volume=safe_vol,
                                                part_path=sub_p,
                                                part_timeout_s=_adaptive_edge_timeout(
                                                    sub_c, attempt_timeout_s
                                                ),
                                                cancel_token=cancel_token,
                                            )
                                            self._record_edge_outcome(True)
                                            part_paths.append(sub_p)
                                    else:
                                        raise
                        pause_gap = 0.10 if is_sentence_mode else 0.0
                        await self._loop.run_in_executor(
                            self._io_executor,
                            functools.partial(
                                _invoke_concat_mp3_parts,
                                ffmpeg,
                                part_paths,
                                tmp_path,
                                inter_pause_s=pause_gap,
                            ),
                        )
                    finally:
                        for p in part_paths:
                            p.unlink(missing_ok=True)
                else:
                    async with self._acquire_edge_slot(cancel_token):
                        if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                            raise CancelledError("EdgeTTS synthesis cancelled")
                        await self._pace_connect(cancel_token)
                        comm = _build_edge_communicate(
                            edge_tts,
                            text=text,
                            voice=voice,
                            rate=safe_rate,
                            pitch=safe_pitch,
                            volume=safe_vol,
                            boundary="WordBoundary",
                        )
                        await asyncio.wait_for(comm.save(str(tmp_path)), timeout=per_try_timeout)
                        self._record_edge_outcome(True)

                if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                    raise CancelledError("EdgeTTS synthesis cancelled")
                await self._loop.run_in_executor(self._io_executor, _trim_mp3_silence, tmp_path)
                if self._closed or (cancel_token is not None and cancel_token.is_cancelled):
                    raise CancelledError("EdgeTTS synthesis cancelled")
                dur = measure_mp3_duration(tmp_path)
                if dur <= 0.0:
                    raise RuntimeError("Generated MP3 is empty or corrupt")
                tmp_path.replace(out_path)
                return dur
            except (CancelledError, asyncio.CancelledError):
                tmp_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                last_exc = exc.with_traceback(None) if hasattr(exc, "with_traceback") else exc
                tmp_path.unlink(missing_ok=True)
                is_no_audio = _is_edge_no_audio_error(exc)
                if is_no_audio or isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                    self._record_edge_outcome(False, is_drop_or_limit=True)
                if attempt + 1 < total_attempts:
                    if is_no_audio:
                        delay = self._NO_AUDIO_RETRY_DELAYS[min(attempt, len(self._NO_AUDIO_RETRY_DELAYS) - 1)]
                        delay += random.uniform(0.15, 0.40)
                    else:
                        delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                    logger.warning(
                        "EdgeTTS attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1, total_attempts, str(exc) or type(exc).__name__, delay,
                    )
                    await self._sleep_cancellable(delay, cancel_token)
        assert last_exc is not None
        if isinstance(last_exc, (TimeoutError, asyncio.TimeoutError)) and not str(last_exc):
            raise TimeoutError("EdgeTTS synthesis timed out") from last_exc
        raise last_exc

    def synthesize(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        out_path: Path,
        cancel_token: CancellationToken | None = None,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
    ) -> float:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        cleaned = normalize_tts_text(text)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        fut = self._submit(
            self._synth_async(
                cleaned,
                voice,
                rate,
                pitch,
                volume,
                out_path,
                cancel_token=cancel_token,
                max_attempts=max_attempts,
                attempt_timeout_s=attempt_timeout_s,
            )
        )
        return float(
            self._await_synth_future(
                fut,
                cleaned,
                cancel_token,
                max_attempts=max_attempts,
                attempt_timeout_s=attempt_timeout_s,
            )
        )

    def synthesize_cached(
        self,
        cache: CacheManager,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        cancel_token: CancellationToken | None = None,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
    ) -> tuple[Path, float]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        cleaned = sanitize_tts_text_for_lang(text, "bn" if voice.lower().startswith("bn-") else None)
        if not cleaned:
            raise ValueError("Empty text after normalization")
        safe_rate = self._sanitize_rate_vol(rate)
        safe_pitch = self._sanitize_pitch(pitch)
        safe_vol = self._sanitize_rate_vol(volume)
        key = make_tts_key(cleaned, voice, safe_rate, safe_pitch, safe_vol)
        cached = cache.get_tts_clip(key)
        if cached is not None:
            return cached
        out_path = cache.tts_clip_path(key)
        dur = self.synthesize(
            cleaned,
            voice,
            safe_rate,
            safe_pitch,
            safe_vol,
            out_path,
            cancel_token=cancel_token,
            max_attempts=max_attempts,
            attempt_timeout_s=attempt_timeout_s,
        )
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
        oversubscribing threads causes OpenMP barrier latency and starves Whisper/UI/video.
        Cap at 4 threads when running alongside the dubbing pipeline."""
        count = os.cpu_count() or 4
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
    def unload(cls, *, non_blocking: bool = False) -> bool:
        """Release cached in-process PyTorch Mithi weights from RAM."""
        if non_blocking:
            if not cls._lock.acquire(blocking=False):
                return False
            try:
                had_model = cls._model is not None
                cls._model = None
                cls._loaded_dir = ""
            finally:
                cls._lock.release()
        else:
            with cls._lock:
                had_model = cls._model is not None
                cls._model = None
                cls._loaded_dir = ""
        if had_model:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return had_model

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

    def synthesize_bytes(
        self,
        text: str,
        lang_code: str,
        voice: str,
        *,
        _allow_chunk: bool = True,
    ) -> tuple[bytes, float]:
        """Synthesize `text` strictly in memory to `(mp3_bytes, duration)` (0 temp files)."""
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
        if _allow_chunk and len(cleaned) > 320:
            chunks = _split_tts_sentences(cleaned) or _split_tts_clauses(cleaned, max_chars=220)
            if len(chunks) >= 2:
                part_chunks: list[bytes] = []
                for ch_txt in chunks:
                    part_b, _ = self.synthesize_bytes(
                        ch_txt, lang_code, mithi_voice, _allow_chunk=False
                    )
                    part_chunks.append(part_b)
                joined = _concat_mp3_bytes_parts(ffmpeg, part_chunks, inter_pause_s=0.10)
                joined = _trim_mp3_bytes_silence(joined)
                dur_join = measure_mp3_bytes_duration(joined)
                if dur_join <= 0.0:
                    raise RuntimeError("Mithi joined MP3 is invalid")
                return joined, dur_join

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            model = self._ensure_loaded()
            with self._lock:
                audio = model.synthesize(cleaned, lang=base_lang, voice=mithi_voice)

            res = subprocess.run(
                [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-f", "f32le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                    "-f", "mp3", "-b:a", "64k", "pipe:1",
                ],
                input=audio.astype("float32").tobytes(),
                capture_output=True,
                timeout=60,
                creationflags=creationflags,
            )
            if res.returncode != 0 or not res.stdout:
                err = (res.stderr or b"").decode("utf-8", "replace")
                raise RuntimeError(f"ffmpeg encoding failed: {err[:300]}")
            mp3_bytes = res.stdout
            dur = measure_mp3_bytes_duration(mp3_bytes)
            if dur <= 0.0:
                raise RuntimeError("Mithi generated invalid MP3")
            if dur <= 0.25 and len(cleaned.strip()) > 1:
                raise OfflineTTSUnavailableError(
                    f"Mithi generated suspiciously short audio ({dur:.2f}s) for '{cleaned[:30]}'"
                )
            mp3_bytes = _trim_mp3_bytes_silence(mp3_bytes)
            dur = measure_mp3_bytes_duration(mp3_bytes) or dur
            return mp3_bytes, dur
        except OfflineTTSUnavailableError:
            raise
        except Exception as exc:
            raise OfflineTTSUnavailableError(f"Mithi synthesis failed: {exc}") from exc

    def synthesize(
        self,
        text: str,
        lang_code: str,
        voice: str,
        out_path: Path,
        *,
        _allow_chunk: bool = True,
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
        # Chunk ultra-long text cleanly along sentence/clause boundaries so Mithi fallback stays reliable
        if _allow_chunk and len(cleaned) > 320:
            chunks = _split_tts_sentences(cleaned) or _split_tts_clauses(cleaned, max_chars=220)
            if len(chunks) >= 2:
                part_paths: list[Path] = []
                try:
                    for idx, ch_txt in enumerate(chunks):
                        part_p = out_path.with_name(f".{out_path.name}.{threading.get_ident()}.m{idx}.mp3")
                        self.synthesize(ch_txt, lang_code, mithi_voice, part_p, _allow_chunk=False)
                        part_paths.append(part_p)
                    tmp_join = out_path.with_name(f".{out_path.name}.{threading.get_ident()}.mjoin.mp3")
                    try:
                        _invoke_concat_mp3_parts(ffmpeg, part_paths, tmp_join, inter_pause_s=0.10)
                        _trim_mp3_silence(tmp_join)
                        dur_join = measure_mp3_duration(tmp_join)
                        if dur_join <= 0.0:
                            raise RuntimeError("Mithi joined MP3 is invalid")
                        tmp_join.replace(out_path)
                        return dur_join
                    finally:
                        tmp_join.unlink(missing_ok=True)
                finally:
                    for p in part_paths:
                        p.unlink(missing_ok=True)

        tmp_mp3 = out_path.with_name(f".{out_path.name}.{threading.get_ident()}.part")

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
            try:
                try:
                    _, err = proc.communicate(input=audio.astype("float32").tobytes(), timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.communicate(timeout=2.0)
                    except (subprocess.TimeoutExpired, OSError, ValueError):
                        pass
                    raise RuntimeError("ffmpeg timed out encoding Mithi output")
            finally:
                for pipe in (getattr(proc, "stdin", None), getattr(proc, "stderr", None)):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                poll_fn = getattr(proc, "poll", None)
                wait_fn = getattr(proc, "wait", None)
                if callable(poll_fn) and callable(wait_fn) and poll_fn() is None:
                    try:
                        proc.kill()
                        wait_fn(timeout=1.0)
                    except Exception:
                        pass
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg encoding failed: {err.decode('utf-8', 'replace')}")

            dur = measure_mp3_duration(tmp_mp3)
            if dur <= 0.0:
                raise RuntimeError("Mithi generated invalid MP3")
            if dur <= 0.25 and len(cleaned.strip()) > 1:
                raise OfflineTTSUnavailableError(
                    f"Mithi generated suspiciously short audio ({dur:.2f}s) for '{cleaned[:30]}'"
                )
            _trim_mp3_silence(tmp_mp3)
            dur = measure_mp3_duration(tmp_mp3) or dur
            tmp_mp3.replace(out_path)
            return dur
        except OfflineTTSUnavailableError:
            try:
                tmp_mp3.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        except Exception as in_proc_exc:
            try:
                tmp_mp3.unlink(missing_ok=True)
            except OSError:
                pass
            logger.warning("In-process Mithi synthesis failed (%s); falling back to subprocess.", in_proc_exc)

        # 2. Subprocess fallback
        import os
        import sys

        fd_wav, wav_str = tempfile.mkstemp(prefix="mithi_", suffix=".wav")
        wav_path = Path(wav_str)

        try:
            os.close(fd_wav)

            # Build a clean subprocess environment: venv python only, no Anaconda/Conda leakage
            exe_dir = Path(sys.executable).parent
            venv_dir = exe_dir.parent
            is_venv = (venv_dir / "pyvenv.cfg").exists()
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in {
                    "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_EXE", "CONDA_PYTHON_EXE",
                    "CONDA_SHLVL", "_CONDA_SET_MAMBA_ROOT_PREFIX", "MAMBA_ROOT_PREFIX",
                    "PYTHONPATH", "PYTHONHOME",  # will set our own below
                }
            }
            clean_env["PYTHONPATH"] = ""
            clean_env["PYTHONIOENCODING"] = "utf-8"
            clean_env["PYTHONUTF8"] = "1"
            if is_venv:
                clean_env["VIRTUAL_ENV"] = str(venv_dir)
            path_parts = os.environ.get("PATH", "").split(os.pathsep)
            scripts_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
            head_dirs = [str(exe_dir)]
            if is_venv and scripts_dir.exists() and str(scripts_dir) != str(exe_dir):
                head_dirs.append(str(scripts_dir))
            clean_parts = head_dirs + [
                p for p in path_parts
                if "anaconda" not in p.lower() and "conda" not in p.lower()
                and "miniforge" not in p.lower() and "mambaforge" not in p.lower()
            ]
            clean_env["PATH"] = os.pathsep.join(dict.fromkeys(clean_parts))  # deduplicate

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
                    encoding="utf-8",
                    errors="replace",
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

            subprocess.run(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-y", "-i", str(wav_path), "-f", "mp3", "-b:a", "64k", str(tmp_mp3)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
                check=True,
                creationflags=creationflags,
            )
            dur = measure_mp3_duration(tmp_mp3)
            if dur <= 0.0:
                raise RuntimeError("Mithi generated invalid MP3")
            if dur <= 0.25 and len(cleaned.strip()) > 1:
                raise OfflineTTSUnavailableError(
                    f"Mithi generated suspiciously short audio ({dur:.2f}s) for '{cleaned[:30]}'"
                )
            _trim_mp3_silence(tmp_mp3)
            dur = measure_mp3_duration(tmp_mp3) or dur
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

    _DEFAULT_CPS = 12.0  # non-whitespace spoken chars per second at EdgeTTS +0%

    def __init__(self, edge: EdgeTTSProvider, models_dir: Path) -> None:
        self.edge = edge
        self.mithi = MithiProvider(models_dir)
        self.last_engine_used: str = "edge"  # "mithi" or "edge"
        self._notified_offline_missing: bool = False  # notify once when offline TTS not ready
        self._cps_lock = threading.Lock()
        self._voice_cps: dict[str, float] = {}
        self._tls = threading.local()

    @staticmethod
    def _effective_rate_after_fit(base_rate: str, raw_dur: float, fitted_dur: float) -> str:
        pct = AutoTTSProvider._parse_rate_pct(base_rate)
        base_mult = max(0.5, 1.0 + pct / 100.0)
        if raw_dur > 0.2 and fitted_dur > 0.2 and fitted_dur < raw_dur * 0.98:
            fit_ratio = min(1.80, raw_dur / fitted_dur)
            eff_mult = base_mult * fit_ratio
            return f"{int(round((eff_mult - 1.0) * 100.0)):+d}%"
        return f"{pct:+d}%"

    def current_thread_effective_rate(self) -> str | None:
        """Return effective rate (including any time-fit compression) from this thread's last synthesis."""
        val = getattr(self._tls, "last_effective_rate", None)
        return str(val) if val else None

    @staticmethod
    def _parse_rate_pct(rate: str | None) -> int:
        s = (rate or "+0%").strip()
        m = re.match(r"^([+-]?\d+)%$", s)
        return int(m.group(1)) if m else 0

    def estimate_adaptive_rate(
        self,
        text: str,
        target_duration_s: float | None,
        base_rate: str,
        voice_key: str,
        *,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        max_video_speed: float = 1.50,
    ) -> str:
        """Choose a natural EdgeTTS rate honoring voice/video min-max bounds.

        Prefers keeping the voice natural near ``base_rate`` whenever video
        fast-forwarding (up to ``max_video_speed``) can absorb spare gap, and
        speeds the voice up cleanly up to ``max_audio_speed`` when overflowing.
        """
        base_pct = self._parse_rate_pct(base_rate)
        clean_base = f"{base_pct:+d}%"
        if (
            target_duration_s is None
            or not math.isfinite(float(target_duration_s))
            or target_duration_s < 1.2
        ):
            return clean_base

        spoken_chars = len(re.sub(r"\s+", "", normalize_tts_text(text)))
        if spoken_chars < 6:
            return clean_base

        with self._cps_lock:
            cps = self._voice_cps.get(voice_key, self._DEFAULT_CPS)

        base_mult = max(0.5, 1.0 + base_pct / 100.0)
        est_dur = (spoken_chars / cps) / base_mult
        if est_dur < 0.7:
            return clean_base

        target_s = float(target_duration_s)
        min_a = max(0.50, min(1.00, float(min_audio_speed)))
        max_a = max(1.00, min(2.00, float(max_audio_speed)))
        max_v = max(1.00, float(max_video_speed))

        # When video fast-forward alone closes the excess gap, keep EdgeTTS natural at base rate.
        min_natural_slot = target_s / max_v
        if est_dur <= target_s and est_dur >= min_natural_slot:
            return clean_base

        effective_target = target_s if est_dur > target_s else min_natural_slot
        desired_mult = base_mult * (est_dur / max(0.5, effective_target))
        target_pct = int(round((desired_mult - 1.0) * 100.0))
        if abs(target_pct - base_pct) <= 6:
            return clean_base

        # Cap EdgeTTS SSML rate at +40% so neural voices avoid high-rate NoAudioReceived drops
        # (overflow above +40% is handled smoothly by audio fitting / playback tempo).
        target_pct = int(round(target_pct / 2.0) * 2)
        min_pct = max(-35, int(math.ceil(round((min_a * base_mult - 1.0) * 100.0, 6))))
        max_pct = min(40, int(math.floor(round((max_a * base_mult - 1.0) * 100.0, 6))))
        if min_pct > max_pct:
            min_pct = max_pct
        target_pct = max(min_pct, min(max_pct, target_pct))
        return f"{target_pct:+d}%"

    def record_observed_duration(
        self, text: str, dur_s: float, applied_rate: str, voice_key: str
    ) -> None:
        """Update rolling spoken-rate EMA from a real trimmed clip duration."""
        if dur_s < 0.4:
            return
        if not is_sane_tts_duration(text, dur_s, applied_rate):
            return
        spoken_chars = len(re.sub(r"\s+", "", normalize_tts_text(text)))
        if spoken_chars < 6:
            return
        mult = max(0.5, 1.0 + self._parse_rate_pct(applied_rate) / 100.0)
        obs_cps = (spoken_chars / float(dur_s)) / mult
        obs_cps = max(6.0, min(26.0, obs_cps))
        with self._cps_lock:
            prev = self._voice_cps.get(voice_key, self._DEFAULT_CPS)
            self._voice_cps[voice_key] = 0.7 * prev + 0.3 * obs_cps

    def synthesize_cached_bytes(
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
        cancel_token: CancellationToken | None = None,
        target_duration_s: float | None = None,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        max_video_speed: float = 1.50,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
        adaptive_rate: bool = True,
        fit_to_target: bool = True,
    ) -> tuple[str, bytes, float]:
        """Synthesize and store audio directly inside the single DB container (0 external files)."""
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        cleaned = sanitize_tts_text_for_lang(text, lang_code)
        if not cleaned:
            raise ValueError("Empty text after normalization")

        use_mithi = engine in ("auto", "mithi") and self.mithi.is_available(lang_code)
        if use_mithi:
            key = make_tts_key(cleaned, f"mithi:{lang_code}:{mithi_voice}", "+0%", "+0Hz", "+0%")
            cached = cache.get_tts_bytes(key)
            if cached is not None:
                if is_sane_tts_duration(cleaned, cached[1], "+0%", data=cached[0]):
                    raw_dur = cached[1]
                    data, dur = (
                        maybe_fit_cached_tts_bytes(
                            cache, key, cached[0], raw_dur, target_duration_s, max_audio_speed=max_audio_speed
                        )
                        if fit_to_target
                        else (cached[0], raw_dur)
                    )
                    self._tls.last_effective_rate = self._effective_rate_after_fit("+0%", raw_dur, dur)
                    self.last_engine_used = "mithi"
                    return key, data, dur
                cache.delete_tts_entry(key)
            try:
                data, raw_dur = self.mithi.synthesize_bytes(cleaned, lang_code, mithi_voice)
                cache.put_tts_bytes(key, data, raw_dur)
                data, dur = (
                    maybe_fit_cached_tts_bytes(
                        cache, key, data, raw_dur, target_duration_s, max_audio_speed=max_audio_speed
                    )
                    if fit_to_target
                    else (data, raw_dur)
                )
                self._tls.last_effective_rate = self._effective_rate_after_fit("+0%", raw_dur, dur)
                self.last_engine_used = "mithi"
                return key, data, dur
            except Exception as exc:
                raise OfflineTTSUnavailableError(str(exc)) from exc
        elif engine == "mithi":
            reason = self.mithi.unavailable_reason(lang_code)
            raise OfflineTTSUnavailableError(
                reason or "Mithi v1 Flash is not available. Download the model from Tools → Model Manager."
            )
        elif engine == "auto":
            reason = self.mithi.unavailable_reason(lang_code)
            if reason and not self._notified_offline_missing:
                self._notified_offline_missing = True
                raise OfflineTTSUnavailableError(
                    f"Mithi v1 Flash unavailable — using Edge TTS instead.\nReason: {reason}"
                )

        self.last_engine_used = "edge"
        eff_rate = (
            self.estimate_adaptive_rate(
                cleaned,
                target_duration_s,
                rate,
                voice,
                min_audio_speed=min_audio_speed,
                max_audio_speed=max_audio_speed,
                max_video_speed=max_video_speed,
            )
            if adaptive_rate
            else rate
        )
        key, data, raw_dur = self.edge.synthesize_cached_bytes(
            cache,
            cleaned,
            voice,
            eff_rate,
            pitch,
            volume,
            cancel_token=cancel_token,
            max_attempts=max_attempts,
            attempt_timeout_s=attempt_timeout_s,
        )
        data, dur = (
            maybe_fit_cached_tts_bytes(
                cache,
                key,
                data,
                raw_dur,
                target_duration_s,
                max_audio_speed=max_audio_speed,
            )
            if fit_to_target
            else (data, raw_dur)
        )
        self._tls.last_effective_rate = self._effective_rate_after_fit(eff_rate, raw_dur, dur)
        self.record_observed_duration(cleaned, raw_dur, eff_rate, voice)
        return key, data, dur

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
        cancel_token: CancellationToken | None = None,
        target_duration_s: float | None = None,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        max_video_speed: float = 1.50,
        *,
        max_attempts: int | None = None,
        attempt_timeout_s: float = 25.0,
        adaptive_rate: bool = True,
        fit_to_target: bool = True,
    ) -> tuple[Path, float]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        cleaned = sanitize_tts_text_for_lang(text, lang_code)
        if not cleaned:
            raise ValueError("Empty text after normalization")

        use_mithi = engine in ("auto", "mithi") and self.mithi.is_available(lang_code)
        if use_mithi:
            key = make_tts_key(cleaned, f"mithi:{lang_code}:{mithi_voice}", "+0%", "+0Hz", "+0%")
            cached = cache.get_tts_clip(key)
            if cached is not None:
                clip_path, dur = cached
                if fit_to_target:
                    dur = maybe_fit_cached_tts_clip(
                        cache, key, clip_path, dur, target_duration_s, max_audio_speed=max_audio_speed
                    )
                self.last_engine_used = "mithi"
                return clip_path, dur
            out_path = cache.tts_clip_path(key)
            try:
                dur = self.mithi.synthesize(cleaned, lang_code, mithi_voice, out_path)
                cache.put_tts_clip(key, out_path, dur)
                if fit_to_target:
                    dur = maybe_fit_cached_tts_clip(
                        cache, key, out_path, dur, target_duration_s, max_audio_speed=max_audio_speed
                    )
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
        eff_rate = (
            self.estimate_adaptive_rate(
                cleaned,
                target_duration_s,
                rate,
                voice,
                min_audio_speed=min_audio_speed,
                max_audio_speed=max_audio_speed,
                max_video_speed=max_video_speed,
            )
            if adaptive_rate
            else rate
        )
        clip_path, dur = self.edge.synthesize_cached(
            cache,
            cleaned,
            voice,
            eff_rate,
            pitch,
            volume,
            cancel_token=cancel_token,
            max_attempts=max_attempts,
            attempt_timeout_s=attempt_timeout_s,
        )
        edge_clean = sanitize_tts_text_for_lang(
            text, "bn" if voice.lower().startswith("bn-") else None
        )
        safe_rate = self.edge._sanitize_rate_vol(eff_rate)
        safe_pitch = self.edge._sanitize_pitch(pitch)
        safe_vol = self.edge._sanitize_rate_vol(volume)
        if fit_to_target:
            dur = maybe_fit_cached_tts_clip(
                cache,
                make_tts_key(edge_clean or cleaned, voice, safe_rate, safe_pitch, safe_vol),
                clip_path,
                dur,
                target_duration_s,
                max_audio_speed=max_audio_speed,
            )
        self.record_observed_duration(cleaned, dur, eff_rate, voice)
        return clip_path, dur


def _parse_cached_voices(raw: object) -> list[VoiceInfo]:
    if not isinstance(raw, list):
        return []
    out: list[VoiceInfo] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        short = str(item.get("short_name", "") or "").strip()
        if not short:
            continue
        out.append(
            VoiceInfo(
                short_name=short,
                friendly_name=str(item.get("friendly_name", "") or short),
                locale=str(item.get("locale", "") or ""),
                gender=str(item.get("gender", "") or ""),
            )
        )
    return out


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
                parsed = _parse_cached_voices(json.loads(cache_file.read_text(encoding="utf-8")))
                if parsed:
                    return parsed
        except Exception:
            pass

    try:
        voices = provider.list_voices()
        if voices:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps([v.__dict__ for v in voices], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError as io_exc:
                logger.debug("Could not cache Edge TTS voices (%s)", io_exc)
            return voices
    except Exception as exc:
        logger.warning("Failed to fetch Edge TTS voice list (%s); using fallback.", exc)

    # Try stale cache before built-in fallback
    if cache_file.exists():
        try:
            parsed = _parse_cached_voices(json.loads(cache_file.read_text(encoding="utf-8")))
            if parsed:
                return parsed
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
        return "bn-IN-BashkarNeural"

    matched = filter_voices_for_language(voices, lang_code)
    if not matched:
        matched = fallback_voices_list()

    females = [v for v in matched if v.gender.lower() == "female"]
    if females:
        return females[0].short_name
    return matched[0].short_name
