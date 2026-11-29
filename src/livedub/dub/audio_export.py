"""Export complete dubbed timeline into a single compressed Opus audio file (.dub.opus)."""

from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from .audio_extract import find_ffmpeg
from .planner import compute_target_slot_seconds
from .timeline import DubSegment

if TYPE_CHECKING:
    from .cache import CacheManager

logger = logging.getLogger(__name__)

EXPORT_SAMPLE_RATE = 24000


def dub_audio_sidecar_path(file_path: str) -> Path | None:
    """Return `<video_dir>/<video_stem>.dub.opus` for local files or stream cache for URLs."""
    if not file_path:
        return None
    if "://" in file_path:
        from .stream import StreamManager
        return StreamManager.get_audio_sidecar_path(file_path)
    p = Path(file_path)
    if p.exists() and p.is_file():
        return p.with_suffix(".dub.opus")
    return None


def _resolve_seg_audio_source(seg: DubSegment, cache: CacheManager | None) -> tuple[bytes | None, Path | None]:
    if seg.clip_bytes:
        return seg.clip_bytes, None
    if seg.clip_key and cache is not None:
        entry = cache.get_tts_bytes(seg.clip_key)
        if entry is not None:
            return entry[0], None
    if seg.clip_path and seg.clip_path.exists():
        return None, seg.clip_path
    return None, None


def export_dub_opus(
    duration: float,
    segments: list[DubSegment],
    out_path: Path,
    max_audio_speed: float = 1.40,
    min_audio_speed: float = 0.95,
    inter_sentence_gap: float = 0.22,
    max_bridge_gap: float = 6.0,
    *,
    cache: CacheManager | None = None,
) -> bool:
    """
    Assemble all ready DubSegments onto a single 24 kHz mono timeline in memory
    (0 temp files) and encode directly as `.dub.opus`.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        logger.warning("Cannot export .dub.opus: ffmpeg not found")
        return False

    ready = sorted(
        (
            s for s in segments
            if s.status == "ready" and (
                bool(s.clip_bytes)
                or (bool(s.clip_key) and cache is not None and cache.has_tts_bytes(s.clip_key))
                or (s.clip_path is not None and s.clip_path.exists())
            )
        ),
        key=lambda s: s.src_start,
    )
    if not ready:
        return False

    base_dur = float(duration) if math.isfinite(duration) and duration >= 0.0 else 0.0
    last_end = float(ready[-1].src_end) if math.isfinite(ready[-1].src_end) and ready[-1].src_end >= 0.0 else 0.0
    total_dur = max(base_dur, last_end + 1.0)
    total_bytes = max(0, int(total_dur * EXPORT_SAMPLE_RATE) * 2)  # s16le mono = 2 bytes/sample

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        pcm_timeline = bytearray()
        decoded_clips = 0
        prev_end_s = 0.0
        min_spd = max(0.5, min(1.0, float(min_audio_speed)))
        max_spd = max(1.0, float(max_audio_speed))
        gap = max(0.02, float(inter_sentence_gap))

        for i, seg in enumerate(ready):
            clip_bytes, clip_path = _resolve_seg_audio_source(seg, cache)
            if clip_bytes is None and clip_path is None:
                continue
            nxt_start = ready[i + 1].src_start if i + 1 < len(ready) else None
            available = compute_target_slot_seconds(
                seg.src_start,
                seg.src_end,
                nxt_start,
                inter_sentence_gap=gap,
                max_bridge_gap=max_bridge_gap,
            )
            need = float(seg.clip_duration or 0.0)
            if not math.isfinite(need) or need < 0.0:
                need = 0.0
            tempo = 1.0 if need <= 0.0 else max(min_spd, min(need / available, max_spd))

            cmd = [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0" if clip_bytes is not None else str(clip_path),
            ]
            if abs(tempo - 1.0) > 0.01:
                cmd += ["-filter:a", f"atempo={tempo:.3f}"]
            cmd += ["-ac", "1", "-ar", str(EXPORT_SAMPLE_RATE), "-f", "s16le", "-"]

            try:
                run_kw: dict = {
                    "capture_output": True,
                    "timeout": 60,
                    "check": True,
                    "creationflags": creationflags,
                }
                if clip_bytes is not None:
                    run_kw["input"] = clip_bytes
                proc_res = subprocess.run(cmd, **run_kw)
                pcm_bytes = proc_res.stdout
            except (subprocess.SubprocessError, OSError) as clip_exc:
                logger.warning("Skipping corrupt/unreadable dub clip (%s): %s", seg.clip_key or seg.clip_path, clip_exc)
                continue
            if not pcm_bytes:
                continue

            usable = (len(pcm_bytes) // 2) * 2
            if usable <= 0:
                continue
            start_s = max(0.0, float(seg.src_start), prev_end_s)
            byte_offset = int(start_s * EXPORT_SAMPLE_RATE) * 2
            if len(pcm_timeline) < byte_offset:
                pcm_timeline.extend(b"\x00" * (byte_offset - len(pcm_timeline)))
            elif len(pcm_timeline) > byte_offset:
                del pcm_timeline[byte_offset:]
            pcm_timeline.extend(pcm_bytes[:usable])
            clip_eff_s = (usable / 2) / EXPORT_SAMPLE_RATE
            prev_end_s = start_s + clip_eff_s + gap
            decoded_clips += 1

        if decoded_clips == 0:
            return False

        if len(pcm_timeline) < total_bytes:
            pcm_timeline.extend(b"\x00" * (total_bytes - len(pcm_timeline)))

        enc_cmd = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "s16le", "-ar", str(EXPORT_SAMPLE_RATE), "-ac", "1",
            "-i", "pipe:0",
            "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-application", "voip",
            "-f", "opus",
            str(out_path),
        ]
        subprocess.run(
            enc_cmd,
            input=bytes(pcm_timeline),
            capture_output=True,
            timeout=300,
            check=True,
            creationflags=creationflags,
        )
        logger.info("Exported compressed dub audio: %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
        return True
    except Exception as exc:
        logger.warning("Failed to export .dub.opus: %s", exc)
        return False
