"""Export complete dubbed timeline into a single compressed Opus audio file (.dub.opus)."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path

from .audio_extract import find_ffmpeg
from .timeline import DubSegment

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


def export_dub_opus(
    duration: float,
    segments: list[DubSegment],
    out_path: Path,
    max_audio_speed: float = 1.30,
) -> bool:
    """
    Assemble all ready DubSegments onto a single 24 kHz mono timeline and encode
    as a compact 32 kbps VBR Opus file (`.dub.opus`).
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        logger.warning("Cannot export .dub.opus: ffmpeg not found")
        return False

    ready = sorted(
        (s for s in segments if s.status == "ready" and s.clip_path and s.clip_path.exists()),
        key=lambda s: s.src_start,
    )
    if not ready:
        return False

    total_dur = max(duration, ready[-1].src_end + 1.0)
    total_bytes = int(total_dur * EXPORT_SAMPLE_RATE) * 2  # s16le mono = 2 bytes/sample

    creationflags = 0
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    fd_raw, raw_path_str = tempfile.mkstemp(prefix="livedub_export_", suffix=".raw")
    os.close(fd_raw)
    raw_path = Path(raw_path_str)
    tmp_opus = out_path.with_name(f".{out_path.name}.tmp.opus")

    try:
        with raw_path.open("r+b") as raw_f:
            raw_f.truncate(total_bytes)
            prev_end_s = 0.0

            for i, seg in enumerate(ready):
                nxt_start = ready[i + 1].src_start if i + 1 < len(ready) else seg.src_end + 1.0
                available = max(0.05, max(seg.src_end - seg.src_start, nxt_start - seg.src_start - 0.05))
                need = float(seg.clip_duration or 0.0)
                tempo = 1.0 if need <= available or need <= 0.0 else min(need / available, max_audio_speed)

                cmd = [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", str(seg.clip_path),
                ]
                if tempo > 1.01:
                    cmd += ["-filter:a", f"atempo={tempo:.3f}"]
                cmd += ["-ac", "1", "-ar", str(EXPORT_SAMPLE_RATE), "-f", "s16le", "-"]

                pcm_bytes = subprocess.check_output(cmd, creationflags=creationflags)
                if not pcm_bytes:
                    continue

                usable = (len(pcm_bytes) // 2) * 2
                start_s = max(seg.src_start, prev_end_s)
                sample_idx = int(start_s * EXPORT_SAMPLE_RATE)
                byte_offset = sample_idx * 2
                if byte_offset + usable > total_bytes:
                    # Extend file if final clip slightly exceeds duration
                    raw_f.truncate(byte_offset + usable)
                    total_bytes = byte_offset + usable

                raw_f.seek(byte_offset)
                raw_f.write(pcm_bytes[:usable])
                clip_eff_s = (usable / 2) / EXPORT_SAMPLE_RATE
                prev_end_s = start_s + clip_eff_s

        enc_cmd = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "s16le", "-ar", str(EXPORT_SAMPLE_RATE), "-ac", "1",
            "-i", str(raw_path),
            "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-application", "voip",
            "-f", "opus",
            str(tmp_opus),
        ]
        subprocess.check_call(enc_cmd, creationflags=creationflags)
        os.replace(tmp_opus, out_path)
        logger.info("Exported compressed dub audio: %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
        return True
    except Exception as exc:
        logger.warning("Failed to export .dub.opus: %s", exc)
        tmp_opus.unlink(missing_ok=True)
        return False
    finally:
        raw_path.unlink(missing_ok=True)
