"""Export complete dubbed timeline into a single compressed Opus audio file (.dub.opus)."""

from __future__ import annotations

import logging
import math
import os
import subprocess
import tempfile
from pathlib import Path

from .audio_extract import find_ffmpeg
from .planner import compute_target_slot_seconds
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
    max_audio_speed: float = 1.40,
    min_audio_speed: float = 0.95,
    inter_sentence_gap: float = 0.22,
    max_bridge_gap: float = 6.0,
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

    base_dur = float(duration) if math.isfinite(duration) and duration >= 0.0 else 0.0
    last_end = float(ready[-1].src_end) if math.isfinite(ready[-1].src_end) and ready[-1].src_end >= 0.0 else 0.0
    total_dur = max(base_dur, last_end + 1.0)
    total_bytes = max(0, int(total_dur * EXPORT_SAMPLE_RATE) * 2)  # s16le mono = 2 bytes/sample

    creationflags = 0
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd_raw, raw_path_str = tempfile.mkstemp(prefix="livedub_export_", suffix=".raw")
    os.close(fd_raw)
    raw_path = Path(raw_path_str)
    fd_tmp, tmp_opus_str = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp.opus", dir=str(out_path.parent)
    )
    os.close(fd_tmp)
    tmp_opus = Path(tmp_opus_str)

    try:
        decoded_clips = 0
        with raw_path.open("r+b") as raw_f:
            raw_f.truncate(total_bytes)
            prev_end_s = 0.0

            min_spd = max(0.5, min(1.0, float(min_audio_speed)))
            max_spd = max(1.0, float(max_audio_speed))
            gap = max(0.02, float(inter_sentence_gap))
            for i, seg in enumerate(ready):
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
                if need <= 0.0:
                    tempo = 1.0
                else:
                    tempo = max(min_spd, min(need / available, max_spd))

                cmd = [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", str(seg.clip_path),
                ]
                if abs(tempo - 1.0) > 0.01:
                    cmd += ["-filter:a", f"atempo={tempo:.3f}"]
                cmd += ["-ac", "1", "-ar", str(EXPORT_SAMPLE_RATE), "-f", "s16le", "-"]

                try:
                    proc_res = subprocess.run(
                        cmd,
                        capture_output=True,
                        timeout=60,
                        check=True,
                        creationflags=creationflags,
                    )
                    pcm_bytes = proc_res.stdout
                except (subprocess.SubprocessError, OSError) as clip_exc:
                    logger.warning("Skipping corrupt/unreadable dub clip %s: %s", seg.clip_path, clip_exc)
                    continue
                if not pcm_bytes:
                    continue

                usable = (len(pcm_bytes) // 2) * 2
                if usable <= 0:
                    continue
                start_s = max(0.0, float(seg.src_start), prev_end_s)
                sample_idx = int(start_s * EXPORT_SAMPLE_RATE)
                byte_offset = sample_idx * 2
                if byte_offset + usable > total_bytes:
                    # Extend file if final clip slightly exceeds duration
                    raw_f.truncate(byte_offset + usable)
                    total_bytes = byte_offset + usable

                raw_f.seek(byte_offset)
                raw_f.write(pcm_bytes[:usable])
                clip_eff_s = (usable / 2) / EXPORT_SAMPLE_RATE
                prev_end_s = start_s + clip_eff_s + gap
                decoded_clips += 1

        if decoded_clips == 0:
            tmp_opus.unlink(missing_ok=True)
            return False

        enc_cmd = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "s16le", "-ar", str(EXPORT_SAMPLE_RATE), "-ac", "1",
            "-i", str(raw_path),
            "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-application", "voip",
            "-f", "opus",
            str(tmp_opus),
        ]
        subprocess.run(enc_cmd, capture_output=True, timeout=300, check=True, creationflags=creationflags)
        os.replace(tmp_opus, out_path)
        logger.info("Exported compressed dub audio: %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
        return True
    except Exception as exc:
        logger.warning("Failed to export .dub.opus: %s", exc)
        tmp_opus.unlink(missing_ok=True)
        return False
    finally:
        raw_path.unlink(missing_ok=True)
