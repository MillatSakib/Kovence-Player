"""Export complete dubbed timeline into a single compressed Opus audio file (.dub.opus)."""

from __future__ import annotations

import logging
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING

from .audio_extract import find_ffmpeg
from .planner import compute_target_slot_seconds
from .timeline import DubSegment

if TYPE_CHECKING:
    from .cache import CacheManager

logger = logging.getLogger(__name__)

EXPORT_SAMPLE_RATE = 24000
_PCM_CHUNK_BYTES = 65536
_ZERO_PCM_CHUNK = b"\x00" * _PCM_CHUNK_BYTES


def _write_zero_pcm(pipe: IO[bytes], n_bytes: int) -> None:
    """Write `n_bytes` (rounded down to 2-byte s16le sample boundary) without large allocations."""
    rem = (max(0, int(n_bytes)) // 2) * 2
    mv = memoryview(_ZERO_PCM_CHUNK)
    while rem > 0:
        step = min(rem, _PCM_CHUNK_BYTES)
        pipe.write(mv[:step])
        rem -= step


def _write_pcm_chunked(pipe: IO[bytes], pcm_bytes: bytes, n_bytes: int) -> None:
    mv = memoryview(pcm_bytes)[:n_bytes]
    for off in range(0, n_bytes, _PCM_CHUNK_BYTES):
        pipe.write(mv[off : off + _PCM_CHUNK_BYTES])


def _decode_seg_pcm(
    ffmpeg: str,
    clip_bytes: bytes | None,
    clip_path: Path | None,
    tempo: float,
    creationflags: int,
) -> bytes | None:
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0" if clip_bytes is not None else str(clip_path),
    ]
    if abs(tempo - 1.0) > 0.01:
        cmd += ["-filter:a", f"atempo={tempo:.3f}"]
    cmd += ["-ac", "1", "-ar", str(EXPORT_SAMPLE_RATE), "-f", "s16le", "-"]

    run_kw: dict = {
        "capture_output": True,
        "timeout": 60,
        "check": True,
        "creationflags": creationflags,
    }
    if clip_bytes is not None:
        run_kw["input"] = clip_bytes
    proc_res = subprocess.run(cmd, **run_kw)
    return proc_res.stdout


def _close_proc_cleanly(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    for pipe in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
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
        except OSError:
            pass
        try:
            wait_fn(timeout=2.0)
        except Exception:
            pass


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
    last_end = max(
        (float(s.src_end) for s in ready if math.isfinite(float(s.src_end)) and float(s.src_end) >= 0.0),
        default=0.0,
    )
    total_dur = max(base_dur, last_end + 1.0)
    total_bytes = max(0, int(total_dur * EXPORT_SAMPLE_RATE) * 2)  # s16le mono = 2 bytes/sample

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    enc_proc: subprocess.Popen | None = None
    stderr_chunks: list[bytes] = []
    stderr_thread: threading.Thread | None = None

    try:
        decoded_clips = 0
        written_bytes = 0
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

            try:
                pcm_bytes = _decode_seg_pcm(ffmpeg, clip_bytes, clip_path, tempo, creationflags)
            except (subprocess.SubprocessError, OSError) as clip_exc:
                logger.warning("Skipping corrupt/unreadable dub clip (%s): %s", seg.clip_key or seg.clip_path, clip_exc)
                continue
            finally:
                clip_bytes = None
            if not pcm_bytes:
                continue

            usable = (len(pcm_bytes) // 2) * 2
            if usable <= 0:
                continue

            if enc_proc is None:
                enc_cmd = [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "s16le", "-ar", str(EXPORT_SAMPLE_RATE), "-ac", "1",
                    "-i", "pipe:0",
                    "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-application", "voip",
                    "-f", "opus",
                    str(tmp_out),
                ]
                enc_proc = subprocess.Popen(
                    enc_cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=creationflags,
                )

                def _drain_stderr(pipe) -> None:
                    try:
                        while True:
                            chunk = pipe.read(4096)
                            if not chunk:
                                break
                            if len(stderr_chunks) < 64:
                                stderr_chunks.append(chunk)
                    except Exception:
                        pass

                if enc_proc.stderr is not None:
                    stderr_thread = threading.Thread(
                        target=_drain_stderr, args=(enc_proc.stderr,), daemon=True, name="DubOpusStderr"
                    )
                    stderr_thread.start()

            assert enc_proc.stdin is not None
            raw_start = float(seg.src_start)
            start_s = max(0.0, raw_start if math.isfinite(raw_start) else 0.0, prev_end_s)
            byte_offset = int(start_s * EXPORT_SAMPLE_RATE) * 2
            if written_bytes < byte_offset:
                gap_bytes = byte_offset - written_bytes
                _write_zero_pcm(enc_proc.stdin, gap_bytes)
                written_bytes += (gap_bytes // 2) * 2

            _write_pcm_chunked(enc_proc.stdin, pcm_bytes, usable)
            written_bytes += usable
            del pcm_bytes
            clip_eff_s = (usable / 2) / EXPORT_SAMPLE_RATE
            prev_end_s = start_s + clip_eff_s + gap
            decoded_clips += 1

        if decoded_clips == 0 or enc_proc is None:
            return False

        assert enc_proc.stdin is not None
        if written_bytes < total_bytes:
            _write_zero_pcm(enc_proc.stdin, total_bytes - written_bytes)

        try:
            enc_proc.stdin.close()
        except OSError:
            pass
        enc_proc.stdin = None
        wait_fn = getattr(enc_proc, "wait", None)
        if callable(wait_fn):
            wait_fn(timeout=300)
        else:
            enc_proc.communicate(timeout=300)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)
        if enc_proc.returncode != 0:
            err_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg opus encode failed (code {enc_proc.returncode}): {err_txt}")

        last_perm_err: OSError | None = None
        for attempt in range(4):
            try:
                os.replace(tmp_out, out_path)
                last_perm_err = None
                break
            except PermissionError as perm_exc:
                last_perm_err = perm_exc
                if attempt < 3:
                    time.sleep(0.15 * (attempt + 1))
        if last_perm_err is not None:
            raise last_perm_err
        logger.info("Exported compressed dub audio: %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
        return True
    except Exception as exc:
        logger.warning("Failed to export .dub.opus: %s", exc)
        return False
    finally:
        _close_proc_cleanly(enc_proc)
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
