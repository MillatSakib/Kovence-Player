"""FFmpeg audio slice extraction and file fingerprinting."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from ..utils.cancel import CancellationToken

logger = logging.getLogger(__name__)


def find_ffmpeg() -> str | None:
    """Locate ffmpeg: system PATH first (most reliable), then imageio-ffmpeg bundle."""
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def compute_file_fingerprint(file_path: str) -> str:
    """
    Compute `sha1(size + mtime + first 1 MB + last 1 MB)` for local files,
    or stream id for network streams.
    """
    if file_path and "://" in file_path:
        from .stream import StreamManager

        if StreamManager.is_stream_url(file_path):
            return StreamManager.get_stream_id(file_path)

    p = Path(file_path)
    try:
        if not p.exists() or not p.is_file():
            return hashlib.sha1(file_path.encode("utf-8", errors="ignore")).hexdigest()

        st = p.stat()
        size = st.st_size
        mtime = int(st.st_mtime_ns)
        chunk_size = 1024 * 1024  # 1 MB

        h = hashlib.sha1()
        h.update(f"{size}:{mtime}:".encode("utf-8"))
        with p.open("rb") as f:
            h.update(f.read(chunk_size))
            if size > chunk_size:
                f.seek(max(0, size - chunk_size))
                h.update(f.read(chunk_size))
        return h.hexdigest()
    except OSError:
        norm = os.path.normcase(os.path.abspath(file_path)) if file_path else ""
        return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def extract_audio_slice(
    file_path: str,
    start_s: float,
    duration_s: float,
    audio_track_index: int = 0,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """
    Extract a 16 kHz mono float32 PCM slice from `file_path` using ffmpeg.
    Never decodes the whole file.
    """
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    import numpy as np

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found (install imageio-ffmpeg or system ffmpeg)")

    raw_s = float(start_s)
    raw_d = float(duration_s)
    start_s = max(0.0, raw_s) if math.isfinite(raw_s) else 0.0
    duration_s = max(0.1, raw_d) if math.isfinite(raw_d) else 10.0
    track_idx = max(0, int(audio_track_index))

    orig_file_path = file_path
    stream_mgr = None
    is_stream = False
    if orig_file_path and "://" in orig_file_path:
        from .stream import StreamManager

        if StreamManager.is_stream_url(orig_file_path):
            stream_mgr = StreamManager
            is_stream = True
    max_wait_s = max(45.0, duration_s * 3.0)

    creationflags = 0
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    max_tries = 2 if is_stream else 1
    for attempt in range(max_tries):
        resolved_hdrs: dict[str, str] = {}
        if is_stream and stream_mgr is not None:
            res_fn = getattr(stream_mgr, "resolve_audio_source", None)
            if callable(res_fn) and getattr(res_fn, "__qualname__", "") != "StreamManager.resolve_audio_source":
                resolved_path = res_fn(orig_file_path)
            else:
                resolved_path, resolved_hdrs = stream_mgr.resolve_audio_source_with_headers(orig_file_path)
        else:
            resolved_path = orig_file_path
        eff_track = 0 if is_stream else track_idx

        cmd = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", f"{start_s:.3f}",
            "-t", f"{duration_s:.3f}",
        ]
        if resolved_path.startswith(("http://", "https://")):
            cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
            if resolved_hdrs:
                hdr_copy = dict(resolved_hdrs)
                ua = None
                for hk in list(hdr_copy.keys()):
                    if str(hk).lower() == "user-agent":
                        val = hdr_copy.pop(hk)
                        if ua is None and val:
                            ua = str(val)
                if ua:
                    cmd.extend(["-user_agent", ua])
                if hdr_copy:
                    hdr_blob = "".join(f"{k}: {v}\r\n" for k, v in hdr_copy.items() if k and v is not None)
                    if hdr_blob:
                        cmd.extend(["-headers", hdr_blob])
        cmd.extend([
            "-i", resolved_path,
            "-map", f"0:a:{eff_track}",
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-f", "f32le",
            "-",
        ])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        deadline = time.monotonic() + max_wait_s
        stdout_data = b""
        stderr_data = b""
        timed_out = False
        try:
            if cancel_token is not None:
                cancel_token.register_process(proc)
            while True:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                try:
                    stdout_data, stderr_data = proc.communicate(timeout=0.5)
                    break
                except TypeError:
                    # Compatibility fallback for simple test doubles without a timeout parameter.
                    stdout_data, stderr_data = proc.communicate()
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        timed_out = True
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        try:
                            stdout_data, stderr_data = proc.communicate(timeout=2.0)
                        except (subprocess.TimeoutExpired, TypeError, ValueError):
                            stdout_data, stderr_data = b"", b""
                        break
        except Exception:
            try:
                proc.kill()
                try:
                    proc.communicate(timeout=1.0)
                except (subprocess.TimeoutExpired, TypeError, ValueError):
                    pass
            except Exception:
                pass
            raise
        finally:
            if cancel_token is not None:
                cancel_token.unregister_process(proc)
            for pipe in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
                if pipe is not None:
                    try:
                        pipe.close()
                    except (OSError, ValueError):
                        pass
            poll_fn = getattr(proc, "poll", None)
            wait_fn = getattr(proc, "wait", None)
            if callable(poll_fn) and callable(wait_fn) and poll_fn() is None:
                try:
                    wait_fn(timeout=1.0)
                except Exception:
                    pass

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        if timed_out:
            if is_stream and attempt == 0 and stream_mgr is not None:
                logger.warning("ffmpeg stream slice timed out; refreshing stream URL and retrying once.")
                stream_mgr.invalidate_cache(orig_file_path)
                continue
            raise RuntimeError(f"ffmpeg timed out after {max_wait_s:.0f}s extracting slice at {start_s:.1f}s")

        if proc.returncode != 0:
            err_msg = stderr_data.decode("utf-8", errors="replace").strip()
            if (
                is_stream
                and attempt == 0
                and stream_mgr is not None
                and any(tok in err_msg for tok in ("403", "404", "410", "Forbidden", "HTTP error", "Server returned"))
            ):
                logger.warning("Stream audio URL expired/failed (%s); refreshing and retrying once.", err_msg[:120])
                stream_mgr.invalidate_cache(orig_file_path)
                continue
            raise RuntimeError(f"ffmpeg failed (code {proc.returncode}): {err_msg}")

        if not stdout_data:
            return np.zeros(0, dtype=np.float32)

        # Ensure multiple of 4 bytes for float32
        usable = (len(stdout_data) // 4) * 4
        return np.frombuffer(stdout_data[:usable], dtype=np.float32).copy()

    return np.zeros(0, dtype=np.float32)


def has_audible_signal(
    pcm: np.ndarray,
    min_rms: float = 0.0012,
    min_peak: float = 0.015,
) -> bool:
    """Return True if float32 mono PCM contains audible energy above digital silence."""
    import numpy as np

    if pcm.size < 400:
        return False
    arr = pcm if pcm.dtype == np.float32 else pcm.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr)))
    if peak < min_peak:
        return False
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    return rms >= min_rms or peak >= (min_peak * 2.5)
