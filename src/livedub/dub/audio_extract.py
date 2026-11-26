"""FFmpeg audio slice extraction and file fingerprinting."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..utils.cancel import CancellationToken
from .stream import StreamManager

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
    if StreamManager.is_stream_url(file_path):
        return StreamManager.get_stream_id(file_path)

    p = Path(file_path)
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

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found (install imageio-ffmpeg or system ffmpeg)")

    start_s = max(0.0, float(start_s))
    duration_s = max(0.1, float(duration_s))
    track_idx = max(0, int(audio_track_index))

    if StreamManager.is_stream_url(file_path):
        file_path = StreamManager.resolve_audio_source(file_path)
        track_idx = 0

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{start_s:.3f}",
        "-t", f"{duration_s:.3f}",
    ]
    if file_path.startswith(("http://", "https://")):
        cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
    cmd.extend([
        "-i", file_path,
        "-map", f"0:a:{track_idx}",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-f", "f32le",
        "-",
    ])

    creationflags = 0
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if cancel_token is not None:
        cancel_token.register_process(proc)

    try:
        stdout_data, stderr_data = proc.communicate()
    finally:
        if cancel_token is not None:
            cancel_token.unregister_process(proc)

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    if proc.returncode != 0:
        err_msg = stderr_data.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}): {err_msg}")

    if not stdout_data:
        return np.zeros(0, dtype=np.float32)

    # Ensure multiple of 4 bytes for float32
    usable = (len(stdout_data) // 4) * 4
    return np.frombuffer(stdout_data[:usable], dtype=np.float32).copy()
