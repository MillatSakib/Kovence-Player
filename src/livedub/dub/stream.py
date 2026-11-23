"""YouTube and network stream audio resolver and cache manager."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
from pathlib import Path

from ..paths import AppPaths

logger = logging.getLogger(__name__)


class StreamManager:
    """Manages audio extraction and sidecar persistence for YouTube and remote streams."""

    @staticmethod
    def is_stream_url(url: str) -> bool:
        return bool(url and "://" in url)

    @staticmethod
    def get_stream_id(url: str) -> str:
        """Extract clean identifier (e.g. youtube_VIDEOID) or sha256 hash."""
        if any(h in url.lower() for h in ("youtube.com", "youtu.be")):
            yt_match = re.search(r"(?:v=|\/|youtu\.be\/|embed\/)([0-9A-Za-z_-]{11})", url)
            if yt_match:
                return f"youtube_{yt_match.group(1)}"
        h = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:20]
        return f"stream_{h}"

    @classmethod
    def get_stream_dir(cls) -> Path:
        p = AppPaths().cache_dir / "streams"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @classmethod
    def get_sidecar_path(cls, url: str) -> Path:
        sid = cls.get_stream_id(url)
        return cls.get_stream_dir() / f"{sid}.dub"

    @classmethod
    def get_audio_sidecar_path(cls, url: str) -> Path:
        sid = cls.get_stream_id(url)
        return cls.get_stream_dir() / f"{sid}.dub.opus"

    @classmethod
    def find_cached_audio_file(cls, url: str) -> Path | None:
        """Return path to existing cached audio file for URL if present."""
        sid = cls.get_stream_id(url)
        sdir = cls.get_stream_dir()
        for ext in ("webm", "m4a", "opus", "mp3", "ogg", "wav"):
            candidate = sdir / f"{sid}.{ext}"
            if candidate.exists() and candidate.stat().st_size > 10000:
                return candidate
        return None

    @classmethod
    def resolve_audio_source(cls, url: str, timeout_s: float = 25.0) -> str:
        """
        Resolve URL to a local audio file (preferred) or direct stream URL.
        Downloads the lightweight audio-only track using yt-dlp in ~2-4s.
        """
        if not cls.is_stream_url(url):
            return url

        cached = cls.find_cached_audio_file(url)
        if cached is not None:
            logger.info("Found cached stream audio: %s", cached)
            return str(cached)

        ytdl = shutil.which("yt-dlp") or shutil.which("youtube-dl")
        if not ytdl:
            logger.warning("yt-dlp not found on system; cannot resolve stream audio for %s", url)
            return url

        sid = cls.get_stream_id(url)
        out_template = cls.get_stream_dir() / f"{sid}.%(ext)s"

        creationflags = 0
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        # 1. Download audio track directly (audio only is small, ~3MB for 10min)
        cmd_download = [
            ytdl,
            "-f", "ba/b",
            "--no-warnings",
            "--no-playlist",
            "--no-check-certificates",
            "-o", str(out_template),
            url,
        ]
        try:
            logger.info("Fetching stream audio track via %s for %s...", Path(ytdl).name, sid)
            res = subprocess.run(
                cmd_download,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                creationflags=creationflags,
            )
            if res.returncode == 0:
                downloaded = cls.find_cached_audio_file(url)
                if downloaded:
                    logger.info("Stream audio downloaded successfully: %s", downloaded)
                    return str(downloaded)
            else:
                logger.warning("yt-dlp download returned %d: %s", res.returncode, res.stderr[:200])
        except Exception as exc:
            logger.warning("yt-dlp download failed (%s); falling back to direct stream URL", exc)

        # 2. Fallback: resolve direct audio stream URL with yt-dlp -g
        cmd_get_url = [
            ytdl,
            "-g",
            "-f", "ba/b",
            "--no-warnings",
            "--no-playlist",
            url,
        ]
        try:
            res_url = subprocess.run(
                cmd_get_url,
                capture_output=True,
                text=True,
                timeout=10.0,
                creationflags=creationflags,
            )
            if res_url.returncode == 0 and res_url.stdout.strip():
                direct_url = res_url.stdout.strip().splitlines()[0].strip()
                if direct_url.startswith("http"):
                    logger.info("Resolved direct stream URL: %s", direct_url[:80])
                    return direct_url
        except Exception as exc:
            logger.warning("yt-dlp -g failed: %s", exc)

        return url
