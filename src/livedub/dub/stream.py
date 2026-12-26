"""YouTube and network stream resolver, HTTP verifier, and audio cache manager."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..paths import AppPaths
from ..utils.net import apply_ssl_env_for_windows, get_ca_bundle

logger = logging.getLogger(__name__)

_DIRECT_MEDIA_EXTS = {
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".avi",
    ".m4v",
    ".ts",
    ".m2ts",
    ".m3u8",
    ".mpd",
    ".mp3",
    ".m4a",
    ".opus",
    ".ogg",
    ".flac",
    ".wav",
    ".aac",
}

_YOUTUBE_HOSTS = (
    "youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "music.youtube.com",
)


@dataclass(slots=True)
class PlaybackStream:
    """Resolved media stream ready for libmpv playback."""

    source_url: str
    video_url: str
    audio_url: str | None = None
    title: str = ""
    duration: float = 0.0
    http_headers: dict[str, str] = field(default_factory=dict)
    is_resolved: bool = True
    audio_stream_url: str | None = None


def _build_ssl_context() -> ssl.SSLContext | None:
    ca = get_ca_bundle()
    if ca:
        try:
            return ssl.create_default_context(cafile=ca)
        except Exception:
            pass
    return None


class StreamManager:
    """Manages YouTube/web stream extraction, probing, and sidecar persistence."""

    _playback_cache: dict[tuple[str, int], tuple[float, PlaybackStream]] = {}
    _cache_lock = threading.Lock()
    _CACHE_TTL_S = 180.0

    @classmethod
    def invalidate_cache(cls, url: str) -> None:
        """Remove cached resolved stream URLs for `url` (e.g. after expired 403/410)."""
        with cls._cache_lock:
            for key in [k for k in cls._playback_cache if k[0] == url]:
                cls._playback_cache.pop(key, None)

    @staticmethod
    def is_stream_url(url: str) -> bool:
        return bool(url and "://" in url)

    @staticmethod
    def is_youtube_url(url: str) -> bool:
        if not url or "://" not in url:
            return False
        try:
            host = (urllib.parse.urlsplit(url).hostname or "").lower()
        except Exception:
            return False
        return any(host == h or host.endswith(f".{h}") for h in _YOUTUBE_HOSTS)

    @classmethod
    def needs_extraction(cls, url: str) -> bool:
        """Return True if the URL should be resolved via yt-dlp before passing to mpv."""
        if not cls.is_stream_url(url):
            return False
        if cls.is_youtube_url(url):
            return True
        try:
            path = urllib.parse.urlsplit(url).path.lower()
            ext = Path(path).suffix
            if ext in _DIRECT_MEDIA_EXTS:
                return False
        except Exception:
            pass
        return True

    @staticmethod
    def get_stream_id(url: str) -> str:
        """Extract clean identifier (e.g. youtube_VIDEOID) or sha256 hash."""
        if StreamManager.is_youtube_url(url):
            yt_match = re.search(
                r"(?:[?&]v=|youtu\.be/|/embed/|/shorts/|/live/|/v/)([0-9A-Za-z_-]{11})",
                url,
            )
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
        for ext in ("webm", "m4a", "opus", "mp3", "ogg", "mp4", "mkv", "wav"):
            candidate = sdir / f"{sid}.{ext}"
            if candidate.exists() and candidate.stat().st_size > 10000:
                return candidate
        return None

    @staticmethod
    def _find_deno_bin() -> str | None:
        try:
            import deno

            deno_path = Path(deno.find_deno_bin())
            if deno_path.exists():
                return str(deno_path)
        except Exception:
            pass
        return shutil.which("deno")

    @classmethod
    def _ensure_runtime_env(cls) -> str | None:
        apply_ssl_env_for_windows()
        deno_bin = cls._find_deno_bin()
        dirs_to_add: list[str] = []
        try:
            dirs_to_add.append(str(Path(sys.executable).resolve().parent))
        except Exception:
            pass
        if deno_bin:
            dirs_to_add.append(str(Path(deno_bin).resolve().parent))
        cur_path = os.environ.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        changed = False
        for d in reversed(dirs_to_add):
            if d and d not in parts:
                parts.insert(0, d)
                changed = True
        if changed:
            os.environ["PATH"] = os.pathsep.join(parts)
        return deno_bin

    @classmethod
    def _base_ytdlp_opts(cls, *, timeout_s: float = 15.0) -> dict[str, Any]:
        deno_bin = cls._ensure_runtime_env()
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "ignore_no_formats_error": True,
            "socket_timeout": max(5.0, float(timeout_s)),
        }
        if deno_bin:
            opts["js_runtimes"] = {"deno": {"path": deno_bin}}
        return opts

    @staticmethod
    def _probe_url(
        url: str,
        http_headers: dict[str, str] | None = None,
        *,
        is_m3u8: bool = False,
        timeout_s: float = 6.0,
    ) -> bool:
        """Verify stream URL actually returns playable data (not HTTP 403/404)."""
        if not url or "://" not in url:
            return False
        hdrs = dict(http_headers or {})
        hdrs.setdefault(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        )
        ctx = _build_ssl_context()

        def _attempt(send_headers: dict[str, str]) -> bool:
            req = urllib.request.Request(url, headers=send_headers)
            with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
                status = getattr(resp, "status", 200)
                if status and int(status) >= 400:
                    return False
                chunk = resp.read(512)
                if is_m3u8 and chunk and b"#EXTM3U" not in chunk and b"<html" in chunk.lower():
                    return False
                return len(chunk) > 0 or int(status) in (200, 206)

        try:
            probe_hdrs = dict(hdrs)
            if not is_m3u8:
                probe_hdrs["Range"] = "bytes=0-1023"
            return _attempt(probe_hdrs)
        except urllib.error.HTTPError as exc:
            if not is_m3u8 and exc.code == 416:
                try:
                    return _attempt(hdrs)
                except Exception:
                    return False
            return False
        except Exception:
            return False

    @staticmethod
    def _lang_score(fmt: dict[str, Any], video_lang: str) -> tuple[int, int, int]:
        lp = fmt.get("language_preference")
        lp_val = int(lp) if isinstance(lp, (int, float)) else 0
        note = str(fmt.get("format_note") or "").lower()
        orig = 1 if "original" in note else 0
        fmt_lang = str(fmt.get("language") or "").lower()
        match_lang = 1 if (video_lang and fmt_lang == video_lang.lower()) else 0
        return (lp_val, orig, match_lang)

    @classmethod
    def _unwrap_info(cls, info: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(info, dict):
            return None
        if info.get("_type") == "playlist" and info.get("entries"):
            for entry in info["entries"]:
                if isinstance(entry, dict):
                    return entry
            return None
        return info

    @classmethod
    def _pick_playable_stream(
        cls,
        info: dict[str, Any],
        source_url: str,
        *,
        max_height: int = 1080,
    ) -> PlaybackStream | None:
        title = str(info.get("title") or "")
        duration = float(info.get("duration") or 0.0)
        video_lang = str(info.get("language") or "")
        formats = [
            f
            for f in (info.get("formats") or [])
            if isinstance(f, dict)
            and f.get("url")
            and not f.get("has_drm")
            and (f.get("ext") or "") != "mhtml"
            and (f.get("protocol") or "") != "mhtml"
        ]

        def _is_hls(f: dict[str, Any]) -> bool:
            return "m3u8" in str(f.get("protocol") or "")

        def _height_rank(h: int) -> tuple[int, int]:
            if h <= max_height:
                return (1, h)
            return (0, max_height - (h - max_height))

        # 1. Prefer muxed formats (single HLS/HTTPS stream — zero A/V sync drift in libmpv)
        muxed = [
            f
            for f in formats
            if f.get("vcodec") not in (None, "none") and f.get("acodec") not in (None, "none")
        ]
        muxed.sort(
            key=lambda f: (
                1 if _is_hls(f) else 0,
                cls._lang_score(f, video_lang),
                _height_rank(int(f.get("height") or 0)),
                1 if "avc1" in str(f.get("vcodec") or "").lower() else 0,
                float(f.get("tbr") or 0.0),
            ),
            reverse=True,
        )

        # Find a lightweight verified stream URL for dubbing fallback if needed
        verified_muxed: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for f in muxed:
            furl = str(f["url"])
            if furl in seen_urls:
                continue
            seen_urls.add(furl)
            if len(seen_urls) > 15:
                break
            hdrs = dict(f.get("http_headers") or info.get("http_headers") or {})
            if cls._probe_url(furl, hdrs, is_m3u8=_is_hls(f)):
                verified_muxed.append(f)
                break

        if verified_muxed:
            best = verified_muxed[0]
            best_lang = cls._lang_score(best, video_lang)
            same_lang_hls = [
                f
                for f in muxed
                if _is_hls(f) and cls._lang_score(f, video_lang) == best_lang
            ]
            low = (
                min(
                    same_lang_hls,
                    key=lambda f: (int(f.get("height") or 9999), float(f.get("tbr") or 0.0)),
                )
                if same_lang_hls
                else best
            )
            return PlaybackStream(
                source_url=source_url,
                video_url=str(best["url"]),
                audio_url=None,
                title=title,
                duration=duration,
                http_headers=dict(best.get("http_headers") or info.get("http_headers") or {}),
                is_resolved=True,
                audio_stream_url=str(low["url"]) if _is_hls(low) else str(best["url"]),
            )

        # 2. Split DASH / HLS video-only + verified audio-only fallback
        vonly = [
            f
            for f in formats
            if f.get("vcodec") not in (None, "none") and f.get("acodec") in (None, "none")
        ]
        aonly = [
            f
            for f in formats
            if f.get("vcodec") in (None, "none") and f.get("acodec") not in (None, "none")
        ]
        if vonly and aonly:
            vonly.sort(
                key=lambda f: (
                    1 if _is_hls(f) else 0,
                    _height_rank(int(f.get("height") or 0)),
                    1 if "avc1" in str(f.get("vcodec") or "").lower() else 0,
                    float(f.get("tbr") or 0.0),
                ),
                reverse=True,
            )
            aonly.sort(
                key=lambda f: (
                    cls._lang_score(f, video_lang),
                    1 if _is_hls(f) else 0,
                    1 if str(f.get("ext") or "") in ("m4a", "mp4") else 0,
                    float(f.get("abr") or f.get("tbr") or 0.0),
                ),
                reverse=True,
            )
            chosen_v: dict[str, Any] | None = None
            seen_v: set[str] = set()
            for idx, vf in enumerate(vonly):
                vurl = str(vf["url"])
                if vurl in seen_v:
                    continue
                seen_v.add(vurl)
                if len(seen_v) > 10:
                    break
                hdrs = dict(vf.get("http_headers") or info.get("http_headers") or {})
                if cls._probe_url(vurl, hdrs, is_m3u8=_is_hls(vf)):
                    chosen_v = vf
                    break
                logger.debug("Skipped unplayable video format #%d %s", idx, vf.get("format_id"))
            chosen_a: dict[str, Any] | None = None
            if chosen_v is not None:
                seen_a: set[str] = set()
                for idx, af in enumerate(aonly):
                    aurl = str(af["url"])
                    if aurl in seen_a:
                        continue
                    seen_a.add(aurl)
                    if len(seen_a) > 15:
                        break
                    hdrs = dict(af.get("http_headers") or info.get("http_headers") or {})
                    if cls._probe_url(aurl, hdrs, is_m3u8=_is_hls(af)):
                        chosen_a = af
                        break
                    logger.debug("Skipped unplayable audio format #%d %s", idx, af.get("format_id"))
            if chosen_v is not None and chosen_a is not None:
                merged_hdrs = dict(info.get("http_headers") or {})
                merged_hdrs.update(chosen_a.get("http_headers") or {})
                merged_hdrs.update(chosen_v.get("http_headers") or {})
                return PlaybackStream(
                    source_url=source_url,
                    video_url=str(chosen_v["url"]),
                    audio_url=str(chosen_a["url"]),
                    title=title,
                    duration=duration,
                    http_headers=merged_hdrs,
                    is_resolved=True,
                    audio_stream_url=str(chosen_a["url"]),
                )

        # 3. Direct top-level URL (non-YouTube extractors)
        direct_url = str(info.get("url") or "")
        if direct_url:
            hdrs = dict(info.get("http_headers") or {})
            if cls._probe_url(direct_url, hdrs, is_m3u8="m3u8" in direct_url.lower()):
                return PlaybackStream(
                    source_url=source_url,
                    video_url=direct_url,
                    audio_url=None,
                    title=title,
                    duration=duration,
                    http_headers=hdrs,
                    is_resolved=True,
                    audio_stream_url=direct_url,
                )
        return None

    @classmethod
    def resolve_playback_source(
        cls,
        url: str,
        *,
        max_height: int = 1080,
        timeout_s: float = 20.0,
    ) -> PlaybackStream:
        """Resolve YouTube / web URL to a live-probed playable stream for libmpv."""
        if not cls.is_stream_url(url) or not cls.needs_extraction(url):
            return PlaybackStream(
                source_url=url,
                video_url=url,
                is_resolved=False,
                audio_stream_url=url,
            )

        cache_key = (url, int(max_height))
        with cls._cache_lock:
            cached = cls._playback_cache.get(cache_key)
        if cached is not None:
            ts, stream = cached
            if (time.monotonic() - ts) < cls._CACHE_TTL_S:
                vid_is_hls = ("m3u8" in stream.video_url.lower()) or ("/hls_playlist" in stream.video_url.lower())
                if cls._probe_url(stream.video_url, stream.http_headers, is_m3u8=vid_is_hls):
                    if not stream.audio_url or cls._probe_url(
                        stream.audio_url,
                        stream.http_headers,
                        is_m3u8=("m3u8" in stream.audio_url.lower()) or ("/hls_playlist" in stream.audio_url.lower()),
                    ):
                        return stream
            with cls._cache_lock:
                cur = cls._playback_cache.get(cache_key)
                if cur is not None and cur[1] is stream:
                    cls._playback_cache.pop(cache_key, None)

        try:
            import yt_dlp
        except Exception as exc:
            raise RuntimeError(f"yt-dlp is not available: {exc}") from exc

        if cls.is_youtube_url(url):
            # Ordered client strategies:
            # 1) web_embedded: muxed m3u8 HLS up to 1080p, immune to HTTPS 403/PO-token blocks
            # 2) web_safari: HLS fallback if embed is disabled
            # 3) default / android_vr+mweb+web: JS-challenge-solved DASH & mobile fallbacks
            client_cascade: list[list[str] | None] = [
                ["web_embedded"],
                ["web_safari"],
                None,
                ["android_vr", "mweb", "web"],
            ]
        else:
            client_cascade = [None]

        last_err = "No playable video/audio stream returned by extractor"
        for clients in client_cascade:
            opts = cls._base_ytdlp_opts(timeout_s=timeout_s)
            if clients is not None:
                opts["extractor_args"] = {"youtube": {"player_client": clients}}
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    raw_info = ydl.extract_info(url, download=False)
                info = cls._unwrap_info(raw_info)
                if info is None:
                    continue
                picked = cls._pick_playable_stream(info, url, max_height=max_height)
                if picked is not None:
                    with cls._cache_lock:
                        cls._playback_cache[cache_key] = (time.monotonic(), picked)
                    logger.info(
                        "Resolved %s via client=%s (%s)",
                        cls.get_stream_id(url),
                        clients or ["default"],
                        "split" if picked.audio_url else "muxed",
                    )
                    return picked
            except Exception as exc:
                last_err = str(exc)
                logger.debug("Extractor client %s failed for %s: %s", clients, url, exc)

        raise RuntimeError(f"Could not resolve playable stream for URL: {last_err}")

    @classmethod
    def resolve_audio_source(cls, url: str, timeout_s: float = 45.0) -> str:
        """
        Return a cached local audio file path if present, otherwise return a
        fast-seekable live-verified audio/HLS stream URL for ffmpeg / Whisper.
        """
        resolved_url, _hdrs = cls.resolve_audio_source_with_headers(url, timeout_s=timeout_s)
        return resolved_url

    @classmethod
    def resolve_audio_source_with_headers(
        cls, url: str, timeout_s: float = 45.0
    ) -> tuple[str, dict[str, str]]:
        """Return `(resolved_url_or_path, http_headers)` for ffmpeg / Whisper."""
        if not cls.is_stream_url(url):
            return url, {}

        cached = cls.find_cached_audio_file(url)
        if cached:
            logger.debug("Using cached stream audio: %s", cached)
            return str(cached), {}

        # Fast-path: reuse already-resolved PlaybackStream from video open (0ms overhead)
        now = time.monotonic()
        with cls._cache_lock:
            cache_items = list(cls._playback_cache.items())
        for (cu, _mh), (ts, pstream) in cache_items:
            if cu == url and (now - ts) < cls._CACHE_TTL_S:
                candidate = pstream.audio_stream_url or pstream.audio_url or pstream.video_url
                if candidate and "://" in candidate:
                    return candidate, dict(pstream.http_headers or {})

        # Resolve lightweight same-language HLS / verified audio URL cleanly (~1-3s, no upfront download hang)
        try:
            resolved = cls.resolve_playback_source(
                url, max_height=360, timeout_s=min(20.0, timeout_s)
            )
            candidate = resolved.audio_stream_url or resolved.audio_url or resolved.video_url
            if candidate and "://" in candidate:
                return candidate, dict(resolved.http_headers or {})
        except Exception as exc:
            logger.debug("resolve_playback_source failed for audio (%s): %s", url, exc)

        # Secondary fallback: inspect verified audio-only stream via yt-dlp Python API
        try:
            import yt_dlp

            base_opts = cls._base_ytdlp_opts(timeout_s=min(20.0, timeout_s))
            with yt_dlp.YoutubeDL(base_opts) as ydl:
                info = cls._unwrap_info(ydl.extract_info(url, download=False))

            if info:
                video_lang = str(info.get("language") or "")
                aonly = [
                    f
                    for f in (info.get("formats") or [])
                    if isinstance(f, dict)
                    and f.get("url")
                    and not f.get("has_drm")
                    and f.get("vcodec") in (None, "none")
                    and f.get("acodec") not in (None, "none")
                ]
                aonly.sort(
                    key=lambda f: (
                        cls._lang_score(f, video_lang),
                        1 if "m3u8" in str(f.get("protocol") or "") else 0,
                        1 if str(f.get("ext") or "") in ("m4a", "webm") else 0,
                        -(abs(float(f.get("abr") or 96.0) - 96.0)),
                    ),
                    reverse=True,
                )
                for af in aonly[:10]:
                    aurl = str(af["url"])
                    hdrs = dict(af.get("http_headers") or info.get("http_headers") or {})
                    is_hls = "m3u8" in str(af.get("protocol") or "")
                    if cls._probe_url(aurl, hdrs, is_m3u8=is_hls):
                        return aurl, hdrs
        except Exception as exc:
            logger.debug("yt-dlp audio fallback probe failed for %s: %s", url, exc)

        # Last-resort subprocess yt-dlp invocation
        cls._ensure_runtime_env()
        ytdl = shutil.which("yt-dlp") or shutil.which("youtube-dl")
        if ytdl:
            try:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.run(
                    [ytdl, "--no-playlist", "-f", "bestaudio/best", "-g", url],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=min(20.0, timeout_s),
                    creationflags=creationflags,
                )
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if line.startswith("http"):
                        return line, {}
            except Exception as exc:
                logger.debug("yt-dlp subprocess fallback failed: %s", exc)

        return url, {}
