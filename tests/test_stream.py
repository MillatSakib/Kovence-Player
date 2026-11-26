"""Unit tests for StreamManager: YouTube ID extraction, stream paths, and audio resolution."""

from pathlib import Path

from livedub.dub.stream import StreamManager


def test_is_stream_url():
    assert StreamManager.is_stream_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
    assert StreamManager.is_stream_url("http://example.com/stream.m3u8") is True
    assert StreamManager.is_stream_url("/home/user/video.mp4") is False
    assert StreamManager.is_stream_url("C:\\videos\\sample.mkv") is False
    assert StreamManager.is_stream_url("") is False


def test_get_stream_id_youtube():
    id1 = StreamManager.get_stream_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert id1 == "youtube_dQw4w9WgXcQ"

    id2 = StreamManager.get_stream_id("https://youtu.be/dQw4w9WgXcQ")
    assert id2 == "youtube_dQw4w9WgXcQ"

    id3 = StreamManager.get_stream_id("https://www.youtube.com/embed/dQw4w9WgXcQ")
    assert id3 == "youtube_dQw4w9WgXcQ"


def test_get_stream_id_generic_url():
    id1 = StreamManager.get_stream_id("https://archive.org/details/sample_video")
    assert id1.startswith("stream_")
    assert len(id1) > 10


def test_stream_sidecar_paths():
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    dub_path = StreamManager.get_sidecar_path(url)
    opus_path = StreamManager.get_audio_sidecar_path(url)

    assert dub_path.name == "youtube_dQw4w9WgXcQ.dub"
    assert opus_path.name == "youtube_dQw4w9WgXcQ.dub.opus"
    assert dub_path.parent == StreamManager.get_stream_dir()
    assert opus_path.parent == StreamManager.get_stream_dir()


def test_find_cached_audio_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(StreamManager, "get_stream_dir", classmethod(lambda cls: tmp_path))

    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert StreamManager.find_cached_audio_file(url) is None

    # Create dummy cached file (> 10KB)
    cached_file = tmp_path / "youtube_dQw4w9WgXcQ.webm"
    cached_file.write_bytes(b"0" * 12000)

    found = StreamManager.find_cached_audio_file(url)
    assert found == cached_file


def test_youtube_url_detection_and_extraction_flags():
    assert StreamManager.is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
    assert StreamManager.is_youtube_url("https://youtu.be/dQw4w9WgXcQ?t=12") is True
    assert StreamManager.is_youtube_url("https://music.youtube.com/watch?v=aircAruvnKk") is True
    assert StreamManager.is_youtube_url("https://archive.org/details/sample") is False

    assert StreamManager.get_stream_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "youtube_dQw4w9WgXcQ"
    assert StreamManager.get_stream_id("https://www.youtube.com/live/dQw4w9WgXcQ?si=abc") == "youtube_dQw4w9WgXcQ"

    assert StreamManager.needs_extraction("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
    assert StreamManager.needs_extraction("https://example.com/stream.m3u8") is False
    assert StreamManager.needs_extraction("https://cdn.example.com/video.mp4?token=123") is False
    assert StreamManager.needs_extraction("/home/user/video.mp4") is False


def test_pick_playable_stream_skips_403_and_prefers_original_hls(monkeypatch):
    info = {
        "title": "3Blue1Brown Neural Networks",
        "duration": 1120.0,
        "language": "en-US",
        "formats": [
            {
                "format_id": "18",
                "url": "https://cdn.example/fmt18_403.mp4",
                "protocol": "https",
                "vcodec": "avc1.42001E",
                "acodec": "mp4a.40.2",
                "height": 360,
                "tbr": 500,
            },
            {
                "format_id": "301-0",
                "url": "https://cdn.example/301_hi.m3u8",
                "protocol": "m3u8_native",
                "vcodec": "avc1.64002A",
                "acodec": "mp4a.40.2",
                "height": 1080,
                "language": "hi",
                "tbr": 2500,
            },
            {
                "format_id": "301-9",
                "url": "https://cdn.example/301_orig.m3u8",
                "protocol": "m3u8_native",
                "vcodec": "avc1.64002A",
                "acodec": "mp4a.40.2",
                "height": 1080,
                "language": "en-US",
                "language_preference": 10,
                "format_note": "(original)",
                "tbr": 2400,
                "http_headers": {"User-Agent": "TestUA"},
            },
        ],
    }

    probed: list[str] = []

    def fake_probe(url, hdrs=None, *, is_m3u8=False, timeout_s=6.0):
        probed.append(url)
        return "403" not in url

    monkeypatch.setattr(StreamManager, "_probe_url", staticmethod(fake_probe))
    picked = StreamManager._pick_playable_stream(info, "https://www.youtube.com/watch?v=aircAruvnKk")
    assert picked is not None
    assert picked.video_url == "https://cdn.example/301_orig.m3u8"
    assert picked.audio_url is None
    assert picked.title == "3Blue1Brown Neural Networks"
    assert picked.http_headers == {"User-Agent": "TestUA"}


def test_pick_playable_stream_split_fallback_skips_403_audio(monkeypatch):
    info = {
        "title": "Split Stream Test",
        "duration": 300.0,
        "language": "en",
        "formats": [
            {
                "format_id": "18",
                "url": "https://cdn.example/mux_403.mp4",
                "protocol": "https",
                "vcodec": "avc1",
                "acodec": "mp4a",
                "height": 360,
            },
            {
                "format_id": "312",
                "url": "https://cdn.example/v_1080.m3u8",
                "protocol": "m3u8_native",
                "vcodec": "avc1.64002A",
                "acodec": "none",
                "height": 1080,
                "tbr": 3000,
            },
            {
                "format_id": "251-7",
                "url": "https://cdn.example/a_403.webm",
                "protocol": "https",
                "vcodec": "none",
                "acodec": "opus",
                "abr": 160,
            },
            {
                "format_id": "251-6",
                "url": "https://cdn.example/a_ok.webm",
                "protocol": "https",
                "vcodec": "none",
                "acodec": "opus",
                "abr": 128,
            },
        ],
    }

    monkeypatch.setattr(
        StreamManager,
        "_probe_url",
        staticmethod(lambda url, *_args, **_kw: "403" not in url),
    )
    picked = StreamManager._pick_playable_stream(info, "https://www.youtube.com/watch?v=test1234567")
    assert picked is not None
    assert picked.video_url == "https://cdn.example/v_1080.m3u8"
    assert picked.audio_url == "https://cdn.example/a_ok.webm"


def test_resolve_playback_source_cascades_clients(monkeypatch):
    import yt_dlp

    StreamManager._playback_cache.clear()
    calls: list[list[str] | None] = []

    class FakeYDL:
        def __init__(self, opts):
            self.clients = (
                opts.get("extractor_args", {}).get("youtube", {}).get("player_client")
            )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, url, download=False):
            calls.append(self.clients)
            if self.clients == ["web_embedded"]:
                raise RuntimeError("Video unavailable (embed disabled)")
            if self.clients == ["web_safari"]:
                return {"formats": []}
            return {
                "title": "Fallback Video",
                "duration": 42.0,
                "formats": [
                    {
                        "format_id": "95",
                        "url": "https://cdn.example/fallback_720.m3u8",
                        "protocol": "m3u8_native",
                        "vcodec": "avc1",
                        "acodec": "mp4a",
                        "height": 720,
                    }
                ],
            }

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(StreamManager, "_probe_url", staticmethod(lambda *_a, **_k: True))

    res = StreamManager.resolve_playback_source("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert calls == [["web_embedded"], ["web_safari"], None]
    assert res.video_url == "https://cdn.example/fallback_720.m3u8"
    assert res.title == "Fallback Video"


def test_resolve_audio_source_falls_back_to_playback_stream_on_403(tmp_path: Path, monkeypatch):
    import yt_dlp
    from livedub.dub.stream import PlaybackStream

    StreamManager._playback_cache.clear()
    monkeypatch.setattr(StreamManager, "get_stream_dir", classmethod(lambda cls: tmp_path))

    class FakeYDL:
        def __init__(self, _opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, url, download=False):
            return {
                "duration": 100.0,
                "formats": [
                    {
                        "format_id": "140",
                        "url": "https://cdn.example/audio_403.m4a",
                        "protocol": "https",
                        "vcodec": "none",
                        "acodec": "mp4a.40.2",
                    }
                ],
            }

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(StreamManager, "_probe_url", staticmethod(lambda *_a, **_k: False))
    monkeypatch.setattr(
        StreamManager,
        "resolve_playback_source",
        classmethod(
            lambda cls, url, **_kw: PlaybackStream(
                source_url=url,
                video_url="https://cdn.example/95.m3u8",
                audio_stream_url="https://cdn.example/91_low.m3u8",
            )
        ),
    )

    out = StreamManager.resolve_audio_source("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert out == "https://cdn.example/91_low.m3u8"


def test_extract_audio_slice_forces_stream_track_zero(monkeypatch):
    from unittest.mock import MagicMock
    import livedub.dub.audio_extract as ae

    captured_cmds: list[list[str]] = []

    class FakeProc:
        returncode = 0

        def communicate(self):
            return b"\x00\x00\x00\x00", b""

    def fake_popen(cmd, **_kw):
        captured_cmds.append(cmd)
        return FakeProc()

    monkeypatch.setattr(ae, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(StreamManager, "resolve_audio_source", classmethod(lambda cls, u: "/tmp/youtube_x.m4a"))
    monkeypatch.setattr(ae.subprocess, "Popen", fake_popen)

    pcm = ae.extract_audio_slice("https://www.youtube.com/watch?v=dQw4w9WgXcQ", 0.0, 5.0, audio_track_index=3)
    assert len(pcm) == 1
    assert captured_cmds[0][captured_cmds[0].index("-map") + 1] == "0:a:0"
