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
