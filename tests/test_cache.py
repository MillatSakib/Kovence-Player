"""Unit tests for cache.py: key stability, LRU eviction, corrupt entry recovery."""

import time
from pathlib import Path

from livedub.dub.cache import (
    CacheManager,
    make_asr_key,
    make_translate_key,
    make_tts_key,
)


def test_key_stability():
    k1 = make_asr_key("fp1", "whisper-small", "en", 90, 20, 0.0)
    k2 = make_asr_key("fp1", "whisper-small", "en", 90, 20, 0.0)
    k3 = make_asr_key("fp1", "whisper-small", "fr", 90, 20, 0.0)
    assert k1 == k2
    assert k1 != k3

    assert make_translate_key("hi", "en", "bn", "google") == make_translate_key("hi", "en", "bn", "google")
    assert make_tts_key("hello", "bn-BD-NabanitaNeural", "+0%", "+0Hz", "+0%") != make_tts_key(
        "hello", "bn-BD-PradeepNeural", "+0%", "+0Hz", "+0%"
    )


def test_corrupt_tts_entry_deleted(tmp_path: Path):
    cm = CacheManager(tmp_path, max_gb=1.0)
    key = "badclip"
    p = cm.tts_clip_path(key)
    p.write_bytes(b"not-a-valid-mp3")
    assert cm.get_tts_clip(key) is None
    assert not p.exists()


def test_lru_eviction(tmp_path: Path):
    cm = CacheManager(tmp_path, max_gb=0.01)
    base_db_size = cm.get_cache_size_bytes()
    # Allow room for ~2 clips (2000 bytes) on top of the SQLite DB file
    cm.max_bytes = base_db_size + 2500

    p1 = cm.tts_clip_path("k1")
    p2 = cm.tts_clip_path("k2")
    p3 = cm.tts_clip_path("k3")
    p1.write_bytes(b"a" * 1000)
    cm.put_tts_clip("k1", p1, 1.0)
    time.sleep(0.02)
    p2.write_bytes(b"b" * 1000)
    cm.put_tts_clip("k2", p2, 1.0)
    time.sleep(0.02)
    p3.write_bytes(b"c" * 1000)
    cm.put_tts_clip("k3", p3, 1.0)

    # Oldest clip(s) should be evicted to bring size under max_bytes
    assert cm.get_cache_size_bytes() <= cm.max_bytes
    assert not p1.exists()
    assert p3.exists()


def test_no_sqlite_fd_leak_across_many_ops(tmp_path: Path):
    import os

    cm = CacheManager(tmp_path, max_gb=1.0)
    for i in range(400):
        cm.put_translation(f"src_{i}", "en", "bn", "google", f"dst_{i}")
        assert cm.get_translation(f"src_{i}", "en", "bn", "google") == f"dst_{i}"

    # Count open FDs pointing to livedub_cache.db* on Linux (/proc/self/fd)
    fd_dir = Path("/proc/self/fd")
    if fd_dir.exists():
        db_fds = []
        for entry in fd_dir.iterdir():
            try:
                target = os.readlink(entry)
                if str(tmp_path) in target and "livedub_cache.db" in target:
                    db_fds.append(target)
            except OSError:
                pass
        assert len(db_fds) <= 3
    cm.close()


def test_cache_size_uses_sqlite_index_without_dir_walk(tmp_path: Path, monkeypatch):
    cm = CacheManager(tmp_path, max_gb=1.0)
    db_only_size = cm.get_cache_size_bytes()
    assert db_only_size == cm._db_path.stat().st_size

    p1 = cm.tts_clip_path("clip1")
    p2 = cm.tts_clip_path("clip2")
    p1.write_bytes(b"x" * 600)
    p2.write_bytes(b"y" * 900)
    cm.put_tts_clip("clip1", p1, 1.0)
    cm.put_tts_clip("clip2", p2, 1.0)

    expected = cm._db_path.stat().st_size + 1500
    # Guard against accidental O(N) directory scans in get_cache_size_bytes
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda self: (_ for _ in ()).throw(AssertionError("get_cache_size_bytes must not walk tts_dir")),
    )
    assert cm.get_cache_size_bytes() == expected

    cm.clear_all()
    assert cm.get_cache_size_bytes() == cm._db_path.stat().st_size
    cm.close()
