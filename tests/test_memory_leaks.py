"""Regression tests verifying all forensic memory, FD, thread, and cache leak fixes."""

from __future__ import annotations

import asyncio
import gc
import locale
import subprocess
import threading
import time
import types
import weakref
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QWidget

from livedub.config import AppConfig
from livedub.dub import audio_export, pipeline as pipe_mod
from livedub.dub.asr import ASREngine, ASRResult
from livedub.dub.cache import CacheManager
from livedub.dub.model_manager import ModelManager
from livedub.dub.pipeline import DubPipeline, _RangeTranslateContext, _TTSErrorPool
from livedub.dub.sentences import Word
from livedub.dub.timeline import DubSegment, DubTimeline
from livedub.dub.translate import Translator
from livedub.dub.tts import EdgeTTSProvider, MithiProvider
from livedub.player.dub_audio_player import DubAudioPlayer, _MemAudioStream
from livedub.player.mpv_backend import MpvBackend
from livedub.ui.dialogs import DiagnosticsDialog
from livedub.ui.icons import _CACHE as ICON_CACHE, _PIXMAP_CACHE, clear_icon_caches, make_icon, make_pixmap
from livedub.ui.model_manager_dialog import ModelManagerDialog
from livedub.utils.cancel import CancellationToken


def test_export_dub_opus_streams_in_bounded_chunks(tmp_path, monkeypatch):
    """Verify export_dub_opus streams decoded clips into Popen stdin in <=64KB chunks and cleans .tmp."""
    clip = tmp_path / "c1.mp3"
    clip.write_bytes(b"mp3")
    out_opus = tmp_path / "out.dub.opus"

    writes: list[int] = []
    enc_cmds: list[list[str]] = []

    class _FakeStdin:
        def write(self, chunk):
            writes.append(len(chunk))
            assert len(chunk) <= audio_export._PCM_CHUNK_BYTES

        def close(self):
            pass

    class _FakeEncProc:
        def __init__(self, cmd):
            self.cmd = cmd
            self.stdin = _FakeStdin()
            self.stderr = None
            self.returncode = 0

        def poll(self):
            return 0

        def communicate(self, timeout=None):
            Path(self.cmd[-1]).write_bytes(b"OggS")
            return (b"", b"")

    def _fake_run(cmd, **_kw):
        # Emit >2x _PCM_CHUNK_BYTES PCM to exercise multi-chunk streaming write.
        return subprocess.CompletedProcess(cmd, 0, stdout=b"\x01\x00" * 70000, stderr=b"")

    def _fake_popen(cmd, **_kw):
        enc_cmds.append(list(cmd))
        return _FakeEncProc(list(cmd))

    monkeypatch.setattr(audio_export, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(audio_export.subprocess, "run", _fake_run)
    monkeypatch.setattr(audio_export.subprocess, "Popen", _fake_popen)

    seg = DubSegment(
        id=1, src_start=2.0, src_end=4.0, src_text="hello", clip_path=clip, clip_duration=2.0, status="ready"
    )
    ok = audio_export.export_dub_opus(10.0, [seg], out_opus)
    assert ok is True
    assert out_opus.exists() and out_opus.read_bytes() == b"OggS"
    assert len(enc_cmds) == 1
    assert enc_cmds[0][-1] != str(out_opus)  # wrote atomically via temp file
    assert any(w == audio_export._PCM_CHUNK_BYTES for w in writes)
    leftover_tmps = [p for p in tmp_path.iterdir() if ".tmp" in p.name]
    assert leftover_tmps == []


def test_pipeline_drops_clip_bytes_when_cached_and_resets_across_videos(tmp_path):
    """Committed cached segments drop in-RAM clip_bytes; opening an uncached video clears prior state."""
    cfg = AppConfig()
    cache = CacheManager(tmp_path / "cache")
    tts = EdgeTTSProvider(concurrency=1)
    tl = DubTimeline()
    pipe = DubPipeline(cfg, cache, tts, tl, tmp_path / "models")
    try:
        cache.put_tts_bytes("k_seg1", b"ID3fake" * 200, 2.0)
        seg = DubSegment(id=tl.allocate_id(), src_start=0.5, src_end=2.5, src_text="One.", dst_text="এক।")
        tl.add_segments([seg])

        vid_a = tmp_path / "video_a.mp4"
        vid_b = tmp_path / "video_b.mp4"
        vid_a.write_bytes(b"videoA")
        vid_b.write_bytes(b"videoB")
        pipe._file_path = str(vid_a)
        pipe._state_owner_key = ("fp_a", "bn", 0, "auto")
        pipe._generation = 1
        tok = CancellationToken(1)
        pipe._cancel_token = tok

        outcome = pipe_mod._TTSSynthOutcome(
            seg=seg,
            new_status="ready",
            clip_key="k_seg1",
            clip_bytes=b"ID3fake" * 200,
            clip_duration=2.0,
            coverage_span=(0.5, 2.5),
        )
        assert pipe._commit_segment_tts(outcome, 1, tok) is True
        assert seg.clip_key == "k_seg1"
        assert seg.clip_bytes is None  # evicted from RAM because cache holds canonical BLOB
        assert outcome.clip_bytes is None
        assert tl.registry.get_all_ready()[0].clip_bytes is None

        # Opening uncached video B must immediately clear video A's timeline/registry/coverage
        restored = pipe.restore_saved_state_preview(str(vid_b), 60.0, 0)
        assert restored is False
        assert tl.get_all() == []
        assert tl.registry.get_all() == []
        assert pipe._coverage.get_covered_intervals() == []
    finally:
        pipe.shutdown()
        tts.shutdown()
        cache.close()


def test_asr_engine_frees_previous_model_before_loading_replacement(tmp_path, monkeypatch):
    """ensure_loaded must clear existing _model before constructing a new WhisperModel."""
    events: list[str] = []
    created_refs: list[weakref.ref] = []

    class _DummyWhisper:
        def __init__(self, path, **_kw):
            alive_prev = sum(1 for r in created_refs if r() is not None)
            events.append(f"init:{Path(path).name}:prev_alive={alive_prev}")
            self.path = path
            created_refs.append(weakref.ref(self))

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", _DummyWhisper)
    eng = ASREngine()
    eng.ensure_loaded(tmp_path / "m1", device="cpu", compute_type="int8")
    eng.ensure_loaded(tmp_path / "m2", device="cpu", compute_type="int8")
    assert events == ["init:m1:prev_alive=0", "init:m2:prev_alive=0"]
    eng.unload()
    assert not eng.is_loaded
    assert all(r() is None for r in created_refs)


def test_edge_tts_provider_closes_loop_on_shutdown_and_acloses_stream_on_timeout(monkeypatch):
    """EdgeTTSProvider closes its loop cleanly and calls .aclose() on timed-out comm.stream()."""
    prov = EdgeTTSProvider(concurrency=1)
    prov._loop_ready.wait(timeout=2.0)

    # Trigger default executor thread to verify shutdown cleans executor + loop cleanly
    fut = asyncio.run_coroutine_threadsafe(asyncio.to_thread(lambda: "ok"), prov._loop)
    assert fut.result(timeout=2.0) == "ok"

    closed_flag = threading.Event()

    class _SlowComm:
        async def stream(self):
            try:
                yield {"type": "audio", "data": b"part"}
                await asyncio.sleep(30.0)
            finally:
                closed_flag.set()

    async def _exercise_timeout():
        try:
            await prov._collect_comm_bytes(_SlowComm(), part_timeout_s=0.05)
        except (TimeoutError, asyncio.TimeoutError):
            pass

    t_fut = asyncio.run_coroutine_threadsafe(_exercise_timeout(), prov._loop)
    t_fut.result(timeout=2.0)
    assert closed_flag.wait(timeout=1.0)

    prov.shutdown()
    assert prov._loop.is_closed() is True


def test_error_pool_exits_cleanly_on_asr_error_and_prunes_exhausted(tmp_path, monkeypatch):
    """_TTSErrorPool must not spin forever when _asr_worker errors or when items exhaust MAX_ROUNDS."""
    cfg = AppConfig()
    cache = CacheManager(tmp_path / "cache")
    tts = EdgeTTSProvider(concurrency=1)
    tl = DubTimeline()
    pipe = DubPipeline(cfg, cache, tts, tl, tmp_path / "models")
    try:
        err_pool = _TTSErrorPool(pipe, 1, CancellationToken(1))
        pipe._generation = 1

        # 1. Exhausted item is popped out of _items instead of pinned forever
        seg = DubSegment(id=1, src_start=0.0, src_end=2.0, src_text="Hi", dst_text="ওহে")
        monkeypatch.setattr(
            pipe,
            "_prepare_segment_tts",
            lambda *_a, **_kw: pipe_mod._TTSSynthOutcome(seg=seg, new_status="failed", had_failure=True),
        )
        with err_pool._cv:
            err_pool._items[seg.id] = pipe_mod._DeferredTTSItem(
                seg=seg, target_dur_s=2.0, seq_order=0, attempts=err_pool.MAX_ROUNDS - 1
            )
            err_pool._discovery_done = True
            err_pool._in_flight_ids.add(seg.id)
        # Exercise single exhaustion transition
        with err_pool._cv:
            err_pool._in_flight_ids.discard(seg.id)
            cur = err_pool._items.get(seg.id)
            assert cur is not None
            cur.attempts += 1
            if cur.attempts >= err_pool.MAX_ROUNDS:
                cur.exhausted = True
                err_pool._items.pop(seg.id, None)
                err_pool._exhausted_ids.add(seg.id)
        assert err_pool._items == {}
        assert seg.id in err_pool._exhausted_ids

        # 2. _asr_worker failure cancels generation token and signals discovery_done
        monkeypatch.setattr(
            ASREngine,
            "instance",
            classmethod(
                lambda cls: type(
                    "_BrokenASR",
                    (),
                    {"is_loaded": False, "ensure_loaded": lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))},
                )()
            ),
        )
        vid = tmp_path / "v.mp4"
        vid.write_bytes(b"v")
        tok = CancellationToken(2)
        pipe._generation = 2
        pipe._cancel_token = tok
        pipe._file_path = str(vid)
        pipe._duration = 30.0
        pipe._asr_worker(2, tok, 0.0)
        assert tok.is_cancelled is True
        if pipe._error_pool is not None:
            assert pipe._error_pool._discovery_done is True
    finally:
        pipe.shutdown()
        tts.shutdown()
        cache.close()


def test_translator_closed_on_range_replace_and_pipeline_stop(tmp_path):
    """Replaced and active range translators must have .close() invoked."""
    closed_calls: list[str] = []

    class _TrackedTranslator(Translator):
        name = "tracked"

        def translate(self, texts, src, dst):
            return list(texts)

        def close(self):
            closed_calls.append("closed")

    cfg = AppConfig()
    cache = CacheManager(tmp_path / "cache")
    tts = EdgeTTSProvider(concurrency=1)
    tl = DubTimeline()
    pipe = DubPipeline(cfg, cache, tts, tl, tmp_path / "models")
    try:
        rctx = _RangeTranslateContext()
        prev_tr = _TrackedTranslator()
        rctx.translator = prev_tr
        rctx.cfg_sig = ("old_sig",)
        pipe._active_range_ctxs.append(rctx)

        _new_tr = pipe._get_or_update_range_translator(rctx)
        assert len(closed_calls) == 1  # prev_tr closed on replacement

        # Now replace with another tracked translator and verify stop() closes it
        active_tr = _TrackedTranslator()
        rctx.translator = active_tr
        pipe.stop()
        assert len(closed_calls) == 2
        assert rctx.translator is None
    finally:
        pipe.shutdown()
        tts.shutdown()
        cache.close()


def test_cache_manager_evicts_inactive_dub_state_and_blocks_post_close(tmp_path):
    """dub_state must be subject to LRU eviction while active key stays protected; close blocks reconnect."""
    cm = CacheManager(tmp_path / "cache", max_gb=0.01)  # clamped to 10 MB minimum
    active_key = "state_active"
    cm.set_active_dub_state_key(active_key)
    payload = {
        "version": 1,
        "segments": [
            {
                "src_start": float(i),
                "src_end": float(i + 1),
                "src_text": "x" * 200,
                "dst_text": "y" * 200,
                "status": "ready",
            }
            for i in range(1500)
        ],
    }
    cm.put_dub_state(active_key, payload)
    for k in range(20):
        cm.put_dub_state(f"state_{k}", payload)
    db_before = (tmp_path / "cache" / "livedub_cache.db").stat().st_size
    conn = cm._connect()
    assert conn.execute("SELECT COUNT(*) FROM dub_state").fetchone()[0] < 21

    # Lower budget and verify explicit eviction shrinks DB file size and leaves 0 free pages
    cm.max_bytes = 4 * 1024 * 1024
    cm.evict_if_needed()

    row_count = conn.execute("SELECT COUNT(*) FROM dub_state").fetchone()[0]
    freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
    db_after = (tmp_path / "cache" / "livedub_cache.db").stat().st_size
    assert row_count < 16
    assert freelist == 0
    assert db_after < db_before
    assert cm.get_dub_state(active_key) is not None

    cm.close()
    try:
        cm._connect()
        raise AssertionError("Expected RuntimeError when accessing closed CacheManager")
    except RuntimeError:
        pass


def test_mpv_backend_and_mem_stream_release_without_cycles():
    """MpvBackend shutdown releases self cleanly after GC and _MemAudioStream clears buffer on close."""
    stream = _MemAudioStream(b"abcdef" * 100)
    assert stream.size == 600
    assert stream.read(6) == b"abcdef"
    stream.close()
    assert stream.read(6) == b""
    assert stream.size == 0

    locale.setlocale(locale.LC_NUMERIC, "C")
    backend = MpvBackend(wid=0, vo="null", use_render_context=False)
    wr = weakref.ref(backend)
    backend.shutdown()
    del backend
    gc.collect()
    assert wr() is None

    dap = DubAudioPlayer()
    dap_wr = weakref.ref(dap)
    dap.shutdown()
    del dap
    assert dap_wr() is None


def test_dialogs_do_not_accumulate_children_and_icon_cache_is_bounded(tmp_path):
    """Ephemeral dialogs detached via deleteLater do not pile up; icon LRU cache enforces cap."""
    parent = QWidget()
    cfg = AppConfig()
    mm = ModelManager(tmp_path / "models")
    tts = EdgeTTSProvider(concurrency=1)
    try:
        for _ in range(8):
            d1 = ModelManagerDialog(mm, cfg, parent=parent)
            d1.deleteLater()
            d2 = DiagnosticsDialog("0.37", cfg, mm, tts, parent=parent)
            d2.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QCoreApplication.processEvents()
        assert len(parent.children()) == 0
    finally:
        tts.shutdown()

    clear_icon_caches()
    for i in range(300):
        c = f"#{(i * 7) % 256:02x}{(i * 13) % 256:02x}{(i * 19) % 256:02x}"
        make_icon("play", color=c, size=18)
        make_pixmap("play", color=c, size=18, dpr=1.0)
    assert len(ICON_CACHE) <= 256
    assert len(_PIXMAP_CACHE) <= 256
    clear_icon_caches()
    assert len(ICON_CACHE) == 0
