"""Regression tests for zero-drop TTS queue transport, completion guards, and adaptive Edge pacing."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from PySide6.QtCore import QCoreApplication

from livedub.config import AppConfig
from livedub.dub import pipeline as pipe_mod
from livedub.dub.audio_extract import compute_file_fingerprint
from livedub.dub.cache import CacheManager, make_dub_state_key
from livedub.dub.timeline import DubSegment, DubTimeline
from livedub.dub.tts import AutoTTSProvider, EdgeTTSProvider, _split_tts_clauses
from livedub.utils.cancel import CancellationToken


def _make_cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.dub.target_language = "bn"
    cfg.dub.source_language = "en"
    cfg.dub.startup_window_seconds = 20
    cfg.dub.buffer_seconds = 90
    cfg.dub.max_audio_speed = 1.40
    cfg.dub.min_audio_speed = 0.95
    cfg.dub.max_video_speed = 1.50
    cfg.translate.provider = "ai"
    cfg.tts.engine = "edge"
    cfg.tts.voice = "bn-BD-PradeepNeural"
    cfg.tts.rate = "+0%"
    cfg.tts.concurrency = 3
    return cfg


def test_put_stop_safe_never_evicts_live_queued_work():
    # 1. Unbounded queue always appends _STOP in O(1) without touching items
    uq: queue.Queue[object] = queue.Queue()
    stop = object()
    for i in range(6):
        uq.put_nowait(f"chunk-{i}")
    pipe_mod._put_stop_safe(uq, stop, lambda: False)
    drained = [uq.get_nowait() for _ in range(7)]
    assert drained == [f"chunk-{i}" for i in range(6)] + [stop]

    # 2. Bounded queue blocks until consumer drains when NOT stale (0 drops)
    bq: queue.Queue[object] = queue.Queue(maxsize=2)
    bq.put_nowait("c0")
    bq.put_nowait("c1")
    seen: list[object] = []

    def _consumer() -> None:
        time.sleep(0.28)  # > old 0.2s eviction timeout
        while True:
            item = bq.get(timeout=2.0)
            seen.append(item)
            if item is stop:
                return

    th = threading.Thread(target=_consumer, daemon=True)
    th.start()
    pipe_mod._put_stop_safe(bq, stop, lambda: False)
    th.join(timeout=3.0)
    assert seen == ["c0", "c1", stop]

    # 3. Bounded queue may unblock shutdown only when explicitly stale/cancelled
    sq: queue.Queue[object] = queue.Queue(maxsize=1)
    sq.put_nowait("stale-item")
    pipe_mod._put_stop_safe(sq, stop, lambda: True)
    assert sq.get_nowait() is stop


def test_start_trans_tts_stages_never_drops_chunks_when_tts_is_slow(tmp_path: Path):
    """Reproduces the Udemy bug: >4 sub-chunks with slow TTS (>0.2s) must deliver 100% of segments."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg()
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()
    edge = EdgeTTSProvider(concurrency=1)
    pipe = pipe_mod.DubPipeline(cfg, cache, edge, tl, tmp_path / "models")
    try:
        tok = CancellationToken(1)
        with pipe._lock:
            pipe._generation = 1
            pipe._cancel_token = tok
            pipe._duration = 200.0
            pipe._file_path = str(tmp_path / "video.mp4")

        # 24 segments split into two AI batches (14 + 10) -> 6 chunks of 4 (> old maxsize=4)
        segs = [
            DubSegment(
                id=tl.allocate_id(),
                src_start=float(i * 4),
                src_end=float(i * 4 + 3.5),
                src_text=f"Sentence number {i}.",
                dst_text=f"বাক্য নম্বর {i}।",
                status="translated",
            )
            for i in range(24)
        ]
        tl.add_segments(segs)

        synthesized: list[int] = []
        synth_lock = threading.Lock()

        def _slow_prepare(seg, _target, _gen, _token, **_kw):
            # Simulate realistic EdgeTTS latency > old 0.2s _put_stop_safe timeout
            time.sleep(0.08 if seg.id > 4 else 0.30)
            with synth_lock:
                synthesized.append(seg.id)
            return pipe_mod._TTSSynthOutcome(
                seg=seg,
                new_status="ready",
                clip_key=f"k-{seg.id}",
                clip_bytes=b"tiny-audio",
                clip_duration=1.5,
                clip_rate="+0%",
                coverage_span=(seg.src_start, seg.src_end),
            )

        pipe._prepare_segment_tts = _slow_prepare  # type: ignore[method-assign]
        err_pool = pipe_mod._TTSErrorPool(pipe, 1, tok)
        rctx = pipe_mod._RangeTranslateContext()
        tq, _ttsq, stop, trans_th, tts_th = pipe._start_trans_tts_stages(
            1, tok, rctx, err_pool, is_forward=True, thread_tag="test"
        )
        tq.put_nowait((segs[:14], "en", 0.0, 55.5, False, [], None, True))
        tq.put_nowait((segs[14:], "en", 55.5, 95.5, False, [], None, True))
        tq.put_nowait(stop)

        trans_th.join(timeout=10.0)
        tts_th.join(timeout=10.0)
        assert not trans_th.is_alive()
        assert not tts_th.is_alive()
        assert sorted(synthesized) == [s.id for s in segs]
        assert all(s.status == "ready" for s in segs)
    finally:
        pipe.shutdown()
        edge.shutdown()
        cache.close()


def test_finalize_save_and_export_block_incomplete_or_failed_speech(tmp_path: Path, monkeypatch):
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg()
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()
    edge = EdgeTTSProvider(concurrency=1)
    pipe = pipe_mod.DubPipeline(cfg, cache, edge, tl, tmp_path / "models")
    media = tmp_path / "lecture.mp4"
    media.write_bytes(b"video")
    sidecar = tmp_path / "lecture.dub"
    export_calls: list[int] = []
    monkeypatch.setattr(
        pipe_mod,
        "export_dub_opus",
        lambda *_a, **_kw: (export_calls.append(1), True)[1],
    )
    try:
        tok = CancellationToken(1)
        fp = compute_file_fingerprint(str(media))
        with pipe._lock:
            pipe._generation = 1
            pipe._cancel_token = tok
            pipe._file_path = str(media)
            pipe._file_fingerprint = fp
            pipe._duration = 30.0
            pipe._state_owner_key = pipe._compute_owner_key(fp, 0)

        s0 = DubSegment(
            id=tl.allocate_id(), src_start=0.0, src_end=5.0,
            src_text="Hello", dst_text="হ্যালো", status="ready",
            clip_key="k0", clip_bytes=b"abc", clip_duration=1.2,
        )
        s1 = DubSegment(
            id=tl.allocate_id(), src_start=5.0, src_end=10.0,
            src_text="Missing", dst_text="মিসিং", status="translated",
        )
        s_music = DubSegment(
            id=tl.allocate_id(), src_start=10.0, src_end=12.0,
            src_text="[Music]", dst_text="", status="failed",
        )
        tl.add_segments([s0, s1, s_music])
        pipe._coverage.add_interval(0.0, 30.0)
        tl.mark_asr_window_done(30.0, True)

        pipe._finalize_sidecar_and_export(1, tok, sidecar)
        assert pipe._loaded_state_complete is False
        assert export_calls == []
        saved_incomplete = cache.get_dub_state(make_dub_state_key(*pipe._state_owner_key))
        assert saved_incomplete is not None and saved_incomplete["complete"] is False

        # Even direct _maybe_export_dub_audio must refuse while s1 is still translated
        pipe._maybe_export_dub_audio(1, tok)
        assert export_calls == []

        # Non-sound-tag failed speech must also block complete=True & export
        s1.status = "failed"
        pipe._finalize_sidecar_and_export(1, tok, sidecar)
        assert pipe._loaded_state_complete is False
        assert export_calls == []

        # Once s1 becomes ready (leaving only [Music] failed), finalize completes & exports
        s1.status = "ready"
        s1.clip_key = "k1"
        s1.clip_bytes = b"def"
        s1.clip_duration = 1.5
        pipe._finalize_sidecar_and_export(1, tok, sidecar)
        assert pipe._loaded_state_complete is True
        assert export_calls == [1]
    finally:
        pipe.shutdown()
        edge.shutdown()
        cache.close()


def test_restore_and_corrupt_check_auto_heal_complete_state_with_translated_gap(tmp_path: Path):
    """Exact Udemy DB fingerprint (complete=True with 4 translated segs) must self-heal on reopen."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg()
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()
    edge = EdgeTTSProvider(concurrency=1)
    pipe = pipe_mod.DubPipeline(cfg, cache, edge, tl, tmp_path / "models")
    media = tmp_path / "udemy.mp4"
    media.write_bytes(b"video-bytes")
    fake_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x22TSSE" + (b"\x00" * 600)
    try:
        cache.put_tts_bytes("k_ok0", fake_mp3, 4.0)
        cache.put_tts_bytes("k_ok1", fake_mp3, 4.0)
        fp = compute_file_fingerprint(str(media))
        owner = pipe._compute_owner_key(fp, 0)
        payload = {
            "version": 1,
            "complete": True,
            "duration": 200.9,
            "target_language": "bn",
            "source_language_cfg": "en",
            "asr_covered_intervals": [[0.0, 200.9]],
            "translated_intervals": [[0.0, 200.9]],
            "covered_intervals": [[0.0, 141.54], [151.38, 200.9]],
            "segments": [
                {"src_start": 136.1, "src_end": 141.54, "src_text": "Before", "dst_text": "আগে।", "status": "ready", "clip_key": "k_ok0", "clip_duration": 4.0},
                {"src_start": 141.84, "src_end": 143.62, "src_text": "Gap1", "dst_text": "এবার আপনি পারবেন।", "status": "translated"},
                {"src_start": 143.94, "src_end": 144.76, "src_text": "Gap2", "dst_text": "এটা নির্ভর করে।", "status": "translated"},
                {"src_start": 151.48, "src_end": 157.28, "src_text": "After", "dst_text": "পরে।", "status": "ready", "clip_key": "k_ok1", "clip_duration": 4.0},
            ],
        }
        cache.put_dub_state(make_dub_state_key(*owner), payload)
        assert pipe.has_corrupt_saved_clips(str(media), 200.9, 0) is True
        with pipe._lock:
            assert pipe._restore_state_from_dict_locked(payload, 0.0) is True
            assert pipe._loaded_state_complete is False
    finally:
        pipe.shutdown()
        edge.shutdown()
        cache.close()


def test_ordered_sliding_window_on_error_does_not_halt_remaining_items():
    from concurrent.futures import ThreadPoolExecutor

    committed: list[int] = []
    errored: list[tuple[int, str]] = []

    def _worker(x: int) -> int:
        if x == 1:
            raise RuntimeError("boom-1")
        return x * 10

    with ThreadPoolExecutor(max_workers=3) as ex:
        win = pipe_mod._OrderedSlidingWindow(
            ex,
            3,
            _worker,
            lambda _seq, _item, res: committed.append(res),
            lambda: False,
            on_error_fn=lambda _seq, item, err: errored.append((item, str(err))),
        )
        for i in range(4):
            assert win.submit(i) is True
        win.drain()
        assert win.fatal_exception is None
        assert committed == [0, 20, 30]
        assert errored == [(1, "boom-1")]


def test_edge_tts_adaptive_aimd_and_bengali_clause_split_and_rate_cap(tmp_path: Path):
    edge = EdgeTTSProvider(concurrency=3)
    try:
        # Healthy baseline: full concurrency + compact gap
        assert edge._effective_concurrency() == 3
        assert edge._cur_gap_s == edge._MIN_CONNECT_GAP_S

        # 1 transient drop -> calm to 2 concurrent + wider gap
        edge._record_edge_outcome(False, is_drop_or_limit=True)
        assert edge._effective_concurrency() == 2
        assert edge._cur_gap_s >= 0.45

        # Burst (2+ drops) -> calm sequential mode (1 concurrent)
        edge._record_edge_outcome(False, is_drop_or_limit=True)
        assert edge._effective_concurrency() == 1
        assert edge._cur_gap_s > 0.45

        # 3 clean successes restore full speed cleanly (no permanent bottleneck)
        edge._record_edge_outcome(True)
        edge._record_edge_outcome(True)
        edge._record_edge_outcome(True)
        assert edge._effective_concurrency() == 3
        assert edge._cur_gap_s == edge._MIN_CONNECT_GAP_S

        # Normal ~85-char Bengali sentence (>220 UTF-8 bytes) must NOT be over-split by old 200-byte cap
        bn_line = "এবার কিছু কিছু ক্ষেত্রে আপনি লেকচারগুলো অফলাইনে দেখার জন্য খুব সহজেই ডাউনলোড করতে পারবেন।"
        assert len(bn_line.encode("utf-8")) > 220
        assert _split_tts_clauses(bn_line) == []

        # Adaptive rate caps EdgeTTS SSML requests at +40% (avoids +48%/+50% drop cliff)
        auto = AutoTTSProvider(edge, tmp_path / "models")
        fast_txt = "একটি খুব লম্বা বাক্য যা অনেকগুলো শব্দ নিয়ে গঠিত এবং দ্রুত বলার চেষ্টা করা হচ্ছে।"
        capped = auto.estimate_adaptive_rate(
            fast_txt,
            target_duration_s=2.0,
            base_rate="+0%",
            voice_key="bn-BD-PradeepNeural",
            min_audio_speed=0.95,
            max_audio_speed=1.60,
            max_video_speed=1.50,
        )
        assert int(capped.rstrip("%")) == 40
    finally:
        edge.shutdown()
