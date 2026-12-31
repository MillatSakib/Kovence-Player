"""Regression tests for Model 1 (ASR forward-progress invariants) and Model 2 (EOF & playlist)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from livedub.config import AppConfig, AppPaths, load_config
from livedub.constants import is_dub_sidecar_file
from livedub.dub.asr import ASRResult
from livedub.dub.cache import CacheManager, make_asr_key
from livedub.dub.controller import SyncController
from livedub.dub.pipeline import DubPipeline
from livedub.dub.sentences import Sentence, Word, compute_window_commit
from livedub.dub.timeline import DubSegment, DubTimeline
from livedub.ui.playlist_panel import PlaylistPanel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pipeline(tmp_path: Path, cfg: AppConfig | None = None) -> tuple[DubPipeline, DubTimeline, CacheManager]:
    cfg = cfg or AppConfig()
    cfg.dub.target_language = "bn"
    cfg.dub.source_language = "en"
    cfg.dub.startup_window_seconds = 20
    cfg.dub.buffer_seconds = 90
    cfg.dub.continuous_processing = True
    cfg.translate.provider = "ai"
    cfg.asr.vad_filter = True
    cfg.asr.beam_size = 1

    cache = CacheManager(tmp_path / "cache.db", max_gb=0.1)
    timeline = DubTimeline()

    class _FakeTTS:
        def synthesize(self, *args, **kwargs):
            raise RuntimeError("unused in ASR tests")

        def synthesize_cached_bytes(self, *args, **kwargs):
            return b"OggS-fake", 1.0, "key-fake", "+0%", False

        def shutdown(self):
            pass

    pipe = DubPipeline(cfg, cache, _FakeTTS(), timeline, tmp_path / "models")
    pipe._file_path = str(tmp_path / "lesson.mp4")
    Path(pipe._file_path).write_bytes(b"\x00" * 32)
    pipe._file_fingerprint = "fp-test-123"
    pipe._duration = 120.0
    pipe._audio_track = 0
    pipe._state_owner_key = pipe._compute_owner_key(pipe._file_fingerprint, 0)
    pipe._detected_src_lang = "en"
    return pipe, timeline, cache


def _run_uncovered_with_fake_asr(
    pipe: DubPipeline,
    timeline: DubTimeline,
    fake_transcribe,
    *,
    start_t: float = 0.0,
    end_t: float = 120.0,
    translate_capture: list[list[str]] | None = None,
) -> tuple[list[tuple[float, float]], list[DubSegment]]:
    from livedub.dub.pipeline import _TTSErrorPool, _WorkUnit
    from livedub.utils.cancel import CancellationToken

    calls: list[tuple[float, float]] = []

    class _FakeASR:
        is_loaded = True

        def ensure_loaded(self, *args, **kwargs):
            pass

        def transcribe(self, pcm, time_offset=0.0, **kwargs):
            win_dur = len(pcm) / 16000.0
            calls.append((round(time_offset, 2), round(time_offset + win_dur, 2)))
            return fake_transcribe(time_offset, win_dur)

    def _fake_extract(_fp, start, dur, **_kw):
        n = max(1600, int(round(dur * 16000)))
        return np.full(n, 0.05, dtype=np.float32)

    def _fake_translate(_rctx, segs, _src_lang, _gen, _tok, **_kw):
        if translate_capture is not None:
            translate_capture.append([s.src_text for s in segs])
        return [f"bn:{s.src_text}" for s in segs]

    def _fake_synth(seg, _slot, _gen, _tok):
        seg.status = "ready"
        seg.clip_duration = max(0.5, seg.src_end - seg.src_start)
        seg.clip_bytes = b"OggS-fake"
        timeline.notify_segment_updated(seg)
        return True

    token = CancellationToken(pipe.generation)
    ep = _TTSErrorPool(pipe, pipe.generation, token)
    unit = _WorkUnit(kind="uncovered", start_t=start_t, end_t=end_t)

    try:
        with (
            patch("livedub.dub.pipeline.extract_audio_slice", side_effect=_fake_extract),
            patch("livedub.dub.pipeline.has_audible_signal", return_value=True),
            patch("livedub.dub.pipeline.ASREngine.instance", return_value=_FakeASR()),
            patch.object(pipe, "_translate_batch_only", side_effect=_fake_translate),
            patch.object(pipe, "_synthesize_one_segment", side_effect=_fake_synth),
        ):
            pipe._run_uncovered_unit(
                unit,
                start_t,
                True,
                "t0",
                [False],
                pipe.generation,
                token,
                ep,
            )
    finally:
        token.cancel()
        ep.wake()
        pipe.stop(save_state=False)
    return calls, timeline.get_all()


# ---------------------------------------------------------------------------
# Model 1: Forward-progress invariants
# ---------------------------------------------------------------------------


def test_dangling_ellipsis_extends_and_never_loops(tmp_path: Path):
    """Exact Lab #11 bug: single dangling '...' sentence must extend and advance cleanly."""
    pipe, timeline, cache = _make_pipeline(tmp_path)
    pipe._duration = 90.0

    def _fake_transcribe(offset: float, dur: float) -> ASRResult:
        if offset < 1.0 and dur < 26.0:
            # Exact reproduction: single sentence ending in dangling ellipsis ("...that this...")
            words = [
                Word("Okay", offset + 1.0, offset + 1.4),
                Word("indicating", offset + 10.0, offset + 10.8),
                Word("that", offset + 14.0, offset + 14.4),
                Word("this...", offset + 14.5, offset + dur - 0.1),
            ]
            return ASRResult(words=words, language="en", language_probability=1.0, raw_segments=[])
        if offset < 1.0:
            # After extending the window, sentence finishes cleanly with full stop.
            words = [
                Word("Okay", offset + 1.0, offset + 1.4),
                Word("this", offset + 14.5, offset + 15.0),
                Word("works.", offset + 15.1, offset + 18.0),
                Word("Next", offset + 19.0, offset + 19.4),
                Word("sentence.", offset + 19.5, offset + 22.0),
            ]
            return ASRResult(words=words, language="en", language_probability=1.0, raw_segments=[])
        return ASRResult(
            words=[Word("All", offset + 1.0, offset + 1.4), Word("done.", offset + 1.5, offset + 4.0)],
            language="en",
            language_probability=1.0,
            raw_segments=[],
        )

    calls, segs = _run_uncovered_with_fake_asr(pipe, timeline, _fake_transcribe, start_t=0.0, end_t=90.0)
    # Must terminate in a handful of calls (definitely NOT spinning at 0.0!)
    assert len(calls) <= 10
    assert calls[0][0] == 0.0
    assert calls[1][0] == 0.0 and calls[1][1] > calls[0][1]  # extended cleanly
    assert not any(s.src_text == "[Music]" and s.src_end <= s.src_start for s in segs)
    assert any("works." in s.src_text for s in segs)
    cache.close()


def test_persistent_dangling_ellipsis_falls_back_to_allow_incomplete(tmp_path: Path):
    pipe, timeline, cache = _make_pipeline(tmp_path)
    pipe._duration = 95.0

    def _always_dangling(offset: float, dur: float) -> ASRResult:
        end = offset + min(dur - 0.1, 18.0)
        words = [
            Word("Talking", offset + 1.0, offset + 1.4),
            Word("about", offset + 2.0, offset + 2.4),
            Word("this...", end - 0.5, end),
        ]
        return ASRResult(words=words, language="en", language_probability=1.0, raw_segments=[])

    calls, segs = _run_uncovered_with_fake_asr(pipe, timeline, _always_dangling, start_t=0.0, end_t=95.0)
    assert len(calls) <= 15
    assert not any(s.src_end <= s.src_start for s in segs)
    cache.close()


def test_mixed_clean_unterminated_and_gibberish_advances(tmp_path: Path):
    pipe, timeline, cache = _make_pipeline(tmp_path)
    pipe._duration = 60.0

    def _mixed(offset: float, dur: float) -> ASRResult:
        if offset < 1.0:
            words = [
                Word("\ufffd\ufffd\ufffd.", offset + 1.0, offset + 2.0),
                Word("Hello", offset + 2.5, offset + 3.0),
                Word("world", offset + 3.1, offset + 4.5),
            ]
            return ASRResult(words=words, language="en", language_probability=0.95, raw_segments=[])
        return ASRResult(
            words=[Word("Hello", offset + 0.5, offset + 1.0), Word("world.", offset + 1.1, offset + 18.0)],
            language="en",
            language_probability=1.0,
            raw_segments=[],
        )

    calls, segs = _run_uncovered_with_fake_asr(pipe, timeline, _mixed, start_t=0.0, end_t=60.0)
    assert len(calls) <= 6
    assert any("Hello world" in s.src_text for s in segs)
    assert not any("\ufffd" in s.src_text for s in segs)
    cache.close()


def test_poisoned_asr_cache_and_non_advancing_commit_are_guarded(tmp_path: Path):
    pipe, timeline, cache = _make_pipeline(tmp_path)
    pipe._duration = 50.0
    bad_key = make_asr_key(
        pipe._file_fingerprint,
        pipe._cfg.model.id,
        "en",
        pipe._cfg.dub.buffer_seconds,
        pipe._cfg.dub.startup_window_seconds,
        0.0,
        audio_track=0,
    )
    cache.put_asr_window(
        bad_key,
        {"sentences": [], "next_start": 0.0, "is_last": False, "detected_lang": "en", "detected_prob": 1.0},
    )

    def _fake_transcribe(offset: float, dur: float) -> ASRResult:
        return ASRResult(
            words=[Word("Line", offset + 1.0, offset + 1.5), Word("ok.", offset + 1.6, offset + 3.0)],
            language="en",
            language_probability=1.0,
            raw_segments=[],
        )

    # Force compute_window_commit to return a pathological zero-advance tuple every time
    with patch("livedub.dub.pipeline.compute_window_commit", return_value=([], 0.0, False)):
        calls, segs = _run_uncovered_with_fake_asr(pipe, timeline, _fake_transcribe, start_t=0.0, end_t=50.0)

    assert len(calls) <= 5
    # Zero-width [Music] rows must never be created
    assert not any(s.src_end <= s.src_start for s in segs)
    cache.close()


def test_save_dub_state_drops_zero_width_segments(tmp_path: Path):
    pipe, timeline, cache = _make_pipeline(tmp_path)
    timeline.add_segments([
        DubSegment(id=timeline.allocate_id(), src_start=10.0, src_end=10.0, src_text="[Music]", status="failed"),
        DubSegment(id=timeline.allocate_id(), src_start=10.0, src_end=15.0, src_text="Valid line.", dst_text="বৈধ।", status="ready", clip_duration=4.0),
    ])
    pipe._save_dub_state(complete=False, throttle_s=0.0)
    from livedub.dub.cache import make_dub_state_key

    saved = cache.get_dub_state(make_dub_state_key(*pipe._state_owner_key))
    assert saved is not None
    assert len(saved["segments"]) == 1
    assert saved["segments"][0]["src_text"] == "Valid line."
    cache.close()


def test_compute_window_commit_allow_incomplete_postcondition():
    tiny = Sentence("Hi.", 10.0, 10.2, ends_with_terminator=True)
    dang = Sentence("Working as a...", 10.2, 10.4, ends_with_terminator=True)
    commit, nxt, is_last = compute_window_commit(
        [tiny, dang], start_t=10.0, end_t=10.01, duration=100.0, allow_incomplete=True
    )
    assert is_last is False
    assert nxt >= 10.05
    assert commit


# ---------------------------------------------------------------------------
# Model 2: Deterministic EOF watchdog & sidecar filtering
# ---------------------------------------------------------------------------


class _StubMPV(QObject):
    def __init__(self):
        super().__init__()
        self.time_pos = 100.0
        self.speed = 1.0
        self.is_paused = True
        self.is_eof = True

    def play(self):
        self.is_paused = False

    def pause(self):
        self.is_paused = True

    def set_speed(self, spd: float):
        self.speed = spd

    def set_volume(self, _v: float):
        pass

    def set_mute(self, _m: bool):
        pass


class _StubDubPlayer(QObject):
    finished = Signal(int)

    def __init__(self):
        super().__init__()
        self.is_idle = True

    def stop(self):
        self.is_idle = True

    def pause(self):
        pass

    def resume(self):
        pass

    def set_volume(self, _v: float):
        pass

    def set_mute(self, _m: bool):
        pass


class _StubDuck:
    def configure(self, *a, **kw):
        pass

    def reset(self):
        pass

    def set_ducked(self, _d: bool):
        pass

    def set_fallback_unmute(self, _f: bool):
        pass


class _StubPipeline(QObject):
    network_degraded = Signal(bool, str)
    startup_ready = Signal(int)
    error_occurred = Signal(str)

    def __init__(self):
        super().__init__()
        self._duration = 100.0
        self._file_path = "/tmp/a.mp4"
        self._audio_track = 0
        self.is_degraded = False
        self.is_running = True

    def update_playhead(self, _p: float):
        pass

    def start(self, *a, **kw):
        pass

    def stop(self, *a, **kw):
        pass


def _make_controller():
    cfg = AppConfig()
    mpv = _StubMPV()
    dub = _StubDubPlayer()
    duck = _StubDuck()
    tl = DubTimeline()
    pipe = _StubPipeline()
    ctrl = SyncController(cfg, mpv, dub, duck, tl, pipe)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    completed: list[bool] = []
    ctrl.eof_completed.connect(lambda: completed.append(True))
    return ctrl, dub, tl, pipe, completed


def test_eof_watchdog_releases_when_pipeline_dead(qapp_session):
    ctrl, dub, tl, pipe, completed = _make_controller()
    pipe.is_running = False
    assert ctrl.handle_eof() is True
    ctrl._on_tick()
    assert completed == [True]
    assert ctrl.is_eof_pending is False


def test_eof_watchdog_releases_on_stall_and_resets_on_progress(qapp_session):
    ctrl, dub, tl, pipe, completed = _make_controller()
    assert ctrl.handle_eof() is True

    # Progress resets the stall timer -> must NOT complete prematurely
    ctrl._eof_last_progress_ts = time.monotonic() - (SyncController._EOF_STALL_TIMEOUT_S + 5.0)
    tl.mark_asr_window_done(50.0, is_last=False)
    ctrl._on_tick()
    assert completed == []

    # Active dub playback keeps EOF pending indefinitely
    dub.is_idle = False
    ctrl._eof_last_progress_ts = time.monotonic() - (SyncController._EOF_STALL_TIMEOUT_S + 5.0)
    ctrl._on_tick()
    assert completed == []

    # Idle + no progress past stall timeout -> releases cleanly
    dub.is_idle = True
    ctrl._eof_last_progress_ts = time.monotonic() - (SyncController._EOF_STALL_TIMEOUT_S + 1.0)
    ctrl._on_tick()
    assert completed == [True]


def test_pipeline_error_at_eof_emits_eof_completed(qapp_session):
    ctrl, dub, tl, pipe, completed = _make_controller()
    assert ctrl.handle_eof() is True
    ctrl._on_pipeline_error("boom")
    assert completed == [True]
    assert ctrl.is_eof_pending is False


def test_is_dub_sidecar_file_and_playlist_skip(qapp_session):
    assert is_dub_sidecar_file("/tmp/6. Additional Resources.dub.opus") is True
    assert is_dub_sidecar_file(r"C:\Videos\Lesson 1.DUB.OPUS") is True
    assert is_dub_sidecar_file("/tmp/music.opus") is False
    assert is_dub_sidecar_file("https://example.com/foo.dub.opus") is False
    assert is_dub_sidecar_file("/tmp/video.mp4") is False

    panel = PlaylistPanel()
    panel.set_items([
        "/tmp/1.dub.opus",
        "/tmp/1.mp4",
        "/tmp/2.dub.opus",
        "/tmp/2.mp4",
    ])
    panel.set_repeat_mode("all")
    panel.set_current_source("/tmp/1.mp4")
    assert panel.next_source(auto_advance=True) == "/tmp/2.mp4"
    assert panel.next_source(auto_advance=True) == "/tmp/1.mp4"
    assert panel.prev_source() == "/tmp/2.mp4"

    # Shuffle also skips sidecars
    panel.set_shuffle_mode(True)
    for _ in range(10):
        nxt = panel.next_source(auto_advance=True)
        assert nxt in ("/tmp/1.mp4", "/tmp/2.mp4")

    # All-sidecar playlist terminates cleanly with None (no infinite loop)
    panel.set_shuffle_mode(False)
    panel.set_items(["/tmp/a.dub.opus", "/tmp/b.dub.opus"])
    assert panel.next_source(auto_advance=True) is None
    assert panel.prev_source() is None


def test_scan_open_sources_and_repeat_persistence(qapp_session, tmp_path: Path):
    from livedub.ui.main_window import MainWindow

    vid1 = tmp_path / "1. Lab.mp4"
    vid1.write_bytes(b"\x00" * 8)
    side1 = tmp_path / "1. Lab.dub.opus"
    side1.write_bytes(b"\x00" * 8)
    music = tmp_path / "track.opus"
    music.write_bytes(b"\x00" * 8)

    scanned = MainWindow._scan_media_dir(tmp_path)
    assert str(vid1) in scanned
    assert str(music) in scanned
    assert str(side1) not in scanned

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg_path = tmp_path / "cfg.json"
    paths = AppPaths(config_override=cfg_path)
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])
    win.playlist_panel.repeat_changed.emit("all")
    win.playlist_panel.shuffle_changed.emit(True)
    reloaded = load_config(cfg_path)
    assert reloaded.player.repeat == "all"
    assert reloaded.player.shuffle is True

    # open_sources filters out sidecar when mixed with video
    with patch.object(win, "_load_media"):
        win.open_sources([str(side1), str(vid1)], replace=True)
    assert win.playlist_panel.list_widget.count() == 1
    assert win.playlist_panel._item_source(0) == str(vid1)

    # Repeat=all advances even if autoplay_next=False
    win.cfg.player.autoplay_next = False
    win.cfg.player.repeat = "all"
    win.playlist_panel.set_items([str(vid1), str(music)])
    win.playlist_panel.set_repeat_mode("all")
    win._current_source = str(vid1)
    win.playlist_panel.set_current_source(str(vid1))
    with patch.object(win, "_load_media") as mock_load:
        win._finish_eof_actions()
        mock_load.assert_called_once_with(str(music))

    win.close()


def test_eof_never_deadlocks_on_pause_before_or_after_eof_or_frozen_clip(qapp_session):
    """Cover exact Lecture #2 pause/EOF deadlock and stuck-audio-clip watchdog scenarios."""

    class _TrackedDub(_StubDubPlayer):
        def __init__(self):
            super().__init__()
            self.is_paused = False
            self.current_seg_id = 111
            self._pos = 8.0
            self.resume_calls = 0
            self.stop_calls = 0

        def pause(self):
            self.is_paused = True

        def resume(self):
            self.is_paused = False
            self.resume_calls += 1

        def stop(self):
            self.is_idle = True
            self.is_paused = False
            self.current_seg_id = None
            self.stop_calls += 1

        def audio_position(self):
            return None if self.is_idle else self._pos

    ctrl, _dub, tl, pipe, completed = _make_controller()
    dub = _TrackedDub()
    ctrl._dub_player = dub
    dub.is_idle = False
    tl.mark_asr_window_done(100.0, is_last=True)

    # 1. pause=True arriving slightly BEFORE eof-reached=True (within 0.75s of EOF)
    ctrl._mpv.is_eof = False
    ctrl._mpv.time_pos = 99.8
    pipe._duration = 100.0
    ctrl.handle_user_pause(True)
    assert dub.is_paused is True
    assert ctrl._user_paused_at_eof_zone is True

    # Now eof-reached fires while waiting_for_startup/holding_video were mistakenly set
    ctrl._waiting_for_startup = True
    ctrl._holding_video = True
    ctrl._mpv.is_eof = True
    assert ctrl.handle_eof() is True
    assert ctrl._waiting_for_startup is False
    assert ctrl._holding_video is False
    assert ctrl._user_paused is False
    assert dub.is_paused is False
    assert dub.resume_calls == 1

    # 2. pause=True arriving AFTER eof-reached=True must be completely ignored
    ctrl.handle_user_pause(True)
    assert dub.is_paused is False

    # 3. Advancing audio_position keeps EOF pending (never cuts off real trailing speech)
    dub._pos = 9.0
    ctrl._eof_last_progress_ts = time.monotonic() - (SyncController._EOF_CLIP_STALL_TIMEOUT_S + 2.0)
    ctrl._on_tick()
    assert completed == []
    assert dub.stop_calls == 0

    # 4. Frozen audio_position past clip stall timeout stops stuck clip & emits eof_completed
    ctrl._eof_last_progress_ts = time.monotonic() - (SyncController._EOF_CLIP_STALL_TIMEOUT_S + 1.0)
    ctrl._on_tick()
    assert dub.stop_calls == 1
    assert completed == [True]
    assert ctrl.is_eof_pending is False


def test_main_window_ignores_eof_pause_and_clears_stage_title(qapp_session, tmp_path: Path):
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    paths = AppPaths(config_override=tmp_path / "cfg_eof_pause.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])
    try:
        vid = tmp_path / "lesson.mp4"
        vid.write_bytes(b"\x00" * 16)
        win._current_source = str(vid)
        win.control_bar.set_media_loaded(True)
        win.control_bar.set_paused(False)
        win.sync._active = True
        win.mpv._eof_reached = True
        win.mpv._paused = True

        with patch.object(win.sync, "handle_user_pause") as mock_pause:
            win._on_pause_changed(True)
            mock_pause.assert_not_called()
            assert win.control_bar._paused is False

        win._on_time_pos(100.0)
        assert win.control_bar._paused is False

        win._on_pipeline_stage("dub.stage.tts")
        assert "[" in win.windowTitle()
        win._on_pipeline_stage("")
        assert "[" not in win.windowTitle()
        assert "lesson.mp4" in win.windowTitle()
    finally:
        win.close()
