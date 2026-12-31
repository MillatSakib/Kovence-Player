"""Unit tests for SyncController hold/resume and user-pause deadlock prevention."""

from pathlib import Path
from unittest.mock import MagicMock

from PySide6.QtCore import QCoreApplication, QObject, Signal

from livedub.config import AppConfig
from livedub.dub.controller import SyncController
from livedub.dub.timeline import ClipPlan, DubSegment, DubTimeline


class _FakeMpv(QObject):
    def __init__(self) -> None:
        super().__init__()
        self.speed = 1.0
        self.time_pos = 10.0
        self.is_paused = False
        self.paused_calls = 0
        self.played_calls = 0
        self.muted = False
        self.volume = 100.0

    def pause(self) -> None:
        self.is_paused = True
        self.paused_calls += 1

    def play(self) -> None:
        self.is_paused = False
        self.played_calls += 1

    def set_speed(self, spd: float) -> None:
        self.speed = spd

    def set_mute(self, m: bool) -> None:
        self.muted = m

    def set_volume(self, v: float) -> None:
        self.volume = float(v)


class _FakeDubPlayer(QObject):
    finished = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.is_idle = False
        self.paused = False
        self.played: list[int] = []

    def play(self, seg_id: int, path: Path, tempo: float = 1.0, volume: int = 100) -> None:
        self.is_idle = False
        self.played.append(seg_id)

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def stop(self) -> None:
        self.is_idle = True

    def set_volume(self, v: int) -> None:
        pass

    def set_mute(self, m: bool) -> None:
        pass


def test_sync_hold_never_pauses_dub_and_resumes_on_clip_finish(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True
    mpv = _FakeMpv()
    dub_player = _FakeDubPlayer()
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._asr_until = 50.0
    timeline._finished = True

    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 50.0
    pipeline.network_degraded = MagicMock()
    pipeline.startup_ready = MagicMock()
    pipeline.error_occurred = MagicMock()

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False

    clip = tmp_path / "c.mp3"
    clip.write_bytes(b"mp3")
    seg2 = DubSegment(
        id=2,
        src_start=10.0,
        src_end=14.0,
        src_text="hi",
        dst_text="হাই",
        clip_path=clip,
        clip_duration=2.0,
        status="ready",
        plan=ClipPlan(start=10.0, tempo=1.0, hold=1.5),
    )
    ctrl._queue = [seg2]

    reasons: list[str] = []
    ctrl.status_message.connect(reasons.append)

    # Tick while dub_player is busy -> triggers internal hold
    ctrl._on_tick()
    assert ctrl.is_internal_pause() is True
    assert mpv.is_paused is True
    assert dub_player.paused is False
    assert any("Sync hold" in r for r in reasons)

    # Previous clip finishes -> video resumes & seg 2 starts immediately
    dub_player.is_idle = True
    ctrl._on_dub_clip_finished(1)
    assert ctrl.is_internal_pause() is False
    assert mpv.is_paused is False
    assert 2 in dub_player.played


def test_safety_recovery_resumes_if_dub_idle_while_holding():
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._finished = True
    pipeline = MagicMock()
    pipeline.is_degraded = False
    pipeline._duration = 50.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl._holding_video = True
    mpv.is_paused = True

    ctrl._on_tick()
    assert ctrl._holding_video is False
    assert mpv.is_paused is False


def test_eof_plays_remaining_sentences_and_emits_eof_completed(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._finished = True
    pipeline = MagicMock()
    pipeline.is_degraded = False
    pipeline._duration = 50.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False

    clip = tmp_path / "last.mp3"
    clip.write_bytes(b"mp3")
    last_seg = DubSegment(
        id=99,
        src_start=48.0,
        src_end=50.0,
        src_text="bye",
        dst_text="বিদায়",
        clip_path=clip,
        clip_duration=1.5,
        status="ready",
        plan=ClipPlan(start=48.0, tempo=1.0),
    )
    ctrl._queue = [last_seg]

    eof_done = []
    ctrl.eof_completed.connect(lambda: eof_done.append(True))

    # Trigger EOF when last segment is still queued
    assert ctrl.handle_eof() is True
    assert ctrl.is_eof_pending is True
    assert ctrl.is_internal_pause() is True
    # Segment 99 should have been started immediately
    assert 99 in dub_player.played

    # When the last dub clip finishes, EOF should complete
    dub_player.is_idle = True
    ctrl._on_dub_clip_finished(99)
    assert ctrl.is_eof_pending is False
    assert eof_done == [True]


def test_waiting_for_chunk_and_auto_resume_on_arrival(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True
    cfg.dub.original_volume_during_speech = 0
    cfg.dub.original_volume_otherwise = 0
    mpv = _FakeMpv()
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 60.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl.start_for_media("dummy.mp4", 60.0, 0.0, 1)

    # Dubbing running -> mpv must be muted
    assert mpv.muted is True
    # Waiting for first chunk -> is_waiting_for_chunk must be True
    assert ctrl.is_waiting_for_chunk() is True
    assert ctrl.is_internal_pause() is True

    # User seeks outside ready region
    ctrl.handle_seek(30.0, "dummy.mp4", 60.0, 1)
    assert ctrl.is_waiting_for_chunk() is True
    assert mpv.is_paused is True

    # First chunk arrives in timeline -> auto-resume mpv
    clip = tmp_path / "chunk.mp3"
    clip.write_bytes(b"mp3")
    seg = DubSegment(
        id=1,
        src_start=30.0,
        src_end=33.0,
        src_text="test",
        dst_text="টেস্ট",
        clip_path=clip,
        clip_duration=2.0,
        status="ready",
        plan=ClipPlan(start=30.0, tempo=1.0),
    )
    mpv.time_pos = 30.0
    timeline.add_segments([seg])

    assert ctrl.is_waiting_for_chunk() is False
    assert mpv.is_paused is False
    assert 1 in dub_player.played


def test_barrier_position_and_instant_seek_from_registry(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    dub_player = _FakeDubPlayer()
    duck = MagicMock()
    timeline = DubTimeline()
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline._duration = 100.0

    clip1 = tmp_path / "c1.mp3"
    clip1.write_bytes(b"1")
    clip2 = tmp_path / "c2.mp3"
    clip2.write_bytes(b"2")

    s1 = DubSegment(
        id=1,
        src_start=5.0,
        src_end=8.0,
        src_text="one",
        dst_text="এক",
        clip_path=clip1,
        clip_duration=3.0,
        status="ready",
    )
    s2 = DubSegment(
        id=2,
        src_start=15.0,
        src_end=18.0,
        src_text="two",
        dst_text="দুই",
        status="pending",
    )
    timeline.add_segments([s1, s2])
    timeline._asr_until = 30.0

    # Barrier must stop at s2.src_start (15.0) because s2 is pending!
    assert timeline.barrier_position() == 15.0

    # Once s2 is ready, barrier advances to ASR until (30.0)
    s2.clip_path = clip2
    s2.clip_duration = 3.0
    s2.status = "ready"
    timeline.notify_segment_updated(s2)
    assert timeline.barrier_position() == 30.0

    # Now verify instant seek hit from Registry
    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False

    # Seek back to 5.0 -> instant cache hit!
    hit = ctrl.handle_seek(5.0, "file.mp4", 100.0, 1)
    assert hit is True
    assert len(ctrl._queue) == 2
    assert ctrl.is_waiting_for_chunk() is False


def test_seek_from_middle_to_zero_with_stale_mpv_pos_never_deadlocks(tmp_path: Path):
    """Regression: resuming at 180s then dragging SeekBar to 0s while async mpv.time_pos is still 180s."""
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True
    mpv = _FakeMpv()
    mpv.time_pos = 180.0
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline.reset(window_start=180.0)

    clip_mid = tmp_path / "mid.mp3"
    clip_mid.write_bytes(b"mid")
    seg_mid = DubSegment(
        id=10,
        src_start=181.0,
        src_end=185.0,
        src_text="middle",
        dst_text="মাঝখানে",
        clip_path=clip_mid,
        clip_duration=3.0,
        status="ready",
    )
    timeline.add_segments([seg_mid])
    timeline.mark_asr_window_done(195.0, is_last=False)

    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 600.0

    def _fake_start(_path, _dur, start_pos=0.0, audio_track=0, keep_existing_before=None):
        pipeline.generation += 1
        if keep_existing_before is not None:
            timeline.clear_from(start_pos, covered_until=start_pos)
        return pipeline.generation

    pipeline.start.side_effect = _fake_start

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False

    # Drag SeekBar back to 0.0 while async mpv.time_pos is STILL 180.0
    hit = ctrl.handle_seek(0.0, "lesson.mp4", 600.0, 0)
    assert hit is False
    assert ctrl.is_waiting_for_chunk() is True
    assert mpv.is_paused is True
    assert timeline.window_start == 0.0
    assert timeline.ready_until == 0.0
    assert timeline.barrier_position() == 0.0
    # Old ready clip at 181s must be preserved in registry
    assert len(timeline.registry.get_ready_from(180.0)) == 1

    # New 0..14s ASR window commits pending segments, then first clip finishes TTS while mpv.time_pos is STILL stale 180.0!
    clip0 = tmp_path / "c0.mp3"
    clip0.write_bytes(b"0")
    s0 = DubSegment(id=20, src_start=0.5, src_end=4.5, src_text="intro", dst_text="ভূমিকা", status="pending")
    s1 = DubSegment(id=21, src_start=4.5, src_end=9.0, src_text="next", dst_text="পরের", status="pending")
    timeline.add_segments([s0, s1])
    timeline.mark_asr_window_done(14.0, is_last=False)

    s0.clip_path = clip0
    s0.clip_duration = 3.0
    s0.status = "ready"
    timeline.notify_segment_updated(s0)

    # Must unpause and play s0 (NOT drop s0 due to stale mpv.time_pos=180.0!)
    assert ctrl.is_waiting_for_chunk() is False
    assert mpv.is_paused is False
    assert 20 in dub_player.played

    # Tick immediately while mpv.time_pos is STILL stale 180.0 -> must NOT falsely pause/buffer at 180s!
    ctrl._on_tick()
    assert ctrl._buffering is False
    assert mpv.is_paused is False


def test_out_of_order_tts_completion_does_not_play_second_sentence_first(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    mpv.time_pos = 0.0
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 120.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl.start_for_media("v.mp4", 120.0, 0.0, 0)
    mpv.is_paused = True

    s1 = DubSegment(id=1, src_start=0.5, src_end=4.5, src_text="first", dst_text="প্রথম", status="translated")
    s2 = DubSegment(id=2, src_start=4.5, src_end=8.5, src_text="second", dst_text="দ্বিতীয়", status="translated")
    timeline.add_segments([s1, s2])
    timeline.mark_asr_window_done(12.0, is_last=False)

    # s2 finishes TTS before s1 -> must wait for s1 instead of speaking out of order
    c2 = tmp_path / "c2.mp3"
    c2.write_bytes(b"2")
    s2.clip_path = c2
    s2.clip_duration = 2.5
    s2.status = "ready"
    timeline.notify_segment_updated(s2)
    assert ctrl.is_waiting_for_chunk() is True
    assert dub_player.played == []

    # Now s1 finishes -> wakes up and plays s1 first
    c1 = tmp_path / "c1.mp3"
    c1.write_bytes(b"1")
    s1.clip_path = c1
    s1.clip_duration = 2.5
    s1.status = "ready"
    timeline.notify_segment_updated(s1)
    assert ctrl.is_waiting_for_chunk() is False
    assert mpv.is_paused is False
    assert dub_player.played == [1]


def test_failed_or_music_tag_segment_never_freezes_barrier_or_ready_until(tmp_path: Path):
    timeline = DubTimeline()
    c1 = tmp_path / "c1.mp3"
    c1.write_bytes(b"1")
    c3 = tmp_path / "c3.mp3"
    c3.write_bytes(b"3")

    s1 = DubSegment(id=1, src_start=1.0, src_end=4.0, src_text="a", dst_text="ক", clip_path=c1, clip_duration=2.0, status="ready")
    s2 = DubSegment(id=2, src_start=4.0, src_end=6.0, src_text="[Music]", dst_text="", status="failed")
    s3 = DubSegment(id=3, src_start=6.0, src_end=10.0, src_text="b", dst_text="খ", clip_path=c3, clip_duration=2.0, status="ready")
    timeline.add_segments([s1, s2, s3])
    timeline.mark_asr_window_done(15.0, is_last=False)

    assert timeline.barrier_position() == 15.0
    assert timeline.ready_until == 15.0


def test_buffering_exits_cleanly_when_pipeline_finishes():
    """Regression: _buffering exit used to be nested inside `if not is_finished:`, deadlocking forever."""
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    mpv.time_pos = 45.0
    mpv.is_paused = True
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline.mark_asr_window_done(44.0, is_last=False)

    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 50.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl._buffering = True
    ctrl._set_state("buffering")

    # Forward pass finishes while controller is stuck in _buffering
    timeline.mark_forward_done()
    ctrl._on_tick()

    assert ctrl._buffering is False
    assert ctrl.state == "ready"
    assert mpv.is_paused is False


def test_instant_seek_hit_while_internally_paused_resumes_video_and_reset_clears_registry(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    mpv.time_pos = 40.0
    mpv.is_paused = True
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()

    # Empty timeline must NOT report 0.0 as inside ready region
    assert timeline.is_inside_ready_region(0.0) is False

    c1 = tmp_path / "c1.mp3"
    c1.write_bytes(b"1")
    s1 = DubSegment(id=1, src_start=5.0, src_end=9.0, src_text="hi", dst_text="হাই", clip_path=c1, clip_duration=2.0, status="ready")
    timeline.add_segments([s1])
    timeline.mark_asr_window_done(25.0, is_last=False)

    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 100.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl._buffering = True

    hit = ctrl.handle_seek(5.0, "video.mp4", 100.0, 0)
    assert hit is True
    assert ctrl._buffering is False
    assert mpv.is_paused is False

    # Resetting timeline for a new video must also clear registry (no cross-video leakage)
    timeline.reset(window_start=0.0)
    assert timeline.registry.get_all_ready() == []


def test_dub_audio_player_ignores_manual_stop_end_file_events():
    from livedub.player.dub_audio_player import DubAudioPlayer

    app = QCoreApplication.instance() or QCoreApplication([])
    player = DubAudioPlayer()
    emitted: list[int] = []
    player.finished.connect(emitted.append)

    player._current_seg_id = 42
    player._is_idle = False

    # Delayed end-file from a prior stop/replace must NOT disturb seg 42
    player._handle_end_file({"reason": "stop"})
    player._handle_end_file({"reason": 2})
    player._handle_end_file({"reason": "aborted"})
    assert player.current_seg_id == 42
    assert player.is_idle is False
    assert emitted == []

    # Genuine EOF finishes seg 42 cleanly
    player._handle_end_file({"reason": "eof"})
    assert player.current_seg_id is None
    assert player.is_idle is True
    assert emitted == [42]


def test_finished_timeline_emits_finite_ahead_and_format_time_handles_inf_nan():
    import math
    from livedub.ui.dub_status_chip import DubStatusChip
    from livedub.ui.seek_bar import format_time

    assert format_time(float("inf")) == "00:00"
    assert format_time(float("-inf")) == "00:00"
    assert format_time(float("nan")) == "00:00"

    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    mpv = _FakeMpv()
    mpv.time_pos = 10.0
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._finished = True
    assert timeline.barrier_position() == float("inf")

    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 50.0

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False

    details: list[tuple[float, float, float]] = []
    ctrl.status_detail.connect(lambda a, t, l: details.append((a, t, l)))
    ctrl._on_tick()

    assert len(details) == 1
    ahead, tempo, lag = details[0]
    assert math.isfinite(ahead) and ahead == 40.0
    assert math.isfinite(tempo) and math.isfinite(lag)

    # DubStatusChip must also stay crash-free even if passed inf directly
    chip = DubStatusChip()
    chip.set_state("ready")
    chip.update_detail(float("inf"), float("nan"), float("inf"))
    assert "00:00" in chip.text()


def test_controller_on_pipeline_error_clears_waiting_buffering_and_unpauses():
    from livedub.config import AppConfig

    class _DummySignal:
        def connect(self, _cb):
            pass

    class _FakeMpv:
        def __init__(self):
            self.play_calls = 0
            self.paused = True
            self.time_changed = _DummySignal()
            self.eof_reached = _DummySignal()
            self.seek_completed = _DummySignal()
            self.duration_changed = _DummySignal()

        def play(self):
            self.paused = False
            self.play_calls += 1

    class _FakeDubAudio:
        finished = _DummySignal()

        def stop(self):
            pass

        def pause(self):
            pass

        def resume(self):
            pass

        def __getattr__(self, _name):
            return lambda *_a, **_k: None

    class _FakeDuck:
        def __getattr__(self, _name):
            return lambda *_a, **_k: None

    class _FakeTimeline:
        segments_ready = _DummySignal()

        def __getattr__(self, _name):
            return lambda *_a, **_k: None

    class _FakePipeline:
        network_degraded = _DummySignal()
        startup_ready = _DummySignal()
        error_occurred = _DummySignal()
        is_degraded = False
        generation = 1
        _file_path = "demo.mp4"
        _duration = 60.0
        _audio_track = 0

        def __getattr__(self, _name):
            return lambda *_a, **_k: None

    mpv = _FakeMpv()
    dub_audio = _FakeDubAudio()
    ctrl = SyncController(AppConfig(), mpv, dub_audio, _FakeDuck(), _FakeTimeline(), _FakePipeline())
    ctrl._active = True
    ctrl._waiting_for_startup = True
    ctrl._buffering = True
    ctrl._holding_video = True
    ctrl._eof_pending = True

    buffering_events = []
    states = []
    status_msgs = []
    toasts = []
    ctrl.buffering_changed.connect(buffering_events.append)
    ctrl.state_changed.connect(states.append)
    ctrl.status_message.connect(status_msgs.append)
    ctrl.toast_requested.connect(toasts.append)

    ctrl._on_pipeline_error("synthetic failure")

    assert ctrl._waiting_for_startup is False
    assert ctrl._buffering is False
    assert ctrl._holding_video is False
    assert ctrl._eof_pending is False
    assert buffering_events == [False]
    assert states == ["error"]
    assert status_msgs == ["Dubbing error: synthetic failure"]
    assert toasts == ["synthetic failure"]
    assert mpv.play_calls == 1


def test_mpv_backend_safe_properties_under_shutdown_and_nonfinite_delays():
    from livedub.player.mpv_backend import MpvBackend

    backend = MpvBackend.__new__(MpvBackend)
    backend._core_shutdown = True
    backend._mpv = object()
    backend._duration = 120.0
    backend._time_pos = 15.0
    backend._last_pos = 15.0

    # Must not raise when core is shut down
    assert backend.cycle_ab_loop() == "A-B Loop: Unavailable"
    assert backend.get_subtitle_delay() == 0.0
    assert backend.get_audio_delay() == 0.0
    backend.set_audio_track(1)
    backend.set_subtitle_track(1)
    backend.set_subtitle_visibility(False)
    backend.set_subtitle_scale(40)
    backend.set_subtitle_delay(1.0)
    backend.set_audio_delay(1.0)
    backend.set_aspect_ratio("16:9")
    backend.set_rotation(90)
    backend.set_zoom_fill(True)

    # Non-finite delays must be ignored even if core is alive
    observers = {}

    class _StubMpv:
        sub_delay = 0.25
        audio_delay = 0.5

        def property_observer(self, prop_name):
            def _dec(fn):
                observers[prop_name] = fn
                return fn
            return _dec

        def event_callback(self, *_args):
            return lambda fn: fn

        def __setattr__(self, k, v):
            raise AssertionError(f"unexpected property write {k}={v}")

    backend._core_shutdown = False
    backend._mpv = _StubMpv()
    backend.set_subtitle_delay(float("nan"))
    backend.set_audio_delay(float("inf"))
    assert backend.get_subtitle_delay() == 0.25
    assert backend.get_audio_delay() == 0.5

    # Non-finite time-pos / duration callbacks must be ignored
    backend._setup_observers()
    observers["time-pos"]("time-pos", float("nan"))
    observers["time-pos"]("time-pos", float("inf"))
    assert backend.time_pos == 15.0
    observers["duration"]("duration", float("nan"))
    observers["duration"]("duration", -1.0)
    assert backend._duration == 120.0


def test_controller_applies_video_fast_forward_zone_and_restores_user_speed(tmp_path: Path):
    import pytest
    from livedub.dub.timeline import Slow

    app = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True
    mpv = _FakeMpv()
    mpv.time_pos = 0.0
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._asr_until = 20.0
    timeline._finished = True
    pipeline = MagicMock()
    pipeline.is_degraded = False
    pipeline._duration = 20.0

    clip1 = tmp_path / "c1.mp3"
    clip2 = tmp_path / "c2.mp3"
    clip1.write_bytes(b"mp3")
    clip2.write_bytes(b"mp3")

    seg1 = DubSegment(id=1, src_start=0.0, src_end=4.0, src_text="hi", dst_text="ওহে", clip_path=clip1, clip_duration=4.2, status="ready")
    seg2 = DubSegment(id=2, src_start=6.0, src_end=10.0, src_text="next", dst_text="পরেরটি", clip_path=clip2, clip_duration=3.5, status="ready")
    timeline.add_segments([seg1, seg2])

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl._replan_remaining(from_pos=0.0)

    assert seg1.plan is not None and seg1.plan.tempo == pytest.approx(1.0)
    assert seg2.plan is not None and isinstance(seg2.plan.slow, Slow)
    expected_ff = 6.0 / (4.2 + cfg.dub.inter_sentence_gap_seconds)

    # Tick at 0.2s: starts seg1 (removing it from _queue) AND accelerates video to ~1.357x
    mpv.time_pos = 0.2
    ctrl._on_tick()
    assert 1 in dub_player.played
    assert mpv.speed == pytest.approx(expected_ff, abs=1e-2)
    assert ctrl._user_speed == pytest.approx(1.0)

    # Replanning mid-clip while seg1 is still playing preserves the active fast-forward zone
    ctrl._replan_remaining(from_pos=2.0)
    assert seg2.plan.slow is not None and seg2.plan.slow.factor == pytest.approx(expected_ff, abs=1e-2)

    # After seg1 finishes speaking at 4.5s (during trailing gap before 6.0s), fast-forward stays active
    dub_player.is_idle = True
    ctrl._on_dub_clip_finished(1)
    mpv.time_pos = 5.0
    ctrl._on_tick()
    assert mpv.speed == pytest.approx(expected_ff, abs=1e-2)

    # Once playhead reaches seg2 at 6.05s, seg2 starts and video speed restores to 1.0x
    mpv.time_pos = 6.05
    ctrl._on_tick()
    assert 2 in dub_player.played
    assert mpv.speed == pytest.approx(1.0)


def test_timeline_backfill_does_not_collapse_forward_ready_until(tmp_path: Path):
    """Prefix backfill crossing window_start slightly must not reset ready_until or trip forward barrier."""
    timeline = DubTimeline()
    c_fwd = tmp_path / "fwd.mp3"
    c_fwd.write_bytes(b"1")

    timeline.reset(window_start=227.0)
    s_fwd = DubSegment(
        id=1,
        src_start=227.2,
        src_end=713.0,
        src_text="forward",
        dst_text="সামনে",
        clip_path=c_fwd,
        clip_duration=2.0,
        status="ready",
    )
    timeline.add_segments([s_fwd])
    timeline.mark_asr_window_done(713.0, is_last=False)
    timeline.mark_forward_done()
    assert timeline.ready_until == 713.0
    assert timeline.barrier_position() == float("inf")

    # Prefix backfill [0..227s] emits a trailing word ending slightly across 227.05 while pending
    s_backfill = DubSegment(
        id=2,
        src_start=224.0,
        src_end=227.3,
        src_text="earlier",
        status="pending",
    )
    timeline.add_segments([s_backfill])
    assert timeline.ready_until == 713.0
    assert timeline.barrier_position() == float("inf")


def test_failed_speech_span_temporarily_unmutes_original_audio(tmp_path: Path):
    """During a failed non-empty speech span, SyncController requests fallback unmute and DuckController unmutes even at 0%/0%."""
    from livedub.player.ducking import DuckController

    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True

    mpv = _FakeMpv()
    mpv.time_pos = 12.0
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline.reset(window_start=0.0)
    timeline.mark_asr_window_done(50.0, is_last=True)
    timeline.add_segments([
        DubSegment(id=1, src_start=10.0, src_end=15.0, src_text="Actual lecture line.", status="failed"),
        DubSegment(id=2, src_start=18.0, src_end=21.0, src_text="   ", status="failed"),
    ])

    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 60.0
    pipeline.network_degraded = MagicMock()
    pipeline.startup_ready = MagicMock()
    pipeline.error_occurred = MagicMock()

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl._on_tick()
    duck.set_fallback_unmute.assert_called_with(True)

    # Empty/whitespace failed span or outside span clears fallback unmute
    mpv.time_pos = 19.0
    ctrl._on_tick()
    duck.set_fallback_unmute.assert_called_with(False)

    # End-to-end SyncController + real DuckController: unmutes during failed speech even at 0%/0%
    cfg_duck = AppConfig()
    cfg_duck.dub.enabled = True
    cfg_duck.dub.original_volume_during_speech = 0
    cfg_duck.dub.original_volume_otherwise = 0
    mpv_duck = _FakeMpv()
    dub_duck = _FakeDubPlayer()
    dub_duck.is_idle = True
    dc = DuckController(mpv_duck)
    tl_duck = DubTimeline()
    tl_duck.reset(window_start=0.0)
    tl_duck.mark_asr_window_done(50.0, is_last=True)
    tl_duck.add_segments([
        DubSegment(id=1, src_start=10.0, src_end=15.0, src_text="Actual lecture line.", status="failed"),
        DubSegment(id=2, src_start=18.0, src_end=21.0, src_text="   ", status="failed"),
    ])
    ctrl_duck = SyncController(cfg_duck, mpv_duck, dub_duck, dc, tl_duck, pipeline)
    ctrl_duck.start_for_media("dummy.mp4", 60.0, 0.0, 1)
    assert mpv_duck.muted is True

    ctrl_duck._waiting_for_startup = False
    ctrl_duck._pending_seek_pos = None
    mpv_duck.is_paused = False
    mpv_duck.time_pos = 12.0
    ctrl_duck._on_tick()
    assert mpv_duck.muted is False
    assert mpv_duck.volume > 0

    mpv_duck.time_pos = 19.0
    ctrl_duck._on_tick()
    assert mpv_duck.muted is True


def test_degraded_retry_nudges_active_error_pool_and_skips_mid_sentence_late_recovery(tmp_path: Path):
    """_on_degraded_retry must not wipe live pipeline/error-pool, and late Error-Pool arrivals don't double-talk."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True

    mpv = _FakeMpv()
    dub_player = _FakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline.reset(window_start=0.0)
    timeline.mark_asr_window_done(60.0, is_last=True)

    err_pool = MagicMock()
    err_pool.has_active_items.return_value = True
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = True
    pipeline._duration = 60.0
    pipeline._file_path = "lesson.mp4"
    pipeline._audio_track = 0
    pipeline._asr_thread = MagicMock()
    pipeline._asr_thread.is_alive.return_value = True
    pipeline._error_pool = err_pool
    pipeline.network_degraded = MagicMock()
    pipeline.startup_ready = MagicMock()
    pipeline.error_occurred = MagicMock()

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl.reanchor = MagicMock()

    # Active pipeline + error pool -> nudges pool instead of wiping generation via reanchor()
    ctrl._on_degraded_retry()
    err_pool.on_network_healthy.assert_called_once()
    ctrl.reanchor.assert_not_called()

    # Stopped pipeline + empty error pool -> triggers fallback reanchor cleanly
    pipeline._asr_thread.is_alive.return_value = False
    err_pool.has_active_items.return_value = False
    ctrl._on_degraded_retry()
    ctrl.reanchor.assert_called_once()

    # Late mid-sentence Error-Pool recovery while playhead is already 3s into [10..15] is skipped from current pass
    clip = tmp_path / "late.mp3"
    clip.write_bytes(b"mp3")
    late_seg = DubSegment(
        id=42,
        src_start=10.0,
        src_end=15.0,
        src_text="Already heard in English.",
        dst_text="ইংরেজিতে শোনা হয়েছে।",
        clip_path=clip,
        clip_duration=2.0,
        status="ready",
    )
    mpv.time_pos = 13.0
    ctrl._pending_seek_pos = None
    ctrl._on_segments_ready([late_seg])
    assert 42 in ctrl._played_ids
    assert 42 not in dub_player.played

    # _on_startup_ready must never raise NameError when unblocking video playback
    ctrl._waiting_for_startup = True
    mpv.is_paused = False
    ctrl._pending_seek_pos = None
    ctrl._on_startup_ready(1)
    assert ctrl._waiting_for_startup is False


def test_dynamic_closed_loop_tempo_video_speed_and_stale_eof_guard(tmp_path: Path):
    """Runtime closed-loop adapts active tempo + video speed cleanly and ignores stale EOFs."""
    import pytest
    from livedub.dub.timeline import Slow

    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True
    cfg.dub.min_audio_speed = 0.95
    cfg.dub.max_audio_speed = 1.40
    cfg.dub.min_video_speed = 0.80
    cfg.dub.max_video_speed = 1.50
    cfg.dub.overflow_strategy = "slow_video"
    cfg.dub.sync_tolerance_seconds = 2.0

    class _DynamicFakeDubPlayer(_FakeDubPlayer):
        def __init__(self) -> None:
            super().__init__()
            self.tempos: list[float] = []
            self.rem_audio: float | None = None
            self.cur_tempo: float = 1.0

        def play(self, seg_id: int, path: Path, tempo: float = 1.0, volume: int = 100) -> None:
            self.cur_tempo = tempo
            self.tempos.append(tempo)
            super().play(seg_id, path, tempo=tempo, volume=volume)

        def set_tempo(self, tempo: float) -> None:
            self.cur_tempo = tempo
            self.tempos.append(tempo)

        def remaining_audio_seconds(self) -> float | None:
            return self.rem_audio

        def remaining_wall_seconds(self) -> float | None:
            if self.rem_audio is None:
                return None
            return self.rem_audio / max(0.5, self.cur_tempo)

    mpv = _FakeMpv()
    mpv.time_pos = 1.0
    dub_player = _DynamicFakeDubPlayer()
    dub_player.is_idle = True
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._asr_until = 40.0
    timeline._finished = True
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 40.0

    c1 = tmp_path / "s1.mp3"
    c2 = tmp_path / "s2.mp3"
    c3 = tmp_path / "s3.mp3"
    c1.write_bytes(b"1")
    c2.write_bytes(b"2")
    c3.write_bytes(b"3")

    s1 = DubSegment(id=1, src_start=1.0, src_end=5.0, src_text="one", dst_text="এক", clip_path=c1, clip_duration=4.0, status="ready")
    s2 = DubSegment(id=2, src_start=6.0, src_end=10.0, src_text="two", dst_text="দুই", clip_path=c2, clip_duration=3.5, status="ready")
    s3 = DubSegment(id=3, src_start=10.5, src_end=14.0, src_text="three", dst_text="তিন", clip_path=c3, clip_duration=3.0, status="ready")
    timeline.add_segments([s1, s2, s3])

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    ctrl._replan_remaining(from_pos=1.0)

    # 1. Start s1; brief 1.0s drift inside max_drift_seconds (5.0s) with upcoming slack must stay calm at 1.0x!
    ctrl._on_tick()
    assert dub_player.played == [1]
    dub_player.rem_audio = 4.5
    mpv.time_pos = 2.0  # lag=1.0s << 5.0s max_drift, total horizon fits cleanly
    ctrl._last_tempo_tick_ts = 0.0
    import livedub.dub.controller as ctrl_mod
    orig_mono = ctrl_mod.time.monotonic
    fake_t = [100.0]
    ctrl_mod.time.monotonic = lambda: fake_t[0]
    try:
        ctrl._last_tempo_tick_ts = 100.0
        for _ in range(30):
            fake_t[0] += 0.04
            ctrl._on_tick()
        assert 1.00 <= s1.plan.tempo <= 1.05  # absorbs mild drift smoothly without jumping to 1.19x

        # 2. Once drift exceeds max_drift_seconds (5.0s) in slow_video mode, video slows to 0.80x
        # and audio switches into fast recalibration without an instant single-tick snap.
        dub_player.rem_audio = 1.2
        mpv.time_pos = 9.8  # lag > 5.0s triggers fast recalibration regime
        prev_tempo = s1.plan.tempo
        fake_t[0] += 0.04
        ctrl._on_tick()
        assert mpv.speed == pytest.approx(0.80)
        assert ctrl._holding_video is False
        assert prev_tempo <= s1.plan.tempo < 1.40
        for _ in range(45):
            fake_t[0] += 0.04
            ctrl._on_tick()
        assert dub_player.cur_tempo >= 1.35

        # 3. Transition to s2 at 6.3s (fresh independent baseline): video uses adaptive fast-forward [6.0..10.5]
        # and dynamic guard adjusts factor cleanly when remaining audio changes, then stale queued finished(1) is ignored.
        dub_player.is_idle = True
        dub_player.rem_audio = None
        ctrl._speed_ctrl.reset(base_rate=1.0, min_audio_speed=0.80, max_audio_speed=1.40)
        mpv.time_pos = 6.3
        ctrl._on_tick()
        assert ctrl._active_seg is not None and ctrl._active_seg.id == 2
        assert dub_player.played[-1] == 2
        assert 1.15 <= mpv.speed <= 1.25  # adaptive fast-forward (~1.21x) for [6.0..10.5]

        dub_player.rem_audio = 3.5
        fake_t[0] += 0.04
        ctrl._on_tick()
        assert 1.05 <= mpv.speed <= 1.18  # clamped dynamically for 0.3s late start so video waits for s2

        captions: list[tuple[str, str]] = []
        ctrl.caption_changed.connect(lambda d, s: captions.append((d, s)))
        ctrl._pending_clip = s3
        dub_player.is_idle = False
        ctrl._on_dub_clip_finished(1)  # stale queued signal for old seg 1!
        assert ctrl._active_seg.id == 2
        assert dub_player.played[-1] == 2  # must NOT cut off s2 to start s3!
        ctrl._on_caption_hide_timeout()
        assert captions == []  # stale timer must NOT wipe s2 captions!

        # 4. In pause_video mode with max_video_speed=1.50, active fast-forward clamps so video never
        # outruns still-speaking active clip, and live drift past max_drift_seconds recalibrates smoothly
        cfg.dub.overflow_strategy = "pause_video"
        ctrl.update_config(cfg)
        dub_player.is_idle = False
        dub_player.rem_audio = 5.0
        dub_player.cur_tempo = 1.0
        s2.plan.tempo = 1.0
        ctrl._last_applied_tempo = 1.0
        ctrl._speed_ctrl.reset(base_rate=1.0, min_audio_speed=0.80, max_audio_speed=1.40)
        ctrl._last_applied_tempo_seg_id = None
        ctrl._last_retarget_ts = 0.0
        s3.plan.slow = Slow(from_t=6.0, to_t=10.5, factor=1.50)
        mpv.time_pos = 11.8  # lag = 5.8s > 5.0s max_drift -> fast recalibration, safe_max_v <= 1.0
        fake_t[0] += 0.04
        ctrl._on_tick()
        assert mpv.speed == pytest.approx(1.0)
        assert 1.00 < s2.plan.tempo < 1.12  # smooth ramp start, never jarring instant 1.40x snap
        for _ in range(45):
            fake_t[0] += 0.04
            ctrl._on_tick()
        assert s2.plan.tempo == pytest.approx(1.40)
    finally:
        ctrl_mod.time.monotonic = orig_mono


def test_backward_mid_clip_seek_plays_proportional_slice_at_natural_speed(tmp_path: Path):
    """Seeking back 5s into a 15s sentence [20..35s] -> 30s plays only the last ~5s slice near 1.0x."""
    import pytest
    from livedub.dub.planner import compute_mid_clip_seek_offset, compute_smooth_tempo_step

    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.enabled = True
    cfg.dub.min_audio_speed = 0.85
    cfg.dub.max_audio_speed = 1.40
    cfg.dub.max_video_speed = 1.00
    cfg.dub.overflow_strategy = "slow_video"

    # Unit check: proportional offset & sentence boundary snap (3 sentences over 15s -> snap to 10.0s)
    three_sents = "প্রথম বাক্য এখানে আছে। দ্বিতীয় বাক্য মাঝখানে আছে। তৃতীয় বাক্য শেষে আছে।"
    off_snap = compute_mid_clip_seek_offset(20.0, 35.0, 15.0, 30.0, three_sents)
    assert off_snap is not None and 9.0 <= off_snap <= 11.0
    # Landing near the very start plays full sentence from 0.0s
    assert compute_mid_clip_seek_offset(20.0, 35.0, 15.0, 20.4, three_sents) == 0.0
    # Landing in the final < 0.45s tail returns None (skip tiny fragment)
    assert compute_mid_clip_seek_offset(20.0, 35.0, 15.0, 34.7, three_sents) is None

    # Smooth ramp down when audio gets ahead of video
    nxt_down, des_down = compute_smooth_tempo_step(
        1.25, rem_audio_s=2.0, avail_wall_s=2.8, dt_s=0.04,
        min_audio_speed=0.85, max_audio_speed=1.40, max_video_speed=1.00,
    )
    assert des_down == pytest.approx(0.85)
    assert 1.23 <= nxt_down < 1.25  # gentle step down, never instant drop

    class _OffsetDubPlayer(_FakeDubPlayer):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[int, float, float]] = []

        def play(
            self,
            seg_id: int,
            path: Path | None = None,
            tempo: float = 1.0,
            volume: int = 100,
            *,
            start_offset_s: float = 0.0,
            known_duration: float | None = None,
        ) -> None:
            self.calls.append((seg_id, tempo, start_offset_s))
            self.played.append(seg_id)
            self.is_idle = False

    mpv = _FakeMpv()
    mpv.time_pos = 35.0
    dub_player = _OffsetDubPlayer()
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._asr_until = 50.0
    timeline._finished = True
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 50.0

    c1 = tmp_path / "long_seg.mp3"
    c2 = tmp_path / "next_seg.mp3"
    c1.write_bytes(b"1")
    c2.write_bytes(b"2")

    s1 = DubSegment(
        id=1, src_start=20.0, src_end=35.0, src_text="Long sentence.", dst_text=three_sents,
        clip_path=c1, clip_duration=15.0, status="ready",
    )
    s2 = DubSegment(
        id=2, src_start=35.5, src_end=40.0, src_text="Next.", dst_text="পরের বাক্য।",
        clip_path=c2, clip_duration=4.0, status="ready",
    )
    timeline.add_segments([s1, s2])

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    ctrl._active = True
    ctrl._waiting_for_startup = False
    cap_progs: list[float] = []
    ctrl.caption_progress_changed.connect(cap_progs.append)

    # 1. Seek back 5s from 35s to 30s -> starts near 10s offset, tempo ~1.0x, caption jumps to ~0.67
    assert ctrl.handle_seek(30.0, "v.mp4", 50.0, 0) is True
    mpv.time_pos = 30.0
    ctrl._on_tick()
    assert dub_player.calls
    seg_id, tempo, off = dub_player.calls[-1]
    assert seg_id == 1
    assert 9.0 <= off <= 11.0
    assert 0.85 <= tempo <= 1.15  # NOT rushed at 1.40x!
    assert cap_progs and 0.60 <= cap_progs[-1] <= 0.75

    # 2. Seek back another 5s to 25s -> recomputes offset near 5s cleanly (never stuck/skipped)
    dub_player.is_idle = True
    assert ctrl.handle_seek(25.0, "v.mp4", 50.0, 0) is True
    mpv.time_pos = 25.0
    ctrl._on_tick()
    assert dub_player.calls[-1][0] == 1
    assert 4.0 <= dub_player.calls[-1][2] <= 6.0

    # 3. Seek back to 20s -> plays full sentence cleanly from 0.0s
    dub_player.is_idle = True
    assert ctrl.handle_seek(20.0, "v.mp4", 50.0, 0) is True
    mpv.time_pos = 20.0
    ctrl._on_tick()
    assert dub_player.calls[-1][0] == 1
    assert dub_player.calls[-1][2] == 0.0

    # 4. Seek to 34.7s (tiny 0.3s tail) -> skips s1 cleanly instead of clipped fragment
    dub_player.is_idle = True
    assert ctrl.handle_seek(34.7, "v.mp4", 50.0, 0) is True
    assert 1 in ctrl._played_ids


def test_high_speed_dubbing_2_5x_and_4x_keeps_dub_active_muted_and_buffers(tmp_path: Path):
    """At 2.5x..4.0x, dubbing must stay active (never suspend to English) and follow 1x buffering/tempo rules."""
    import pytest
    from unittest.mock import MagicMock
    from PySide6.QtCore import QCoreApplication
    from livedub.config import AppConfig
    from livedub.dub.controller import SyncController
    from livedub.dub.timeline import ClipPlan, DubSegment, DubTimeline
    from livedub.player.dub_audio_player import DubAudioPlayer

    _ = QCoreApplication.instance() or QCoreApplication([])

    # 1. DubAudioPlayer clamps up to 8.0x (not 2.5x) so 4.0x + catch-up headroom works cleanly
    fake_mpv_inst = MagicMock()
    dap = DubAudioPlayer()
    dap._mpv = fake_mpv_inst
    clip = tmp_path / "hi.mp3"
    clip.write_bytes(b"audio")
    dap.play(1, clip, tempo=4.0, volume=100)
    assert fake_mpv_inst.speed == pytest.approx(4.0)
    dap.set_tempo(5.6)
    assert fake_mpv_inst.speed == pytest.approx(5.6)
    dap.set_tempo(9.5)
    assert fake_mpv_inst.speed == pytest.approx(8.0)

    # 2. SyncController never suspends at 2.5x or 4.0x, keeps English ducked, updates active tempo immediately,
    #    and buffers/pauses video when dub audio is not ready ahead.
    cfg = AppConfig()
    cfg.dub.enabled = True
    cfg.dub.original_volume_during_speech = 0
    cfg.dub.original_volume_otherwise = 0
    cfg.dub.min_audio_speed = 0.95
    cfg.dub.max_audio_speed = 1.40
    cfg.dub.resume_lookahead_seconds = 8
    cfg.dub.buffer_seconds = 90

    mpv = _FakeMpv()
    mpv.speed = 4.0
    mpv.is_paused = False
    mpv.time_pos = 10.0

    class _TempoDubPlayer(_FakeDubPlayer):
        def __init__(self) -> None:
            super().__init__()
            self.tempos: list[float] = []

        def set_tempo(self, t: float) -> None:
            self.tempos.append(t)

    dub_player = _TempoDubPlayer()
    duck = MagicMock()
    timeline = DubTimeline()
    timeline._window_start = 0.0
    timeline._asr_until = 60.0
    timeline._ready_until = 60.0
    pipeline = MagicMock()
    pipeline.generation = 1
    pipeline.is_degraded = False
    pipeline._duration = 120.0

    s1 = DubSegment(
        id=1, src_start=8.0, src_end=16.0, src_text="Hello world.", dst_text="হ্যালো ওয়ার্ল্ড।",
        clip_path=clip, clip_duration=8.0, status="ready", plan=ClipPlan(start=8.0, tempo=1.0),
    )
    s2 = DubSegment(
        id=2, src_start=16.5, src_end=24.5, src_text="Next sentence.", dst_text="পরের বাক্য।",
        clip_path=clip, clip_duration=8.0, status="ready",
    )
    timeline.add_segments([s1, s2])

    ctrl = SyncController(cfg, mpv, dub_player, duck, timeline, pipeline)
    toasts: list[str] = []
    ctrl.toast_requested.connect(toasts.append)

    # Starting directly at 4.0x must NOT suspend dubbing or unmute original audio
    ctrl.start_for_media("v.mp4", 120.0, 10.0, 0)
    assert ctrl._speed_suspended is False
    assert ctrl._user_speed == pytest.approx(4.0)
    assert duck.configure.call_args.kwargs["dub_active"] is True
    assert mpv.muted is True

    # Live switching 1.0x -> 2.5x -> 4.0x mid-sentence must keep dub active & immediately snap active clip tempo
    ctrl._waiting_for_startup = False
    ctrl._active_seg = s1
    dub_player.is_idle = False
    dub_player.stop = MagicMock()
    ctrl.handle_user_speed_change(1.0)
    ctrl.handle_user_speed_change(2.5)
    assert ctrl._speed_suspended is False
    assert dub_player.stop.call_count == 0
    assert dub_player.tempos[-1] == pytest.approx(2.5)
    assert "dub.speed_suspended" not in toasts
    assert duck.configure.call_args.kwargs["dub_active"] is True

    ctrl.handle_user_speed_change(4.0)
    assert ctrl._speed_suspended is False
    assert dub_player.tempos[-1] == pytest.approx(4.0)
    assert s1.plan is not None and s1.plan.tempo == pytest.approx(4.0)
    assert mpv.muted is True

    # When dub audio isn't ready at 4.0x, video pauses and buffers just like 1.0x (barrier_pad = 0.80s)
    timeline._ready_until = 10.5
    timeline._asr_until = 10.5
    ctrl._queue = []
    ctrl._active_seg = None
    dub_player.is_idle = True
    mpv.time_pos = 10.0
    mpv.is_paused = False
    ctrl._on_tick()
    assert ctrl._buffering is True
    assert mpv.is_paused is True

    # Ahead = 20.0s (< 8 * 4 = 32.0s media lookahead) stays buffering; >= 32.0s resumes playback
    timeline._ready_until = 30.0
    timeline._asr_until = 30.0
    ctrl._on_tick()
    assert ctrl._buffering is True
    timeline._ready_until = 43.0
    timeline._asr_until = 43.0
    ctrl._on_tick()
    assert ctrl._buffering is False
    assert mpv.is_paused is False

    # EOF with remaining dub clip at 4.0x still waits just like 1.0x
    dub_player.is_idle = False
    assert ctrl.handle_eof() is True













