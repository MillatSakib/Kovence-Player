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
        pass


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



