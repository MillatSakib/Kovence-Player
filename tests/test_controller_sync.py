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
