"""Table-driven unit tests for SyncPlanner (planner.py)."""

import pytest

from livedub.dub.planner import PlannerConfig, PlannerState, plan_segments
from livedub.dub.timeline import DubSegment


def _seg(sid: int, s: float, e: float, clip_dur: float) -> DubSegment:
    return DubSegment(
        id=sid,
        src_start=s,
        src_end=e,
        src_text="src",
        dst_text="dst",
        clip_duration=clip_dur,
        status="ready",
    )


def test_fits_slot_no_tempo():
    segs = [_seg(1, 0.0, 4.0, 3.5), _seg(2, 5.0, 8.0, 2.5)]
    st = PlannerState()
    plan_segments(segs, st, PlannerConfig())
    assert segs[0].plan.tempo == 1.0
    assert segs[0].plan.hold == 0.0
    assert segs[1].plan.tempo == 1.0
    assert segs[1].plan.start == pytest.approx(5.0)


def test_tempo_up_within_max():
    # Slot is 4.0s (next starts at 4.05, available = 4.0), clip is 4.8s -> tempo 1.20 <= 1.30
    segs = [_seg(1, 0.0, 4.0, 4.8), _seg(2, 4.05, 8.0, 2.0)]
    st = PlannerState()
    plan_segments(segs, st, PlannerConfig(max_audio_speed=1.30))
    assert segs[0].plan.tempo == pytest.approx(1.20)
    assert segs[0].plan.hold == 0.0


def test_worked_example_pause_video_above_tolerance():
    # §8.4 worked example: 4.0s slot with 6.2s clip -> tempo 1.30 -> occupies 4.77s -> +0.77s lag
    # Repeat until cumulative lateness > 2.0s -> hold applied and lateness resets to 0
    segs = [
        _seg(1, 0.0, 4.0, 6.2),
        _seg(2, 4.05, 8.05, 6.2),
        _seg(3, 8.10, 12.10, 6.2),
        _seg(4, 12.15, 16.15, 6.2),
    ]
    cfg = PlannerConfig(max_audio_speed=1.30, overflow_strategy="pause_video", sync_tolerance=2.0)
    st = PlannerState()
    plan_segments(segs, st, cfg)

    assert segs[0].plan.tempo == pytest.approx(1.30)
    assert segs[0].plan.hold == 0.0
    # seg 1 lateness ~ 0.72s <= 2.0
    assert segs[1].plan.hold == 0.0
    # seg 2 lateness ~ 1.44s <= 2.0
    assert segs[2].plan.hold == 0.0
    # seg 3 lateness > 2.0 -> hold > 2.0 and start == s (lateness reset to 0)
    assert segs[3].plan.hold > 2.0
    assert segs[3].plan.start == pytest.approx(12.15)


def test_slow_video_and_clamp_remainder_hold():
    # First clip overflows heavily so second clip has lateness = 3.0s > tolerance 1.0s
    segs = [_seg(1, 0.0, 2.0, 6.5), _seg(2, 2.05, 4.05, 2.0)]
    # 6.5 / 1.30 = 5.0s -> audio_free = 5.0 -> lateness at s=2.05 is 2.95s
    # win = 2.05s. min_video_speed = 0.70 -> max stretched = 2.05 * (1/0.7 - 1) = 0.878s
    # remainder hold = 2.95 - 0.878 = ~2.07s
    cfg = PlannerConfig(
        max_audio_speed=1.30,
        overflow_strategy="slow_video",
        sync_tolerance=1.0,
        min_video_speed=0.70,
    )
    st = PlannerState()
    plan_segments(segs, st, cfg)
    assert segs[1].plan.slow is not None
    assert segs[1].plan.slow.factor == pytest.approx(0.70)
    assert segs[1].plan.hold == pytest.approx(2.95 - 2.05 * (1.0 / 0.70 - 1.0), abs=0.05)


def test_none_strategy_never_holds_or_slows():
    segs = [_seg(1, 0.0, 2.0, 6.5), _seg(2, 2.05, 4.05, 2.0)]
    cfg = PlannerConfig(max_audio_speed=1.30, overflow_strategy="none", sync_tolerance=0.5)
    st = PlannerState()
    plan_segments(segs, st, cfg)
    assert segs[1].plan.hold == 0.0
    assert segs[1].plan.slow is None
    assert segs[1].plan.start == pytest.approx(5.0)


def test_user_speed_scaling():
    segs = [_seg(1, 10.0, 14.0, 2.0)]
    st = PlannerState()
    plan_segments(segs, st, PlannerConfig(), user_speed=2.0)
    assert segs[0].plan.start == pytest.approx(5.0)
    assert segs[0].plan.tempo == 1.0
