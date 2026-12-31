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


def test_adaptive_pacing_matches_gap_with_tiny_dari_pause():
    # Sentence 0 ends at 5.0s, Sentence 1 starts at 6.2s (1.2s inter-sentence video gap).
    # Spoken Bangla clip is 4.8s -> adapts speed smoothly down so it ends at 5.98s,
    # leaving an exact 0.22s natural full-stop pause before Sentence 1 begins at 6.20s!
    segs = [
        _seg(1, 0.0, 5.0, 4.8),
        _seg(2, 6.2, 10.0, 3.8),
        _seg(3, 25.0, 28.0, 2.5),  # > 6s long silent gap after Sentence 2
    ]
    cfg = PlannerConfig(
        max_audio_speed=1.30,
        min_audio_speed=0.78,
        inter_sentence_gap=0.22,
        max_bridge_gap=6.0,
    )
    st = PlannerState()
    plan_segments(segs, st, cfg)

    assert segs[0].plan is not None and segs[1].plan is not None and segs[2].plan is not None
    expected_tempo0 = 4.8 / (6.2 - 0.22)
    assert segs[0].plan.tempo == pytest.approx(expected_tempo0, abs=1e-3)
    end0 = segs[0].plan.start + (4.8 / segs[0].plan.tempo)
    assert (segs[1].plan.start - end0) == pytest.approx(0.22, abs=1e-3)

    # Genuine long 15s silence (> max_bridge_gap=6.0): must NOT stretch clip across 15s of screen silence
    assert segs[1].plan.tempo >= 0.78
    end1 = segs[1].plan.start + (3.8 / segs[1].plan.tempo)
    assert end1 < 12.0


def test_adaptive_video_fast_forward_keeps_voice_natural():
    # Sentence 0 has clip=4.2s inside a [0.0..6.0] window. Instead of slowing voice down,
    # video smoothly fast-forwards across [0.0..6.0] at 6.0 / (4.2 + 0.22) = 1.357x
    # while voice stays at a natural 1.00x!
    segs = [
        _seg(1, 0.0, 4.0, 4.2),
        _seg(2, 6.0, 10.0, 3.8),
    ]
    cfg = PlannerConfig(
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        min_video_speed=0.80,
        max_video_speed=1.50,
        inter_sentence_gap=0.22,
        max_bridge_gap=6.0,
    )
    st = PlannerState()
    plan_segments(segs, st, cfg)

    assert segs[0].plan is not None and segs[1].plan is not None
    assert segs[0].plan.tempo == pytest.approx(1.0)
    assert segs[1].plan.slow is not None
    assert segs[1].plan.slow.from_t == pytest.approx(0.0)
    assert segs[1].plan.slow.to_t == pytest.approx(6.0)
    assert segs[1].plan.slow.factor == pytest.approx(6.0 / 4.42, abs=1e-3)
    assert segs[1].plan.hold == 0.0
    assert segs[1].plan.start == pytest.approx(6.0)


def test_adaptive_caps_video_ff_and_fast_forwards_long_screen_pause():
    # Long silent screen pause (orig_gap = 17s > max_bridge_gap=6s):
    # keeps voice at 1.00x during talking, then fast-forwards silent tail [e..nxt] at max_video_speed.
    segs = [
        _seg(1, 0.0, 3.0, 2.8),
        _seg(2, 20.0, 23.0, 2.5),
    ]
    cfg = PlannerConfig(
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        min_video_speed=0.80,
        max_video_speed=1.50,
        inter_sentence_gap=0.22,
        max_bridge_gap=6.0,
    )
    st = PlannerState()
    plan_segments(segs, st, cfg)

    assert segs[0].plan is not None and segs[1].plan is not None
    assert segs[0].plan.tempo == pytest.approx(1.0)
    assert segs[1].plan.slow is not None
    assert segs[1].plan.slow.from_t >= 3.0
    assert segs[1].plan.slow.to_t == pytest.approx(20.0)
    assert segs[1].plan.slow.factor == pytest.approx(1.50)
    assert segs[1].plan.start == pytest.approx(20.0)


def test_adaptive_slow_video_overflow_proactive_and_replan_no_double_count():
    from livedub.dub.planner import plan_active_transition

    cfg = PlannerConfig(
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        min_video_speed=0.80,
        max_video_speed=1.50,
        overflow_strategy="slow_video",
        sync_tolerance=2.0,
        inter_sentence_gap=0.22,
        max_bridge_gap=6.0,
    )
    # 1. Single long clip (11.2s in 5.0s slot) speeds voice up to max 1.40x (8.0s) and proactively
    # slows video across [0.0..5.0] to min_video_speed=0.80x so lag drains smoothly.
    segs = [_seg(1, 0.0, 4.8, 11.2), _seg(2, 5.0, 9.0, 2.0)]
    st = PlannerState()
    plan_segments(segs, st, cfg)
    assert segs[0].plan is not None and segs[0].plan.tempo == pytest.approx(1.40)
    assert segs[1].plan is not None and segs[1].plan.slow is not None
    assert segs[1].plan.slow.from_t == pytest.approx(0.0)
    assert segs[1].plan.slow.to_t == pytest.approx(5.0)
    assert segs[1].plan.slow.factor == pytest.approx(0.80)

    # 2. Mid-clip replanning at cur_wall=3.0s must never double-count already-elapsed [0..3s] window
    segs_re = [_seg(1, 0.0, 2.0, 9.0), _seg(2, 4.0, 8.0, 3.0)]
    segs_re[0].plan = segs[0].plan
    segs_re[0].plan.tempo = 1.0  # force overflow past sync_tolerance at cur_wall=3.0
    st2 = PlannerState(audio_free=3.0, prev_start=3.0, win_floor=3.0)
    plan_active_transition(3.0, segs_re[0], segs_re[1], st2, cfg, active_remaining_wall=4.0)
    plan_segments([segs_re[1]], st2, cfg, now_wall=3.0)
    assert segs_re[1].plan is not None
    assert segs_re[1].plan.slow is not None
    assert segs_re[1].plan.slow.from_t >= 3.0 - 1e-6

    # 3. Idle late segment arriving past src_start speeds up toward max_audio_speed instead of 1.0x
    late_seg = [_seg(10, 40.0, 44.0, 3.5), _seg(11, 44.5, 48.0, 2.0)]
    st3 = PlannerState(audio_free=42.0, prev_start=42.0, win_floor=42.0)
    plan_segments(late_seg, st3, cfg, now_wall=42.0)
    assert late_seg[0].plan is not None
    assert late_seg[0].plan.hold == 0.0
    assert late_seg[0].plan.tempo == pytest.approx(1.40)


def test_high_multiplier_user_speed_preserves_1x_rules_up_to_4x():
    from livedub.dub.planner import SmoothSpeedController

    # At 2.5x and 4.0x, relative audio bounds scale proportionally (1.40 * 2.5 = 3.50, 1.40 * 4.0 = 5.60)
    cfg = PlannerConfig(
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        min_video_speed=0.80,
        max_video_speed=1.50,
        overflow_strategy="pause_video",
        sync_tolerance=2.0,
        inter_sentence_gap=0.22,
        max_bridge_gap=6.0,
    )
    for spd in (2.5, 3.0, 4.0):
        segs = [
            _seg(1, 0.0, 6.0, 6.0),
            _seg(2, 6.2, 12.2, 6.0),
        ]
        st = PlannerState()
        plan_segments(segs, st, cfg, user_speed=spd)
        assert segs[0].plan is not None and segs[1].plan is not None
        assert segs[0].plan.tempo >= spd
        assert segs[0].plan.tempo <= spd * 1.40 + 1e-6
        assert segs[1].plan.hold == 0.0  # No fake holds caused by clamping audio to 1.40x/2.0x!

    ctrl = SmoothSpeedController()
    eff_floor, eff_max, base_pace = ctrl._effective_bounds(4.0, 0.95, 1.40)
    assert eff_floor == pytest.approx(0.95)
    assert base_pace == pytest.approx(4.0)
    assert eff_max == pytest.approx(5.60)

    # Lagging at 4.0x scales ramp rate and catch-up headroom proportionally
    s0 = _seg(1, 0.0, 6.0, 6.0)
    s1 = _seg(2, 6.2, 12.2, 6.0)
    ctrl.reset(base_rate=4.0, min_audio_speed=eff_floor, max_audio_speed=eff_max)
    r0 = ctrl.decide_chunk_start(
        s0, [s1], 0.0, user_speed=4.0, min_audio_speed=0.95, max_audio_speed=1.40, max_drift_s=5.0
    )
    assert r0 == pytest.approx(4.0, abs=0.05)
    h_r, lag_s, _, _ = ctrl.compute_horizon_rate(
        s0, [s1], 24.0, 6.0, user_speed=4.0, min_audio_speed=0.95, max_audio_speed=1.40, max_drift_s=5.0
    )
    assert lag_s == pytest.approx(6.0, abs=0.05)
    assert h_r > 4.8 and h_r <= 5.60
    ctrl.update_mid_chunk_target(
        s0, [s1], 24.0, 6.0, dt_s=0.25, user_speed=4.0, min_audio_speed=0.95, max_audio_speed=1.40, max_drift_s=5.0
    )
    stepped = ctrl.step_ramp(0.25, user_speed=4.0, min_audio_speed=0.95, max_audio_speed=1.40, lag_s=lag_s, max_drift_s=5.0)
    assert stepped > 4.10



