"""Unit and closed-loop simulation tests for dual-regime SmoothSpeedController."""

from __future__ import annotations

import pytest

from livedub.dub.planner import SmoothSpeedController, compute_smooth_tempo_step
from livedub.dub.timeline import DubSegment


def _seg(sid: int, s: float, e: float, dur: float) -> DubSegment:
    return DubSegment(
        id=sid,
        src_start=s,
        src_end=e,
        src_text="src",
        dst_text="ক" * 40,
        clip_duration=dur,
        status="ready",
    )


def _run_sim(
    segs: list[DubSegment],
    *,
    max_drift: float = 5.0,
    init_lag: float = 0.0,
    dt: float = 0.04,
    max_a: float = 1.40,
    min_a: float = 0.95,
) -> dict[str, float]:
    ctrl = SmoothSpeedController()
    ctrl.reset(base_rate=1.0, min_audio_speed=min_a, max_audio_speed=max_a)
    vid = segs[0].src_start + init_lag
    idx = 0
    rem = float(segs[0].clip_duration or 0.0)
    rate = ctrl.decide_chunk_start(
        segs[0],
        segs[1:9],
        vid,
        max_drift_s=max_drift,
        min_audio_speed=min_a,
        max_audio_speed=max_a,
    )
    max_rate = rate
    max_boundary_jump = 0.0
    max_lag = init_lag
    max_slew_in = 0.0
    max_slew_out = 0.0
    prev_rate = rate
    retarget_t = 0.0
    t = 0.0
    while idx < len(segs) and t < 180.0:
        seg = segs[idx]
        dur = max(0.05, float(seg.clip_duration or 0.0))
        prog = max(0.0, min(1.0, 1.0 - rem / dur))
        lag = max(0.0, vid - (seg.src_start + prog * (seg.src_end - seg.src_start)))
        max_lag = max(max_lag, lag)

        retarget_t += dt
        if retarget_t >= 0.16:
            _, lag_s = ctrl.update_mid_chunk_target(
                seg,
                segs[idx + 1 : idx + 9],
                vid,
                rem,
                dt_s=retarget_t,
                max_drift_s=max_drift,
                min_audio_speed=min_a,
                max_audio_speed=max_a,
            )
            retarget_t = 0.0
        else:
            lag_s = lag
        rate = ctrl.step_ramp(
            dt,
            min_audio_speed=min_a,
            max_audio_speed=max_a,
            lag_s=lag_s,
            max_drift_s=max_drift,
        )
        slew = abs(rate - prev_rate) / dt
        if lag_s <= max_drift:
            max_slew_in = max(max_slew_in, slew)
        else:
            max_slew_out = max(max_slew_out, slew)
        prev_rate = rate
        max_rate = max(max_rate, rate)
        vid += dt
        rem -= rate * dt
        t += dt

        if rem <= 0.0:
            end_rate = rate
            ctrl.note_chunk_finished(vid)
            idx += 1
            if idx < len(segs):
                nxt = segs[idx]
                if vid < nxt.src_start:
                    vid = nxt.src_start
                rem = float(nxt.clip_duration or 0.0)
                new_rate = ctrl.decide_chunk_start(
                    nxt,
                    segs[idx + 1 : idx + 9],
                    vid,
                    max_drift_s=max_drift,
                    min_audio_speed=min_a,
                    max_audio_speed=max_a,
                )
                max_boundary_jump = max(max_boundary_jump, abs(new_rate - end_rate))
                rate = new_rate
                prev_rate = new_rate
                retarget_t = 0.0
    return {
        "max_rate": max_rate,
        "max_boundary_jump": max_boundary_jump,
        "max_lag": max_lag,
        "max_slew_in": max_slew_in,
        "max_slew_out": max_slew_out,
        "final_rate": rate,
    }


def test_single_dense_sentence_absorbed_smoothly_without_spike():
    segs = [_seg(i + 1, i * 4.2, i * 4.2 + 4.0, 5.6 if i == 1 else 3.7) for i in range(12)]
    res = _run_sim(segs, max_drift=5.0)
    assert res["max_rate"] <= 1.05
    assert res["max_boundary_jump"] <= 0.041
    assert res["max_lag"] <= 2.0
    assert res["max_slew_in"] <= 0.085


def test_sustained_overflow_converges_steadily_within_drift_window():
    segs = [_seg(i + 1, i * 4.2, i * 4.2 + 4.0, 4.70) for i in range(20)]
    res = _run_sim(segs, max_drift=5.0)
    assert 1.08 <= res["max_rate"] <= 1.16
    assert res["max_boundary_jump"] <= 0.041
    assert res["max_lag"] <= 5.0
    assert res["max_slew_in"] <= 0.085


def test_dual_regime_ramp_slow_inside_drift_fast_outside():
    # Inside 5.0s window (lag=3.0s): calm ramp <= 0.08x/s
    nxt_in, _ = compute_smooth_tempo_step(
        1.0,
        rem_audio_s=5.0,
        avail_wall_s=3.5,
        dt_s=0.10,
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        max_video_speed=1.50,
        lag_s=3.0,
        max_drift_s=5.0,
    )
    assert nxt_in == pytest.approx(1.008, abs=0.002)

    # Beyond 5.0s window (lag=7.0s): fast recalibration >= 0.25x/s
    nxt_out, _ = compute_smooth_tempo_step(
        1.0,
        rem_audio_s=5.0,
        avail_wall_s=3.5,
        dt_s=0.10,
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        max_video_speed=1.50,
        lag_s=7.0,
        max_drift_s=5.0,
    )
    assert (nxt_out - 1.0) / 0.10 >= 0.45

    # Changing max_drift_s dynamically shifts the regime knee (at lag=3.0s, max_drift=2.0s triggers fast recalibration)
    nxt_tight, _ = compute_smooth_tempo_step(
        1.0,
        rem_audio_s=5.0,
        avail_wall_s=3.5,
        dt_s=0.10,
        min_audio_speed=0.95,
        max_audio_speed=1.40,
        max_video_speed=1.50,
        lag_s=3.0,
        max_drift_s=2.0,
    )
    assert (nxt_tight - 1.0) / 0.10 >= 0.45


def test_sudden_over_threshold_drift_recalibrates_and_relaxes_smoothly():
    segs = [_seg(i + 1, i * 4.2, i * 4.2 + 4.0, 3.8) for i in range(16)]
    res = _run_sim(segs, max_drift=5.0, init_lag=6.8)
    assert res["max_rate"] == pytest.approx(1.40)
    assert res["final_rate"] == pytest.approx(1.00, abs=0.002)
    assert res["max_boundary_jump"] <= 0.13  # relaxes gracefully across pauses/lead


def test_mid_chunk_recalibration_ramps_fast_beyond_max_drift():
    ctrl = SmoothSpeedController()
    ctrl.reset(base_rate=1.0, min_audio_speed=0.95, max_audio_speed=1.40)
    s0 = _seg(1, 0.0, 4.0, 4.0)
    s1 = _seg(2, 4.2, 8.2, 4.0)
    ctrl.decide_chunk_start(s0, [s1], 0.0, max_drift_s=5.0)
    assert ctrl.current_rate == pytest.approx(1.0)

    # Suddenly lag jumps to 6.8s mid-session -> recalibration must climb rapidly toward 1.40x
    for _ in range(10):
        _, lag_s = ctrl.update_mid_chunk_target(s0, [s1], 6.8, 3.5, dt_s=0.10, max_drift_s=5.0)
        ctrl.step_ramp(0.10, min_audio_speed=0.95, max_audio_speed=1.40, lag_s=lag_s, max_drift_s=5.0)
    assert ctrl.current_rate >= 1.30
    assert lag_s > 5.0


def test_settings_dialog_exposes_max_live_drift_default_5s(tmp_path):
    from PySide6.QtWidgets import QApplication
    from unittest.mock import MagicMock

    from livedub.config import AppConfig
    from livedub.paths import AppPaths
    from livedub.ui.settings_dialog import SettingsDialog

    _ = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    paths = AppPaths(config_override=tmp_path / "config.json")
    dlg = SettingsDialog(
        cfg,
        paths,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        [],
    )
    try:
        assert dlg.spn_max_drift.value() == pytest.approx(5.0)
        dlg.spn_max_drift.setValue(3.5)
        assert dlg._collect_ui_to_cfg() is True
        assert dlg._cfg.dub.max_drift_seconds == pytest.approx(3.5)
    finally:
        dlg.close()


def test_tts_fit_to_target_false_preserves_natural_audio_and_cache(tmp_path, monkeypatch):
    from livedub.dub import tts as tts_mod
    from livedub.dub.cache import CacheManager
    from livedub.dub.tts import AutoTTSProvider, EdgeTTSProvider

    fake_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x22TSSE" + (b"\x00" * 600)
    edge = EdgeTTSProvider(concurrency=1)
    auto = AutoTTSProvider(edge, tmp_path / "models")
    cache = CacheManager(tmp_path / "cache.db")
    fit_called = []
    try:
        monkeypatch.setattr(auto.mithi, "is_available", lambda _l: False)
        monkeypatch.setattr(
            edge,
            "synthesize_cached_bytes",
            lambda _c, txt, voice, rate, pitch, volume, **_kw: ("k_nat", fake_mp3, 12.0),
        )
        monkeypatch.setattr(
            tts_mod,
            "maybe_fit_cached_tts_bytes",
            lambda *a, **kw: (fit_called.append(True) or (fake_mp3, 8.0)),
        )
        key, data, dur = auto.synthesize_cached_bytes(
            cache,
            "একটি দীর্ঘ স্বাভাবিক বাংলা বাক্য।",
            "bn-BD-PradeepNeural",
            "+0%",
            "+0Hz",
            "+0%",
            engine="edge",
            target_duration_s=5.0,
            adaptive_rate=False,
            fit_to_target=False,
        )
        assert key == "k_nat"
        assert data == fake_mp3
        assert dur == pytest.approx(12.0)
        assert fit_called == []
        assert auto.current_thread_effective_rate() == "+0%"
    finally:
        edge.shutdown()
        cache.close()


def test_pipeline_fallbacks_never_bake_estimated_edge_rate(tmp_path, monkeypatch):
    from livedub.config import AppConfig
    from livedub.dub.cache import CacheManager
    from livedub.dub.pipeline import DubPipeline
    from livedub.dub.timeline import DubSegment, DubTimeline
    from livedub.dub.tts import EdgeTTSProvider, OfflineTTSUnavailableError
    from livedub.utils.cancel import CancellationToken

    cfg = AppConfig()
    cfg.tts.rate = "+0%"
    cfg.tts.voice = "bn-BD-PradeepNeural"
    cache = CacheManager(tmp_path / "cache.db")
    tl = DubTimeline()
    pipe = DubPipeline(cfg, cache, EdgeTTSProvider(concurrency=1), tl, tmp_path / "models")
    seen_rates: list[str] = []
    seen_fit: list[object] = []
    try:
        # 1. Primary raises OfflineTTSUnavailableError -> fallback must stay +0%, never _estimate_edge_rate
        monkeypatch.setattr(
            pipe._auto_tts,
            "synthesize_cached_bytes",
            lambda *a, **kw: (seen_fit.append(kw.get("fit_to_target")), (_ for _ in ()).throw(OfflineTTSUnavailableError("no mithi")))[1],
        )
        monkeypatch.setattr(
            pipe._auto_tts.edge,
            "synthesize_cached_bytes",
            lambda _c, _t, _v, rate, _p, _vol, **_kw: (seen_rates.append(rate), ("k_fb", b"ID3" + b"\x00" * 600, 9.0))[1],
        )
        monkeypatch.setattr(pipe, "_estimate_edge_rate", lambda *_a, **_k: "+35%")
        seg = DubSegment(id=1, src_start=0.0, src_end=4.0, src_text="Long.", dst_text="অনেক লম্বা বাংলা বাক্য।")
        outcome = pipe._prepare_segment_tts(seg, 4.0, 0, CancellationToken(0))
        assert outcome.new_status == "ready"
        assert seen_fit == [False]
        assert seen_rates == ["+0%"]
        assert outcome.clip_rate == "+0%"

        # 2. Inline sibling rescue also stays +0% (never +20% / +35%)
        sib_rates: list[str] = []
        call_n = [0]

        def _primary_no_audio(_c, _t, voice, rate, *_a, **_kw):
            call_n[0] += 1
            if call_n[0] == 1:
                raise RuntimeError("No audio was received")
            sib_rates.append(rate)
            return "k_sib", b"ID3" + b"\x00" * 600, 9.0

        monkeypatch.setattr(pipe._auto_tts, "synthesize_cached_bytes", _primary_no_audio)
        cfg.tts.engine = "edge"
        out2 = pipe._prepare_segment_tts(seg, 4.0, 0, CancellationToken(0))
        assert out2.new_status == "ready"
        assert sib_rates == ["+0%"]
    finally:
        pipe.shutdown()
        pipe._auto_tts.edge.shutdown()
        cache.close()


def test_user_speed_coupling_and_integrator_silence_decay():
    ctrl = SmoothSpeedController()
    ctrl.reset(base_rate=1.5, min_audio_speed=0.95, max_audio_speed=1.40)
    s0 = _seg(1, 0.0, 6.0, 6.0)
    s1 = _seg(2, 6.2, 12.2, 6.0)
    # At 1.5x video speed, audio must track around 1.5x (not capped at 1.40x!)
    start_r = ctrl.decide_chunk_start(
        s0, [s1], 0.0, user_speed=1.5, min_audio_speed=0.95, max_audio_speed=1.40, max_drift_s=5.0
    )
    assert start_r >= 1.48

    # Lagging at 1.5x gets headroom above 1.5x (up to min(2.0, 1.5 * 1.25) = 1.875x)
    h_r, _, _, _ = ctrl.compute_horizon_rate(
        s0, [s1], 9.0, 6.0, user_speed=1.5, min_audio_speed=0.95, max_audio_speed=1.40, max_drift_s=5.0
    )
    assert h_r > 1.55

    # Slow-motion 0.75x video lowers floor cleanly to 0.75x
    ctrl.reset(base_rate=0.75, min_audio_speed=0.95, max_audio_speed=1.40)
    slow_r = ctrl.decide_chunk_start(
        s0, [s1], 0.0, user_speed=0.75, min_audio_speed=0.95, max_audio_speed=1.40, max_drift_s=5.0
    )
    assert slow_r == pytest.approx(0.75, abs=0.02)

    # Zero deadzone in integrator (0.17 * max_drift decays cleanly instead of freezing)
    ctrl.reset(base_rate=1.0, min_audio_speed=0.95, max_audio_speed=1.40)
    ctrl.update_mid_chunk_target(s0, [s1], 3.0, 4.0, dt_s=0.25, max_drift_s=5.0)
    grown = ctrl.integrator
    assert grown > 0.0
    ctrl.update_mid_chunk_target(s0, [s1], 0.85, 5.5, dt_s=0.25, max_drift_s=5.0)
    assert ctrl.integrator < grown

    # Long silence gap (>= 4.0s) resets accumulated integrator to 0.0
    ctrl.note_chunk_finished(6.0)
    ctrl.decide_chunk_start(s1, [], 10.5, max_drift_s=5.0)
    assert ctrl.integrator == 0.0


def test_controller_unifies_drift_hold_suppresses_ff_and_smooths_mid_clip_seek():
    from PySide6.QtCore import QCoreApplication, QObject, Signal
    from livedub.config import AppConfig
    from livedub.dub.controller import SyncController
    from livedub.dub.timeline import ClipPlan, DubTimeline, Slow

    _ = QCoreApplication.instance() or QCoreApplication([])

    class _MPV(QObject):
        def __init__(self):
            super().__init__()
            self.time_pos = 10.0
            self.speed = 1.0
            self.is_paused = False
            self.is_eof = False

        def set_speed(self, spd: float):
            self.speed = spd

        def pause(self):
            self.is_paused = True

        def play(self):
            self.is_paused = False

        def set_volume(self, _v): pass
        def set_mute(self, _m): pass

    class _Dub(QObject):
        finished = Signal(int)

        def __init__(self):
            super().__init__()
            self.is_idle = False
            self.played: list[tuple[int, float, float]] = []

        def play(self, seg_id, _p, tempo=1.0, volume=100, start_offset_s=0.0, **_kw):
            self.is_idle = False
            self.played.append((seg_id, tempo, start_offset_s))

        def stop(self): self.is_idle = True
        def set_volume(self, _v): pass
        def set_mute(self, _m): pass
        def set_tempo(self, _t): pass
        def remaining_audio_seconds(self): return 4.0
        def remaining_wall_seconds(self): return 3.5

    class _Pipe(QObject):
        network_degraded = Signal(bool, str)
        startup_ready = Signal(int)
        error_occurred = Signal(str)
        is_degraded = False
        generation = 1
        _duration = 60.0
        _file_path = "x.mp4"
        _audio_track = 0
        is_running = True

        def update_playhead(self, _p): pass

    class _Duck:
        def configure(self, *a, **k): pass
        def reset(self): pass
        def set_ducked(self, _d): pass
        def set_fallback_unmute(self, _f): pass

    cfg = AppConfig()
    cfg.dub.sync_tolerance_seconds = 2.0
    cfg.dub.max_drift_seconds = 5.0
    cfg.dub.overflow_strategy = "pause_video"
    cfg.dub.max_video_speed = 1.50
    mpv, dub, pipe, tl = _MPV(), _Dub(), _Pipe(), DubTimeline()
    ctrl = SyncController(cfg, mpv, dub, _Duck(), tl, pipe)
    ctrl._active = True
    ctrl._waiting_for_startup = False

    # 1. Unified hold threshold: plan_segments uses max(2.0, 5.0 + 2.5) = 7.5s
    assert ctrl._planner_cfg().sync_tolerance == pytest.approx(7.5)

    # 2. Suppresses video fast-forward while audio is actively sped up (> 1.04x)
    s1 = _seg(1, 0.0, 5.0, 5.0)
    s1.plan = ClipPlan(start=0.0, tempo=1.20, hold=0.0, slow=Slow(from_t=0.0, to_t=12.0, factor=1.50))
    s2 = _seg(2, 12.0, 16.0, 4.0)
    s2.plan = ClipPlan(start=12.0, tempo=1.0, hold=0.0)
    ctrl._active_seg = s1
    ctrl._queue = [s2]
    ctrl._speed_ctrl.seed_pace(1.20)
    ctrl._last_applied_tempo = 1.20
    ctrl._last_applied_tempo_seg_id = s1.id
    mpv.time_pos = 4.0
    tl.mark_asr_window_done(30.0, is_last=False)
    ctrl._on_tick()
    assert mpv.speed == pytest.approx(1.0)

    # 3. Mid-clip seek preserves chars/sec EMA and starts gently near 1.0x (never slams to 1.40x)
    ctrl._speed_ctrl.observe_chunk_duration("ক" * 60, 4.0)
    ema_before = ctrl._speed_ctrl._chars_per_sec_ema
    ctrl._speed_ctrl._has_active_pace = False
    s_seek = _seg(3, 20.0, 35.0, 15.0)
    s_seek.clip_bytes = b"OggS-fake"
    s_seek.plan = ClipPlan(start=20.0, tempo=1.40, hold=0.0)
    ctrl._pending_clip_offsets[3] = 10.0
    mpv.time_pos = 30.0
    dub.is_idle = True
    ctrl._start_clip(s_seek)
    # EMA evolved smoothly from ema_before (NOT wiped back to DEFAULT_CHARS_PER_SEC=13.5)
    assert ctrl._speed_ctrl._chars_per_sec_ema == pytest.approx(ema_before * 0.85 + 8.0 * 0.15)
    assert dub.played[-1][1] <= 1.13
    assert dub.played[-1][2] == pytest.approx(10.0)
