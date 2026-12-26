"""Regression tests covering corner-case and Windows/Linux parity audit fixes."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from livedub.config import AppConfig, has_ai_endpoint_creds, validate_and_clamp
from livedub.dub.cache import CacheManager, make_asr_key
from livedub.dub.ledger import CoverageLedger, merge_intervals, subtract_intervals
from livedub.dub.planner import PlannerConfig, PlannerState, plan_segments
from livedub.dub.registry import DubSegmentRegistry
from livedub.dub.sentences import Sentence, _alpha_tokens, is_gibberish_text, reconcile_cross_window_boundary
from livedub.dub.stream import StreamManager
from livedub.dub.timeline import DubSegment, Slow
from livedub.dub.translate import (
    AITranslatorProvider,
    _clean_or_reject_foreign_script_for_target,
    parse_ai_extra_body,
)
from livedub.dub.tts import AutoTTSProvider, _fit_mp3_bytes_to_target_duration
from livedub.player.dub_audio_player import DubAudioPlayer
from livedub.player.ducking import DuckController
from livedub.player.mpv_backend import MpvBackend
from livedub.utils.single_instance import SingleInstanceManager, normalize_open_args


def test_config_handles_null_nonfinite_bool_and_localhost_ai():
    assert has_ai_endpoint_creds("http://localhost:11434/v1", "qwen3:8b", "") is True
    assert has_ai_endpoint_creds("http://127.0.0.1:11434/v1", "qwen3:8b", "") is True
    assert has_ai_endpoint_creds("http://[::1]:11434/v1", "qwen3:8b", "") is True
    assert has_ai_endpoint_creds("https://ollama.com/v1", "gemma4:31b-cloud", "") is False

    cfg = AppConfig()
    cfg.translate.provider = "ai"
    cfg.translate.ai_base_url = "http://localhost:11434/v1"
    cfg.translate.ai_model = "qwen3:8b"
    cfg.translate.ai_api_key = None  # type: ignore[assignment]
    cfg.translate.libretranslate_key = None  # type: ignore[assignment]
    cfg.player.volume = True  # type: ignore[assignment]
    cfg.cache.max_gb = float("inf")
    cfg.window.window_rect = [0, float("nan"), 100, 200]  # type: ignore[list-item]
    cfg.window.screen_geometry = [0, 0, float("inf"), 1080]  # type: ignore[list-item]
    validate_and_clamp(cfg)
    assert cfg.translate.provider == "ai"
    assert cfg.translate.ai_api_key == ""
    assert cfg.translate.libretranslate_key == ""
    assert cfg.player.volume == 80
    assert cfg.cache.max_gb == 2.0
    assert cfg.window.window_rect == []
    assert cfg.window.screen_geometry == []


def test_single_instance_uris_and_live_server_guard(qapp_session):
    # Two-slash Windows URI, unescaped '#' in local path
    norm = normalize_open_args([
        "file://C:/Users/Test/video.mp4",
        "file:///tmp/Lecture #1.mp4",
    ])
    assert norm[0].replace("\\", "/").endswith("C:/Users/Test/video.mp4")
    assert not norm[0].startswith("//C:")
    assert "Lecture #1.mp4" in norm[1]

    name = f"kp-audit-live-{id(qapp_session)}"
    s1 = SingleInstanceManager(name)
    s2 = SingleInstanceManager(name)
    try:
        assert s1.start_server() is True
        # Must probe and refuse to steal live server socket
        assert s2.start_server() is False
        assert s1.is_listening is True
    finally:
        s2.stop()
        s1.stop()


def test_cache_key_track_duration_floor_and_lock_error_not_wiped(tmp_path, monkeypatch):
    assert make_asr_key("fp", "m", "en", 20, 10, 0.0, audio_track=0) != make_asr_key(
        "fp", "m", "en", 20, 10, 0.0, audio_track=1
    )

    cache = CacheManager(tmp_path / "cache")
    try:
        data = b"ID3" + b"\x00" * 600
        cache.put_tts_bytes("short_22", data, 0.22)
        assert cache.has_tts_bytes("short_22") is True
        assert cache.get_tts_bytes("short_22") == (data, 0.22)

        cache.put_tts_bytes("nan_dur", data, float("nan"))
        assert cache.has_tts_bytes("nan_dur") is False
    finally:
        cache.close()

    # Transient OperationalError ("database is locked") must NOT wipe livedub_cache.db
    db_file = tmp_path / "cache" / "livedub_cache.db"
    assert db_file.exists()
    orig_connect = sqlite3.connect

    def _locked_connect(*a, **kw):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite3, "connect", _locked_connect)
    with pytest.raises(sqlite3.OperationalError):
        CacheManager(tmp_path / "cache")
    monkeypatch.setattr(sqlite3, "connect", orig_connect)
    assert db_file.exists()
    assert not db_file.with_suffix(".db.corrupt").exists()


def test_ledger_registry_and_planner_edge_cases():
    led = CoverageLedger()
    led.add_interval(-5.0, -1.0)
    led.add_interval(float("nan"), 10.0)
    assert led.get_covered_intervals() == []
    assert merge_intervals([(float("nan"), 5.0), (-3.0, -1.0), (1.0, 2.0)]) == [(1.0, 2.0)]
    assert subtract_intervals([(0.0, 10.0)], [(float("nan"), 2.0)]) == [(0.0, 10.0)]
    assert led.get_coverage_ratio(float("nan")) == 1.0
    assert led.get_unrendered_gaps(float("nan")) == []

    reg = DubSegmentRegistry()
    s_old = DubSegment(id=1, src_start=0.0, src_end=2.0, src_text="old", status="pending")
    s_new = DubSegment(id=1, src_start=5.0, src_end=8.0, src_text="new", status="ready", clip_key="k1")
    reg.register(s_old)
    reg.register(s_new)
    assert reg.get_all() == [s_new]
    assert reg.get_segment_at(6.0) is s_new

    # Planner: NaN clip_duration must not poison audio_free, and slow_video must not double-count
    cfg = PlannerConfig(max_audio_speed=1.4, min_video_speed=0.8, overflow_strategy="slow_video", sync_tolerance=2.0)
    st = PlannerState(audio_free=13.414, prev_start=0.0, win_floor=0.0, pending_slow=Slow(0.0, 10.0, 0.8))
    seg_nan = DubSegment(id=10, src_start=10.0, src_end=15.0, src_text="x", clip_duration=float("nan"))
    plan_segments([seg_nan], st, cfg)
    assert math.isfinite(st.audio_free)

    st2 = PlannerState(audio_free=13.414, prev_start=0.0, win_floor=0.0, pending_slow=Slow(0.0, 10.0, 0.8))
    seg2 = DubSegment(id=11, src_start=10.0, src_end=15.0, src_text="y", clip_duration=2.0)
    plan_segments([seg2], st2, cfg)
    assert seg2.plan is not None and seg2.plan.hold == pytest.approx(3.414, abs=0.05)


def test_sentences_unicode_and_false_positive_guards():
    assert is_gibberish_text("I\u02bcm sure it\u02bcs what we\u02bcre building.", expected_lang="en") is False
    assert is_gibberish_text("O\u02bbzbekiston va g\u02bbalaba to\u02bbg\u02bbrisida.", expected_lang="uz") is False
    assert is_gibberish_text("Welcome to Tokyo (東京)!", expected_lang="en") is False
    assert is_gibberish_text("நீங்கள் Python API பயன்படுத்தலாம்.", expected_lang="ta") is False
    assert is_gibberish_text("তুষার মাটিতে পড়ে జర్ప్స్", expected_lang="bn") is True

    # Combining marks must not shatter Bengali words
    assert _alpha_tokens("আমাদের কম্পিউটার।") == ["আমাদের", "কম্পিউটার"]

    # Must not drop valid 2-word continuations via prefix match
    prev = Sentence("That is the foundation.", 0.0, 2.0, ends_with_terminator=True)
    nxt = Sentence("Found it.", 2.1, 2.7, ends_with_terminator=True)
    res = reconcile_cross_window_boundary(prev, [nxt])
    assert [s.text for s in res] == ["That is the foundation.", "Found it."]


def test_translate_and_tts_corner_cases(tmp_path):
    # BOM-prefixed JSON extra body
    parsed, err = parse_ai_extra_body('\ufeff{"enable_thinking": false}')
    assert err is None and parsed == {"enable_thinking": False}

    # Devanagari letters stripped in Bengali target while keeping danda
    assert _clean_or_reject_foreign_script_for_target("hi", "আমি ঠিক আছি नमस्ते।", "bn") == "আমি ঠিক আছি।"
    assert _clean_or_reject_foreign_script_for_target("hi", "नमस्ते", "bn") is None

    prov = AITranslatorProvider(min_request_gap_s=0.0)
    try:
        # Null item becomes "", not literal "None"; keyed dict beats bare prose array
        content = 'Example [1, 2] result: ' + json.dumps({"translations": ["হ্যালো", None]})
        assert prov._parse_json_translations(content, 2) == ["হ্যালো", ""]
    finally:
        prov.close()

    # NaN target_duration_s is safely ignored
    from livedub.dub.tts import EdgeTTSProvider

    raw = b"ID3" + b"\x00" * 600
    assert _fit_mp3_bytes_to_target_duration(raw, 5.0, float("nan")) == (raw, 5.0)
    edge = EdgeTTSProvider(concurrency=1)
    auto = AutoTTSProvider(edge, tmp_path / "models")
    try:
        assert auto.estimate_adaptive_rate("হ্যালো", float("nan"), "+0%", "bn-BD-PradeepNeural") == "+0%"
    finally:
        edge.shutdown()


def test_stream_id_and_player_parity():
    # Must NOT produce colliding youtube_subscriptio
    sid = StreamManager.get_stream_id("https://www.youtube.com/feed/subscriptions")
    assert sid.startswith("stream_")

    # DubAudioPlayer ignores 'restarted'/1 and mismatched playlist_entry_id, and blocks post-shutdown _ensure_mpv
    p = DubAudioPlayer()
    finished: list[int] = []
    p.finished.connect(finished.append)
    p._current_seg_id = 42
    p._active_entry_id = 7
    p._is_idle = False
    p._handle_end_file({"reason": "restarted", "playlist_entry_id": 7})
    p._handle_end_file({"reason": 1, "playlist_entry_id": 7})
    p._handle_end_file({"reason": "eof", "playlist_entry_id": 6})
    assert p.current_seg_id == 42
    assert finished == []
    p._handle_end_file({"reason": "eof", "playlist_entry_id": 7})
    assert finished == [42]
    p.shutdown()
    with pytest.raises(RuntimeError):
        p._ensure_mpv()

    # DuckController does not override user mute or leave mpv muted after 0/0 -> dub_active=False
    fake_mpv = MagicMock()
    duck = DuckController(fake_mpv)
    duck.configure(80, 0, 0, dub_active=True)
    fake_mpv.set_mute.assert_called_with(True)
    duck.configure(80, 0, 0, dub_active=False)
    fake_mpv.set_mute.assert_called_with(False)

    # MpvBackend skips external audio tracks and ignores NaN volume/speed
    mb = MpvBackend(use_render_context=True)
    mb._mpv = MagicMock()
    mb._mpv.aid = 2
    mb._volume = 80.0
    mb._speed = 1.0
    mb._speed_write_ts = 0.0
    mb._tracks = [
        {"type": "audio", "id": 1, "external": True},
        {"type": "audio", "id": 3, "external": False},
        {"type": "audio", "id": 2, "external": False},
    ]
    assert mb.get_current_audio_track_index() == 1
    mb.set_volume(float("nan"))
    mb.set_speed(float("nan"))
    assert mb._volume == 80.0
    assert mb._speed == 1.0


def test_ui_plaintext_disabled_sliders_shortcuts_and_playlist_reorder(qapp_session):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    from livedub.ui.control_bar import VolumeSlider
    from livedub.ui.playlist_panel import PlaylistPanel
    from livedub.ui.seek_bar import SeekBar
    from livedub.ui.shortcuts import find_shortcut_conflicts
    from livedub.ui.video_widget import VideoWidget

    vw = VideoWidget(prefer_render_context=False)
    try:
        assert vw.caption_label.textFormat() == Qt.TextFormat.PlainText
        assert vw.toast_label.textFormat() == Qt.TextFormat.PlainText
        vw.set_caption("<b>Tag</b>", "Line 2", progress=float("nan"))
        assert "<b>Tag</b>" in vw.caption_label.text()
        assert vw._caption_progress == 0.0
    finally:
        vw.shutdown()
        vw.close()

    sb = SeekBar()
    sb.set_duration(100.0)
    sb.set_position(float("nan"))
    assert sb.value() == 0
    sb.setEnabled(False)
    emitted_seek: list[float] = []
    sb.seek_requested.connect(emitted_seek.append)
    pt = QPointF(50.0, 10.0)
    sb.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    sb.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    assert emitted_seek == []

    vs = VolumeSlider()
    vs.setEnabled(False)
    vs.setValue(40)
    vs.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert vs.value() == 40

    conflicts = find_shortcut_conflicts({"a": "ctrl+o", "b": "Ctrl+O", "c": "Escape"})
    assert "Ctrl+O" in conflicts
    assert any("Reserved" in x for v in conflicts.values() for x in v)

    pl = PlaylistPanel()
    pl.set_items(["/a.mp4", "/b.mp4", "/c.mp4"])
    pl.set_current_source("/b.mp4")
    assert pl._current_row == 1
    item_c = pl.list_widget.takeItem(2)
    pl.list_widget.insertItem(0, item_c)
    pl._on_rows_moved()
    assert pl._current_row == 2
    pl.close()
