"""Regression tests verifying strict chronological chunk ordering and bounded ASR lookahead."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication

from livedub.config import AppConfig
from livedub.dub import pipeline as pipe_mod
from livedub.dub.asr import ASRResult, ASREngine
from livedub.dub.cache import CacheManager, make_asr_key
from livedub.dub.sentences import Word
from livedub.dub.timeline import DubSegment, DubTimeline
from livedub.dub.tts import EdgeTTSProvider
from livedub.utils.cancel import CancellationToken


class _StubAutoTTS:
    """Thread-safe stub AutoTTS capturing synthesis order cleanly."""

    def __init__(self, cache_dir: Path, on_synth=None):
        self.edge = EdgeTTSProvider(concurrency=1)
        self._mithi = type("M", (), {"is_available": staticmethod(lambda _l: False)})()
        self.last_engine_used = "edge"
        self._cache_dir = cache_dir
        self._on_synth = on_synth
        self.lock = threading.Lock()
        self.calls: list[str] = []

    def synthesize_cached(self, _c, txt, *_a, **_kw):
        if self._on_synth is not None:
            self._on_synth(txt)
        with self.lock:
            self.calls.append(txt)
        p = self._cache_dir / f"s_{abs(hash(txt))}_{threading.get_ident()}.mp3"
        p.write_bytes(b"mp3")
        return p, 1.5


class _StubTranslator:
    name = "stub"
    provider_name = "stub"

    def translate(self, texts, _src, _dst, **_kw):
        return [f"TR[{t}]" for t in texts]


def _make_cfg(buffer_seconds: int = 60, startup_window_seconds: int = 20) -> AppConfig:
    cfg = AppConfig()
    cfg.dub.source_language = "en"
    cfg.dub.target_language = "bn"
    cfg.dub.buffer_seconds = buffer_seconds
    cfg.dub.startup_window_seconds = startup_window_seconds
    cfg.dub.continuous_processing = True
    return cfg


def _extract_stub(*_a, **_kw):
    return np.full(3200, 0.05, dtype=np.float32)


def test_preserved_middle_blocks_distant_tail_asr_and_tts(tmp_path: Path, monkeypatch):
    """Tail uncovered spans far beyond incomplete preserved middle chunks must wait until TTS catches up."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg(buffer_seconds=60, startup_window_seconds=20)
    vid = tmp_path / "long_resume.mp4"
    vid.write_bytes(b"0" * 4096)
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()

    tts_times: list[tuple[str, float]] = []
    asr_times: list[float] = []
    ev_lock = threading.Lock()
    middle_max_done_before_tail_translate = 0.0

    def _on_synth(txt: str) -> None:
        if txt.startswith("MID_"):
            time.sleep(0.005)
        with ev_lock:
            tts_times.append((txt, time.monotonic()))

    class _TailASR:
        is_loaded = True

        def ensure_loaded(self, *_a, **_kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            with ev_lock:
                asr_times.append(time_offset)
            w_end = min(1800.0, time_offset + 15.0)
            return ASRResult(
                words=[Word(f"TAIL_{int(time_offset)}.", time_offset + 1.0, w_end)],
                language="en",
                language_probability=0.99,
                raw_segments=[],
            )

    class _TrackTailTranslator(_StubTranslator):
        def translate(self, texts, _src, _dst, **_kw):
            nonlocal middle_max_done_before_tail_translate
            if any("TAIL_" in t for t in texts):
                with ev_lock:
                    ready_mids = [
                        s.src_start
                        for s in tl.get_all()
                        if (s.dst_text or "").startswith("MID_") and s.status == "ready"
                    ]
                    if ready_mids:
                        middle_max_done_before_tail_translate = max(
                            middle_max_done_before_tail_translate, max(ready_mids)
                        )
            return super().translate(texts, _src, _dst, **_kw)

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", _extract_stub)
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _TailASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _TrackTailTranslator())

    auto_tts = _StubAutoTTS(tmp_path, on_synth=_on_synth)
    pipe = pipe_mod.DubPipeline(cfg, cache, auto_tts.edge, tl, tmp_path / "models")
    pipe._auto_tts = auto_tts  # type: ignore[assignment]
    try:
        fp = pipe_mod.compute_file_fingerprint(str(vid))
        pipe._state_owner_key = pipe._compute_owner_key(fp, 0)
        pipe._file_fingerprint = fp
        pipe._file_path = str(vid)
        pipe._duration = 1800.0

        c0 = tmp_path / "c0.mp3"
        c0.write_bytes(b"mp3")
        segs = [
            DubSegment(
                id=tl.allocate_id(),
                src_start=0.0,
                src_end=300.0,
                src_text="Ready intro.",
                dst_text="READY_0",
                status="ready",
                clip_path=c0,
                clip_duration=2.0,
            )
        ]
        # Preserved un-synthesized middle [300..1500s] in 20 segments of 60s each
        for t in range(300, 1500, 60):
            segs.append(
                DubSegment(
                    id=tl.allocate_id(),
                    src_start=float(t),
                    src_end=float(t + 55),
                    src_text=f"Mid {t}.",
                    dst_text=f"MID_{t}",
                    status="translated",
                )
            )
        tl.add_segments(segs)
        pipe._asr_coverage.add_interval(0.0, 1500.0)
        pipe._coverage.add_interval(0.0, 300.0)
        pipe._translated_coverage.add_interval(0.0, 1500.0)

        pipe.start(str(vid), 1800.0, start_pos=0.0, audio_track=0)
        pipe._asr_thread.join(timeout=15.0)  # type: ignore[union-attr]

        assert not pipe._asr_thread.is_alive()  # type: ignore[union-attr]
        assert asr_times, "Expected tail Whisper ASR to run continuously through [1500..1800s]"
        assert max(asr_times) >= 1760.0
        # Lookahead budget=60s: tail Translation waits until middle TTS approaches 1500s (>= 1380s)
        # while Whisper ASR runs continuously without stalling!
        assert middle_max_done_before_tail_translate >= 1380.0

        # Every MID_* TTS must start/commit strictly before any TR[TAIL_*] tail TTS
        mid_indices = [i for i, c in enumerate(auto_tts.calls) if c.startswith("MID_")]
        tail_indices = [i for i, c in enumerate(auto_tts.calls) if "TAIL_" in c]
        assert mid_indices and tail_indices
        assert max(mid_indices) < min(tail_indices)
    finally:
        pipe.shutdown()
        auto_tts.edge.shutdown()
        cache.close()


def test_disjoint_preserved_islands_synthesize_in_strict_chronological_order(tmp_path: Path, monkeypatch):
    """A late preserved island after an un-ASR'd gap must wait until the earlier gap finishes."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg(buffer_seconds=45, startup_window_seconds=20)
    vid = tmp_path / "islands.mp4"
    vid.write_bytes(b"0" * 4096)
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()

    class _GapASR:
        is_loaded = True

        def ensure_loaded(self, *_a, **_kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            return ASRResult(
                words=[Word("GapSpeech.", time_offset + 1.0, time_offset + 10.0)],
                language="en",
                language_probability=0.99,
                raw_segments=[],
            )

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", _extract_stub)
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _GapASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _StubTranslator())

    auto_tts = _StubAutoTTS(tmp_path)
    pipe = pipe_mod.DubPipeline(cfg, cache, auto_tts.edge, tl, tmp_path / "models")
    pipe._auto_tts = auto_tts  # type: ignore[assignment]
    try:
        fp = pipe_mod.compute_file_fingerprint(str(vid))
        pipe._state_owner_key = pipe._compute_owner_key(fp, 0)
        pipe._file_fingerprint = fp
        pipe._file_path = str(vid)
        pipe._duration = 120.0

        c0 = tmp_path / "c0.mp3"
        c0.write_bytes(b"mp3")
        s_ready = DubSegment(id=tl.allocate_id(), src_start=0.0, src_end=15.0, src_text="Intro.", dst_text="INTRO", status="ready", clip_path=c0, clip_duration=2.0)
        s_early_inc = DubSegment(id=tl.allocate_id(), src_start=15.0, src_end=30.0, src_text="Early.", dst_text="EARLY_MID", status="translated")
        # Gap [30..90s] completely un-ASR'd!
        s_late_island = DubSegment(id=tl.allocate_id(), src_start=90.0, src_end=120.0, src_text="Late.", dst_text="LATE_ISLAND", status="translated")
        tl.add_segments([s_ready, s_early_inc, s_late_island])
        pipe._asr_coverage.add_interval(0.0, 30.0)
        pipe._asr_coverage.add_interval(90.0, 120.0)
        pipe._coverage.add_interval(0.0, 15.0)
        pipe._translated_coverage.add_interval(0.0, 30.0)
        pipe._translated_coverage.add_interval(90.0, 120.0)

        pipe.start(str(vid), 120.0, start_pos=0.0, audio_track=0)
        pipe._asr_thread.join(timeout=10.0)  # type: ignore[union-attr]

        assert auto_tts.calls[0] == "EARLY_MID"
        assert "TR[GapSpeech.]" in auto_tts.calls
        assert auto_tts.calls[-1] == "LATE_ISLAND"
    finally:
        pipe.shutdown()
        auto_tts.edge.shutdown()
        cache.close()


def test_forward_zone_completes_before_prefix_backfill(tmp_path: Path, monkeypatch):
    """Seeking mid-video must finish all forward segments/ranges before synthesizing behind-playhead prefix."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg(buffer_seconds=45, startup_window_seconds=20)
    vid = tmp_path / "seek_fwd_first.mp4"
    vid.write_bytes(b"0" * 4096)
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()

    class _ZoneASR:
        is_loaded = True

        def ensure_loaded(self, *_a, **_kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            tag = "FWD_ASR" if time_offset >= 199.0 else "PRE_ASR"
            return ASRResult(
                words=[Word(f"{tag}.", time_offset + 1.0, time_offset + 12.0)],
                language="en",
                language_probability=0.99,
                raw_segments=[],
            )

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", _extract_stub)
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _ZoneASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _StubTranslator())

    auto_tts = _StubAutoTTS(tmp_path)
    pipe = pipe_mod.DubPipeline(cfg, cache, auto_tts.edge, tl, tmp_path / "models")
    pipe._auto_tts = auto_tts  # type: ignore[assignment]
    try:
        fp = pipe_mod.compute_file_fingerprint(str(vid))
        pipe._state_owner_key = pipe._compute_owner_key(fp, 0)
        pipe._file_fingerprint = fp
        pipe._file_path = str(vid)
        pipe._duration = 260.0

        # Preserved pending/translated behind playhead (0..50s) + pending ahead (200..220s)
        s_pre = DubSegment(id=tl.allocate_id(), src_start=5.0, src_end=45.0, src_text="Prefix.", dst_text="PRE_PRESERVED", status="translated")
        s_fwd = DubSegment(id=tl.allocate_id(), src_start=200.0, src_end=220.0, src_text="Forward.", dst_text="FWD_PRESERVED", status="translated")
        tl.add_segments([s_pre, s_fwd])
        pipe._asr_coverage.add_interval(0.0, 50.0)
        pipe._asr_coverage.add_interval(200.0, 220.0)
        pipe._translated_coverage.add_interval(0.0, 50.0)
        pipe._translated_coverage.add_interval(200.0, 220.0)

        pipe.start(str(vid), 260.0, start_pos=200.0, audio_track=0)
        pipe._asr_thread.join(timeout=10.0)  # type: ignore[union-attr]

        fwd_idx = [i for i, c in enumerate(auto_tts.calls) if "FWD_" in c]
        pre_idx = [i for i, c in enumerate(auto_tts.calls) if "PRE_" in c]
        assert fwd_idx and pre_idx
        assert max(fwd_idx) < min(pre_idx)
    finally:
        pipe.shutdown()
        auto_tts.edge.shutdown()
        cache.close()


def test_continuous_fresh_run_keeps_asr_within_lookahead_budget(tmp_path: Path, monkeypatch):
    """Continuous mode lets local Whisper run to EOF without stalling while keeping Translation bounded ahead of TTS."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg(buffer_seconds=45, startup_window_seconds=20)
    vid = tmp_path / "bounded_lookahead.mp4"
    vid.write_bytes(b"0" * 4096)
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()

    max_tr_lead_observed = 0.0
    asr_seen: list[float] = []

    def _on_synth(_txt: str) -> None:
        time.sleep(0.025)

    class _FastASR:
        is_loaded = True

        def ensure_loaded(self, *_a, **_kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            asr_seen.append(time_offset)
            w_end = min(300.0, time_offset + 18.0)
            return ASRResult(
                words=[Word(f"S{int(time_offset)}.", time_offset + 1.0, w_end)],
                language="en",
                language_probability=0.99,
                raw_segments=[],
            )

    class _LeadCheckTranslator(_StubTranslator):
        def translate(self, texts, _src, _dst, **_kw):
            nonlocal max_tr_lead_observed
            tr_incomplete = [s.src_start for s in tl.get_all() if s.status == "translated"]
            if tr_incomplete and texts:
                # Extract window start from "S<offset>."
                tok = texts[0].lstrip("S").rstrip(".")
                if tok.isdigit():
                    max_tr_lead_observed = max(max_tr_lead_observed, float(tok) - min(tr_incomplete))
            return super().translate(texts, _src, _dst, **_kw)

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", _extract_stub)
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _FastASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _LeadCheckTranslator())

    auto_tts = _StubAutoTTS(tmp_path, on_synth=_on_synth)
    pipe = pipe_mod.DubPipeline(cfg, cache, auto_tts.edge, tl, tmp_path / "models")
    pipe._auto_tts = auto_tts  # type: ignore[assignment]
    try:
        pipe.start(str(vid), 300.0, start_pos=0.0, audio_track=0)
        pipe._asr_thread.join(timeout=15.0)  # type: ignore[union-attr]

        assert len(asr_seen) >= 10
        assert max(asr_seen) >= 270.0
        # Translation stays bounded ahead of slow TTS (~45s budget + in-flight sub-batches), never 300s runaway!
        assert max_tr_lead_observed <= 115.0
    finally:
        pipe.shutdown()
        auto_tts.edge.shutdown()
        cache.close()


def test_cached_prefix_is_last_does_not_truncate_wider_forward_range(tmp_path: Path, monkeypatch):
    """A cached ASR window with is_last=True from a narrow range must not prematurely stop a full pass."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg(buffer_seconds=45, startup_window_seconds=20)
    vid = tmp_path / "prefix_cache.mp4"
    vid.write_bytes(b"0" * 4096)
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()

    fp = pipe_mod.compute_file_fingerprint(str(vid))
    asr_key_0 = make_asr_key(fp, cfg.model.id, "auto", cfg.dub.buffer_seconds, cfg.dub.startup_window_seconds, 0.0)
    cache.put_asr_window(
        asr_key_0,
        {
            "sentences": [{"text": "Cached intro.", "start": 1.0, "end": 18.0, "term": True}],
            "next_start": 20.0,
            "is_last": True,  # Originally cached at a 20s sub-range boundary
            "detected_lang": "en",
            "detected_prob": 0.99,
        },
    )

    seen_offsets: list[float] = []

    class _TailCheckASR:
        is_loaded = True

        def ensure_loaded(self, *_a, **_kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            seen_offsets.append(time_offset)
            w_end = min(65.0, time_offset + 15.0)
            return ASRResult(
                words=[Word(f"Tail_{int(time_offset)}.", time_offset + 1.0, w_end)],
                language="en",
                language_probability=0.99,
                raw_segments=[],
            )

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", _extract_stub)
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _TailCheckASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _StubTranslator())

    auto_tts = _StubAutoTTS(tmp_path)
    pipe = pipe_mod.DubPipeline(cfg, cache, auto_tts.edge, tl, tmp_path / "models")
    pipe._auto_tts = auto_tts  # type: ignore[assignment]
    try:
        pipe.start(str(vid), 65.0, start_pos=0.0, audio_track=0)
        pipe._asr_thread.join(timeout=10.0)  # type: ignore[union-attr]

        assert any(off >= 20.0 for off in seen_offsets)
        assert pipe._coverage.is_fully_covered(65.0, tolerance_s=2.0)
    finally:
        pipe.shutdown()
        auto_tts.edge.shutdown()
        cache.close()


def test_get_dub_progress_intervals_never_paints_incomplete_segments_ready(tmp_path: Path):
    """Pending/translated segments must be excluded from ready intervals on the seekbar."""
    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg()
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()
    edge = EdgeTTSProvider(concurrency=1)
    pipe = pipe_mod.DubPipeline(cfg, cache, edge, tl, tmp_path / "models")
    try:
        c0 = tmp_path / "r0.mp3"
        c0.write_bytes(b"mp3")
        s1 = DubSegment(id=tl.allocate_id(), src_start=0.0, src_end=10.0, src_text="A", dst_text="এ", status="ready", clip_path=c0, clip_duration=1.5)
        s2 = DubSegment(id=tl.allocate_id(), src_start=10.0, src_end=25.0, src_text="B", dst_text="বি", status="translated")
        s3 = DubSegment(id=tl.allocate_id(), src_start=25.0, src_end=40.0, src_text="C", dst_text=None, status="pending")
        tl.add_segments([s1, s2, s3])
        pipe._asr_coverage.add_interval(0.0, 40.0)
        pipe._coverage.add_interval(0.0, 40.0)  # Even if coverage span overlapped, status filters it!
        pipe._translated_coverage.add_interval(10.0, 25.0)

        ready, trans = pipe.get_dub_progress_intervals()
        assert ready == [(0.0, 10.0)]
        assert trans == [(10.0, 25.0)]
        ready3, trans3, asr3 = pipe.get_dub_stage_intervals()
        assert ready3 == [(0.0, 10.0)]
        assert trans3 == [(10.0, 25.0)]
        assert asr3 == [(25.0, 40.0)]
    finally:
        pipe.shutdown()
        edge.shutdown()
        cache.close()


def test_pipeline_heals_corrupt_clips_and_keeps_unpersisted_tiny_ram_bytes(tmp_path: Path):
    """Corrupt/missing saved clips purge cleanly and preserve valid/atempo/in-RAM tiny clips."""
    from livedub.dub.audio_extract import compute_file_fingerprint
    from livedub.dub.cache import make_dub_state_key, make_tts_key
    from livedub.dub.tts import normalize_tts_text

    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = _make_cfg()
    cache = CacheManager(tmp_path / "cache")
    tl = DubTimeline()
    edge = EdgeTTSProvider(concurrency=1)
    pipe = pipe_mod.DubPipeline(cfg, cache, edge, tl, tmp_path / "models")
    media = tmp_path / "lecture.mp4"
    media.write_bytes(b"video-content")
    fake_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x22TSSE" + (b"\x00" * 600)

    try:
        good_txt = "সবাইকে স্বাগতম আজকের লেকচারে।"
        bad_txt = "ক" * 186  # 186 chars at +0% -> 10.39s (~17.9 cps > 15.8) must purge
        tiny_lost_txt = "এটা দেখা যাক"
        fit_txt = "খ" * 186  # compressed to 8.0s with explicit +90% effective rate must survive

        k_good = make_tts_key(normalize_tts_text(good_txt), "bn-BD-NabanitaNeural", "+0%", "+0Hz", "+0%")
        k_bad = make_tts_key(normalize_tts_text(bad_txt), "bn-BD-NabanitaNeural", "+0%", "+0Hz", "+0%")
        k_lost = make_tts_key(normalize_tts_text(tiny_lost_txt), "bn-BD-NabanitaNeural", "+0%", "+0Hz", "+0%")
        k_fit = make_tts_key(normalize_tts_text(fit_txt), "bn-BD-NabanitaNeural", "+0%", "+0Hz", "+0%")

        cache.put_tts_bytes(k_good, fake_mp3, 3.2)
        cache.put_tts_bytes(k_bad, fake_mp3, 10.39)
        cache.put_tts_bytes(k_fit, fake_mp3, 8.0)
        # Do NOT put k_lost into cache (simulates <=0.25s rejected by DB store)

        fp = compute_file_fingerprint(str(media))
        owner = pipe._compute_owner_key(fp, 0)
        saved_payload = {
            "version": 1,
            "complete": True,
            "duration": 60.0,
            "segments": [
                {"src_start": 0.0, "src_end": 5.0, "src_text": "Welcome", "dst_text": good_txt, "status": "ready", "clip_key": k_good, "clip_duration": 3.2},
                {"src_start": 5.0, "src_end": 22.0, "src_text": "Long", "dst_text": bad_txt, "status": "ready", "clip_key": k_bad, "clip_duration": 10.39},
                {"src_start": 22.0, "src_end": 25.0, "src_text": "Look", "dst_text": tiny_lost_txt, "status": "ready", "clip_key": k_lost, "clip_duration": 0.22},
                {"src_start": 25.0, "src_end": 35.0, "src_text": "Fit", "dst_text": fit_txt, "status": "ready", "clip_key": k_fit, "clip_duration": 8.0, "clip_rate": "+90%"},
            ],
            "asr_covered_intervals": [[0.0, 35.0]],
            "covered_intervals": [[0.0, 35.0]],
            "translated_intervals": [[0.0, 35.0]],
        }
        cache.put_dub_state(make_dub_state_key(*owner), saved_payload)

        assert pipe.has_corrupt_saved_clips(str(media), 60.0, 0) is True
        with pipe._lock:
            assert pipe._restore_state_from_dict_locked(saved_payload, 0.0) is True
            assert pipe._loaded_state_complete is False

        segs = tl.get_all()
        assert len(segs) == 4
        assert segs[0].status == "ready" and segs[0].clip_key == k_good
        assert segs[1].status == "translated" and segs[1].clip_key is None
        assert not cache.has_tts_bytes(k_bad)
        assert segs[2].status == "translated" and segs[2].clip_key is None
        assert segs[3].status == "ready" and segs[3].clip_key == k_fit and segs[3].clip_rate == "+90%"

        # _commit_segment_tts keeps in-RAM clip_bytes if cache did not persist the blob
        tiny_seg = DubSegment(id=tl.allocate_id(), src_start=40.0, src_end=41.0, src_text="Yes", dst_text="হ্যাঁ")
        tl.add_segments([tiny_seg])
        tok = CancellationToken()
        outcome = pipe_mod._TTSSynthOutcome(
            seg=tiny_seg,
            new_status="ready",
            clip_key="k_unpersisted",
            clip_bytes=b"tiny-ram-audio",
            clip_duration=0.22,
            clip_rate="+0%",
            coverage_span=(40.0, 41.0),
        )
        with pipe._lock:
            gen = pipe._generation
        assert pipe._commit_segment_tts(outcome, gen, tok) is True
        assert tiny_seg.clip_bytes == b"tiny-ram-audio"
    finally:
        pipe.shutdown()
        edge.shutdown()
        cache.close()
