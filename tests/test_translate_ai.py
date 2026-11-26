"""Unit tests for AITranslatorProvider: batch JSON, sliding 2-response context, caching, and pipeline order."""

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from livedub.config import AppConfig
from livedub.dub.cache import CacheManager
from livedub.dub.pipeline import DubPipeline, _RangeTranslateContext
from livedub.dub.timeline import DubSegment, DubTimeline
from livedub.dub.translate import AITranslatorProvider, CachedTranslator
from livedub.dub.tts import EdgeTTSProvider, normalize_tts_text
from livedub.utils.cancel import CancellationToken


def test_empty_api_key_falls_back_to_google():
    prov = AITranslatorProvider(
        ai_provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key="",
    )
    with patch.object(prov._fallback, "translate", return_value=["হ্যালো"]) as mock_fb:
        res = prov.translate(["Hello"], "en", "bn")
        assert res == ["হ্যালো"]
        mock_fb.assert_called_once()


def test_ai_batch_sends_all_sentences_once_and_parses_json():
    prov = AITranslatorProvider(
        ai_provider="ollama_cloud",
        base_url="https://ollama.com/v1",
        model="gemma4:31b-cloud",
        api_key="test-key",
    )
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"translations": ["এটি একটি end to end pipeline.", "এখন আমরা API deploy করবো।"]}'
                }
            }
        ]
    }
    with patch.object(prov._session, "post", return_value=fake_resp) as mock_post:
        res = prov.translate(
            ["This is an end to end pipeline.", "Now we will deploy the API."],
            "en",
            "bn",
        )
        assert mock_post.call_count == 1
        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload.get("max_tokens") == 4096
        sys_msg = sent_payload["messages"][0]["content"]
        assert "CSE" in sys_msg
        assert "এন্ড টু এন্ড" in sys_msg
        assert "{dst}" not in sys_msg
        assert "{src}" not in sys_msg
        assert "Bengali" in sys_msg
        assert res == ["এটি একটি end to end pipeline.", "এখন আমরা API deploy করবো।"]


def test_ai_batch_chunks_large_inputs():
    prov = AITranslatorProvider(
        ai_provider="groq",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        api_key="test-key",
    )
    # 12 sentences should split into 3 chunks (5, 5, 2)
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.side_effect = [
        {"choices": [{"message": {"content": '{"translations": ["১", "২", "৩", "৪", "৫"]}'}}]},
        {"choices": [{"message": {"content": '{"translations": ["৬", "৭", "৮", "৯", "১০"]}'}}]},
        {"choices": [{"message": {"content": '{"translations": ["১১", "১২"]}'}}]},
    ]
    with patch.object(prov._session, "post", return_value=fake_resp) as mock_post:
        inputs = [f"Sentence {i}" for i in range(1, 13)]
        res = prov.translate(inputs, "en", "bn")
        assert len(res) == 12
        assert res[0] == "১"
        assert res[11] == "১২"
        assert mock_post.call_count == 3


def test_ai_error_falls_back_to_google():
    prov = AITranslatorProvider(
        ai_provider="groq",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        api_key="test-key",
    )
    with (
        patch.object(prov._session, "post", side_effect=RuntimeError("network error")),
        patch.object(prov._fallback, "translate", return_value=["ব্যাকআপ"]) as mock_fb,
    ):
        res = prov.translate(["Backup"], "en", "bn")
        assert res == ["ব্যাকআপ"]
        mock_fb.assert_called_once()


def _make_openai_resp(translations: list[str]) -> MagicMock:
    import json

    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps({"translations": translations}, ensure_ascii=False)}}]
    }
    return resp


def test_sliding_two_response_context_window():
    prov = AITranslatorProvider(
        ai_provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key="test-key",
    )
    sent_user_prompts: list[str] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_user_prompts.append(json["messages"][1]["content"])
        idx = len(sent_user_prompts)
        responses = {
            1: ["প্রথম বাক্য।", "দ্বিতীয় বাক্য।"],
            2: ["তৃতীয় বাক্য।", "চতুর্থ বাক্য।"],
            3: ["পঞ্চম বাক্য।"],
            4: ["ষষ্ঠ বাক্য।"],
        }
        return _make_openai_resp(responses[idx])

    with patch.object(prov._session, "post", side_effect=fake_post):
        r1 = prov.translate(["First.", "Second."], "en", "bn")
        r2 = prov.translate(["Third.", "Fourth."], "en", "bn")
        r3 = prov.translate(["Fifth."], "en", "bn")
        r4 = prov.translate(["Sixth."], "en", "bn")

    assert r1 == ["প্রথম বাক্য।", "দ্বিতীয় বাক্য।"]
    assert r2 == ["তৃতীয় বাক্য।", "চতুর্থ বাক্য।"]
    assert r3 == ["পঞ্চম বাক্য।"]
    assert r4 == ["ষষ্ঠ বাক্য।"]

    # 1st request: no previous response context at all
    assert "PREVIOUS CONVERSATION CONTEXT" not in sent_user_prompts[0]
    assert "Previous response" not in sent_user_prompts[0]

    # 2nd request: only 1st response sent as context
    assert "Previous response:" in sent_user_prompts[1]
    assert "প্রথম বাক্য।" in sent_user_prompts[1]
    assert "দ্বিতীয় বাক্য।" in sent_user_prompts[1]
    assert "Earlier response:" not in sent_user_prompts[1]

    # 3rd request: both 1st (earlier) and 2nd (last) responses sent in order
    assert "Earlier response:" in sent_user_prompts[2]
    assert "Last response:" in sent_user_prompts[2]
    p3 = sent_user_prompts[2]
    assert p3.index("প্রথম বাক্য।") < p3.index("তৃতীয় বাক্য।")

    # 4th request: window slid — 1st response dropped, 2nd (earlier) + 3rd (last) kept
    p4 = sent_user_prompts[3]
    assert "প্রথম বাক্য।" not in p4
    assert "দ্বিতীয় বাক্য।" not in p4
    assert "তৃতীয় বাক্য।" in p4
    assert "পঞ্চম বাক্য।" in p4
    assert p4.index("তৃতীয় বাক্য।") < p4.index("পঞ্চম বাক্য।")


def test_ai_batch_chunks_slide_context_between_chunks():
    prov = AITranslatorProvider(
        ai_provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key="test-key",
    )
    sent_user_prompts: list[str] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_user_prompts.append(json["messages"][1]["content"])
        idx = len(sent_user_prompts)
        if idx == 1:
            return _make_openai_resp(["র১-১", "র১-২", "র১-৩", "র১-৪", "র১-৫"])
        if idx == 2:
            return _make_openai_resp(["র২-১", "র২-২", "র২-৩", "র২-৪", "র২-৫"])
        if idx == 3:
            return _make_openai_resp(["র৩-১", "র৩-২", "র৩-৩", "র৩-৪", "র৩-৫"])
        return _make_openai_resp(["র৪-১"])

    with patch.object(prov._session, "post", side_effect=fake_post):
        inputs = [f"Line {i}" for i in range(1, 17)]
        res = prov.translate(inputs, "en", "bn")

    assert len(res) == 16
    assert len(sent_user_prompts) == 4
    assert "PREVIOUS CONVERSATION CONTEXT" not in sent_user_prompts[0]
    assert "র১-১" in sent_user_prompts[1] and "Earlier response:" not in sent_user_prompts[1]
    assert "র১-১" in sent_user_prompts[2] and "র২-১" in sent_user_prompts[2]
    assert "র১-১" not in sent_user_prompts[3]
    assert "র২-১" in sent_user_prompts[3] and "র৩-১" in sent_user_prompts[3]


def test_clear_context_resets_sliding_window():
    prov = AITranslatorProvider(
        ai_provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key="test-key",
    )
    prov.push_context(["আগের কথা।"])
    assert len(prov.get_context_window()) == 1
    prov.clear_context()
    assert prov.get_context_window() == []
    assert prov.context_cache_key() == ""


def test_cached_translator_preserves_context_across_cache_hits(tmp_path: Path):
    cache = CacheManager(tmp_path, max_gb=0.5)
    try:
        prov1 = AITranslatorProvider(
            ai_provider="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            api_key="test-key",
        )
        ct1 = CachedTranslator(prov1, cache, retries=0)
        assert ct1.provider_name == "ai:openai:gpt-4o-mini"

        with patch.object(
            prov1._session,
            "post",
            side_effect=[
                _make_openai_resp(["অ১", "অ২", "অ৩", "অ৪", "অ৫"]),
                _make_openai_resp(["ব১", "ব২"]),
            ],
        ) as mock_post1:
            out1 = ct1.translate_batch(["S1", "S2", "S3", "S4", "S5", "S6", "S7"], "en", "bn")
            assert out1 == ["অ১", "অ২", "অ৩", "অ৪", "অ৫", "ব১", "ব২"]
            assert mock_post1.call_count == 2

        # Fresh provider on replay: S1..S5 hit cache, advance context, and S8 receives S1..S5's response
        prov2 = AITranslatorProvider(
            ai_provider="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            api_key="test-key",
        )
        ct2 = CachedTranslator(prov2, cache, retries=0)
        captured_prompts: list[str] = []

        def fake_post2(url, headers=None, json=None, timeout=None):
            captured_prompts.append(json["messages"][1]["content"])
            return _make_openai_resp(["গ১"])

        with patch.object(prov2._session, "post", side_effect=fake_post2) as mock_post2:
            cached_first = ct2.translate_batch(["S1", "S2", "S3", "S4", "S5"], "en", "bn")
            assert cached_first == ["অ১", "অ২", "অ৩", "অ৪", "অ৫"]
            assert mock_post2.call_count == 0

            next_out = ct2.translate_batch(["S8"], "en", "bn")
            assert next_out == ["গ১"]
            assert mock_post2.call_count == 1
            assert "অ১" in captured_prompts[0]
            assert "অ৫" in captured_prompts[0]

        # Different system prompt must bypass cache from old prompt
        prov3 = AITranslatorProvider(
            ai_provider="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            api_key="test-key",
            system_prompt="Custom prompt {src} -> {dst}",
        )
        ct3 = CachedTranslator(prov3, cache, retries=0)
        with patch.object(prov3._session, "post", return_value=_make_openai_resp(["নতুন"])) as mock_post3:
            res3 = ct3.translate_batch(["S1"], "en", "bn")
            assert res3 == ["নতুন"]
            assert mock_post3.call_count == 1
    finally:
        cache.close()


def test_json_extraction_with_leading_prose_and_braces():
    prov = AITranslatorProvider(api_key="test-key")
    raw = 'Thinking note: {ignore me}. Here is the JSON: {"translations": ["হ্যালো", "কেমন আছেন?"]}'
    assert prov._parse_json_translations(raw, 2) == ["হ্যালো", "কেমন আছেন?"]


def test_system_prompt_contains_native_bangla_and_context_rules():
    prov = AITranslatorProvider(api_key="test-key")
    sys_msg, _, _ = prov._format_system_prompt("en", "bn")
    assert "CSE" in sys_msg
    assert "এন্ড টু এন্ড" in sys_msg
    assert "আপনি" in sys_msg
    assert "হলো" in sys_msg
    assert "Context Continuity" in sys_msg
    assert "চলিত" in sys_msg
    assert "গুছিয়ে কথা বলা" in sys_msg


def test_normalize_tts_text_cleans_markdown_and_dashes():
    raw = "এবার **গ্রেডিয়েন্ট ডিসেন্ট** — মানে `লস` কমানো।"
    assert normalize_tts_text(raw) == "এবার গ্রেডিয়েন্ট ডিসেন্ট, মানে লস কমানো।"


def test_pipeline_reuses_translator_and_preserves_window_order(tmp_path: Path):
    cfg = AppConfig()
    cfg.translate.provider = "ai"
    cfg.translate.ai_api_key = "test-key"
    cache = CacheManager(tmp_path, max_gb=0.5)
    tts = MagicMock(spec=EdgeTTSProvider)
    timeline = DubTimeline()
    pipeline = DubPipeline(cfg, cache, tts, timeline, tmp_path / "models")

    try:
        prov = AITranslatorProvider(api_key="test-key")
        call_order: list[str] = []
        seen_contexts: list[list[list[str]]] = []

        def fake_post(url, headers=None, json=None, timeout=None):
            user_msg = json["messages"][1]["content"]
            seen_contexts.append(prov.get_context_window())
            if "First" in user_msg:
                time.sleep(0.05)  # force window 0 to take longer than window 1's scheduling
                call_order.append("w0")
                return _make_openai_resp(["এক"])
            if "Second" in user_msg:
                call_order.append("w1")
                return _make_openai_resp(["দুই"])
            call_order.append("w2")
            return _make_openai_resp(["তিন"])

        rctx = _RangeTranslateContext()
        tok = CancellationToken(0)
        segs = [
            [DubSegment(id=1, src_start=0.0, src_end=1.0, src_text="First")],
            [DubSegment(id=2, src_start=1.0, src_end=2.0, src_text="Second")],
            [DubSegment(id=3, src_start=2.0, src_end=3.0, src_text="Third")],
        ]

        with (
            patch("livedub.dub.pipeline.build_translator", return_value=prov) as mock_build,
            patch.object(prov._session, "post", side_effect=fake_post),
            patch.object(pipeline._auto_tts, "synthesize_cached", return_value=(tmp_path / "a.mp3", 1.0)),
        ):
            threads = [
                threading.Thread(
                    target=pipeline._translate_and_tts_window,
                    args=(0, tok, segs[i], "en", float(i + 1), i == 2, i == 0, rctx, i),
                )
                for i in range(3)
            ]
            # Start out of order (w2, w1, w0) to verify sequential gate enforces w0 -> w1 -> w2
            threads[2].start()
            threads[1].start()
            time.sleep(0.02)
            threads[0].start()
            for t in threads:
                t.join(timeout=5.0)

        assert mock_build.call_count == 1
        assert call_order == ["w0", "w1", "w2"]
        assert seen_contexts == [[], [["এক"]], [["এক"], ["দুই"]]]
        assert segs[0][0].dst_text == "এক"
        assert segs[1][0].dst_text == "দুই"
        assert segs[2][0].dst_text == "তিন"
    finally:
        pipeline._post_executor.shutdown(wait=False)
        cache.close()


def test_ai_cooldown_skips_repeated_timeout_calls():
    prov = AITranslatorProvider(
        ai_provider="custom",
        base_url="https://example.invalid/v1",
        model="demo",
        api_key="test-key",
        timeout_s=5,
    )
    with (
        patch.object(prov._session, "post", side_effect=RuntimeError("Read timed out")) as mock_post,
        patch.object(prov._fallback, "translate", side_effect=[["এক"], ["দুই"]]) as mock_fb,
    ):
        r1 = prov.translate(["One"], "en", "bn")
        r2 = prov.translate(["Two"], "en", "bn")
        assert r1 == ["এক"]
        assert r2 == ["দুই"]
        # First call hit network failure -> cooldown skipped calling AI endpoint a second time
        assert mock_post.call_count == 1
        assert mock_fb.call_count == 2


def test_asr_transcribe_aborts_immediately_on_same_language_and_punctuation_tts():
    from types import SimpleNamespace
    import numpy as np
    from livedub.dub.asr import ASREngine

    assert normalize_tts_text("... — !!") == ""
    assert normalize_tts_text("হ্যালো...") == "হ্যালো..."

    eng = ASREngine()
    consumed = False

    def exploding_iter():
        nonlocal consumed
        consumed = True
        yield SimpleNamespace(text="should not decode", start=0.0, end=1.0, words=None)

    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        exploding_iter(),
        SimpleNamespace(language="bn", language_probability=0.95),
    )
    eng._model = fake_model
    res = eng.transcribe(np.ones(1600, dtype=np.float32), abort_if_language="bn")
    assert res.language == "bn"
    assert res.words == []
    assert consumed is False
