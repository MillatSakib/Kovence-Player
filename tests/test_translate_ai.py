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
        assert "এ পি আই" in sys_msg
        assert "ক্যাওস ইঞ্জিনিয়ারিং" in sys_msg
        assert "{dst}" not in sys_msg
        assert "{src}" not in sys_msg
        assert "Bengali" in sys_msg
        assert len(sys_msg) > 12000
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
    assert "এ পি আই" in sys_msg
    assert "ক্যাওস ইঞ্জিনিয়ারিং" in sys_msg
    assert "আপনি" in sys_msg
    assert "হলো" in sys_msg
    assert "Context Continuity" in sys_msg
    assert "চলিত" in sys_msg
    assert "গুছিয়ে কথা বলা" in sys_msg
    assert "FINAL SILENT CHECK" in sys_msg
    assert "মেইন ডট পি ওয়াই ফাইলটা চেক করে নিন।" in sys_msg


def test_local_ollama_sets_num_ctx_above_7800_and_never_truncates_context():
    prov = AITranslatorProvider(
        ai_provider="custom",
        base_url="http://localhost:11434/v1",
        model="llama3.2",
        api_key="",
    )
    prev_1 = ["প্রথম ব্যাচের লম্বা বাংলা অনুবাদ এখানে আছে।" * 10]
    prev_2 = ["দ্বিতীয় ব্যাচের লম্বা বাংলা অনুবাদ এখানে আছে।" * 10]
    prov.push_context(prev_1)
    prov.push_context(prev_2)

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {"message": {"content": '{"translations": ["নতুন অনুবাদ।"]}'}}

    with patch.object(prov._session, "post", return_value=fake_resp) as mock_post:
        res = prov.translate(["New line to translate."], "en", "bn")
        assert res == ["নতুন অনুবাদ।"]
        called_url = mock_post.call_args.args[0]
        assert called_url == "http://localhost:11434/api/chat"
        payload = mock_post.call_args.kwargs["json"]
        assert payload["options"]["num_ctx"] >= 7987
        assert payload["options"]["num_ctx"] >= 8192
        sent_sys = payload["messages"][0]["content"]
        sent_user = payload["messages"][1]["content"]
        assert "FINAL SILENT CHECK" in sent_sys
        assert prev_1[0] in sent_user
        assert prev_2[0] in sent_user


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


def test_cancel_token_aborts_google_429_and_cached_retry_immediately(tmp_path: Path):
    """Regression: Google 429 retry sleeps used to ignore cancellation and lock workers for 8+ minutes."""
    import requests
    from livedub.dub import translate as tr_mod
    from livedub.dub.translate import GoogleTranslatorProvider
    from livedub.utils.cancel import CancelledError

    tr_mod._GOOGLE_COOLDOWN_UNTIL = 0.0
    prov = GoogleTranslatorProvider(timeout_s=5)
    cache = CacheManager(tmp_path, max_gb=0.5)
    ct = CachedTranslator(prov, cache, retries=3)

    resp_429 = MagicMock()
    resp_429.status_code = 429
    err_429 = requests.HTTPError("429 Too Many Requests", response=resp_429)
    resp_429.raise_for_status.side_effect = err_429

    tok = CancellationToken(1)
    timer = threading.Timer(0.06, tok.cancel)
    timer.start()
    t0 = time.monotonic()
    try:
        with patch.object(prov._session, "get", return_value=resp_429):
            try:
                ct.translate_batch(["Hello world"], "en", "bn", cancel_token=tok)
                assert False, "Expected CancelledError"
            except CancelledError:
                pass
        elapsed = time.monotonic() - t0
        assert elapsed < 0.6, f"Cancel took too long: {elapsed:.2f}s"
    finally:
        timer.cancel()
        tr_mod._GOOGLE_COOLDOWN_UNTIL = 0.0
        cache.close()


def test_ai_partial_fallback_429_does_not_poison_ai_cooldown_or_drop_sound_tags():
    """Regression: Google 429 inside fallback must NOT trigger AI 60s cooldown or translate [Music] tags."""
    prov = AITranslatorProvider(
        ai_provider="custom",
        base_url="https://litellm.example.invalid/v1",
        model="gpt-oss-120b",
        api_key="test-key",
    )
    # AI returns valid translation for line 1 and intentional empty string for [Music]
    fake_resp = _make_openai_resp(["হ্যালো সবাই।", ""])
    with (
        patch.object(prov._session, "post", return_value=fake_resp) as mock_post,
        patch.object(prov._fallback, "translate", side_effect=RuntimeError("Google 429")) as mock_fb,
    ):
        res = prov.translate(["Hello everyone.", "[Music]"], "en", "bn")
        assert res == ["হ্যালো সবাই।", ""]
        assert mock_post.call_count == 1
        # Intentional empty sound tag must NOT invoke Google fallback at all
        assert mock_fb.call_count == 0
        assert prov._cooldown_until == 0.0

    # Partial AI response where a non-sound slot is empty and Google fallback hits 429:
    # keeps already-translated slot, keeps source text for missing slot, never poisons AI cooldown.
    partial_resp = _make_openai_resp(["প্রথম বাক্য।", ""])
    with (
        patch.object(prov._session, "post", return_value=partial_resp),
        patch.object(prov._fallback, "translate", side_effect=RuntimeError("Google 429")),
    ):
        res_partial = prov.translate(["First sentence.", "Second sentence."], "en", "bn")
        assert res_partial == ["প্রথম বাক্য।", "Second sentence."]
        assert prov._cooldown_until == 0.0

    # When AI returns malformed JSON (ValueError) and fallback also fails with 429:
    # raises fallback error (so cache isn't polluted with English) WITHOUT poisoning AI cooldown.
    bad_resp = MagicMock()
    bad_resp.raise_for_status.return_value = None
    bad_resp.json.return_value = {"choices": [{"message": {"content": '{"error": "bad json"}'}}]}
    with (
        patch.object(prov._session, "post", return_value=bad_resp),
        patch.object(prov._fallback, "translate", side_effect=RuntimeError("Google 429")),
    ):
        try:
            prov.translate(["Fallback line"], "en", "bn")
            assert False, "Expected fallback RuntimeError"
        except RuntimeError as exc:
            assert "429" in str(exc)
        assert prov._cooldown_until == 0.0


def test_asr_transcribe_aborts_mid_stream_on_cancel_token():
    from types import SimpleNamespace
    import numpy as np
    from livedub.dub.asr import ASREngine
    from livedub.utils.cancel import CancelledError

    eng = ASREngine()
    tok = CancellationToken(5)
    yielded = 0

    def slow_iter():
        nonlocal yielded
        for i in range(5):
            yielded += 1
            if i == 1:
                tok.cancel()
            yield SimpleNamespace(text=f"seg {i}", start=float(i), end=float(i + 1), words=None)

    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        slow_iter(),
        SimpleNamespace(language="en", language_probability=0.99),
    )
    eng._model = fake_model

    try:
        eng.transcribe(np.ones(1600, dtype=np.float32), cancel_token=tok)
        assert False, "Expected CancelledError"
    except CancelledError:
        pass
    assert yielded <= 2


def test_partial_dub_sidecar_ignored_until_complete_and_legacy_heuristic(tmp_path: Path):
    import json

    sidecar = tmp_path / "lesson.dub"
    partial_segs = [
        DubSegment(id=1, src_start=180.0, src_end=185.0, src_text="mid", dst_text="মাঝে"),
    ]
    assert DubPipeline._save_dub_sidecar(sidecar, "bn", "en", 600.0, partial_segs, complete=False)
    # Partial sidecar must be rejected when require_complete=True
    assert DubPipeline._load_dub_sidecar(sidecar, "bn", duration=600.0, require_complete=True) is None
    # Complete sidecar must be accepted
    assert DubPipeline._save_dub_sidecar(sidecar, "bn", "en", 600.0, partial_segs, complete=True)
    loaded = DubPipeline._load_dub_sidecar(sidecar, "bn", duration=600.0, require_complete=True)
    assert loaded is not None and len(loaded) == 1

    # Legacy v3 file without `complete` key covering only middle slice of 600s video -> rejected
    legacy_partial = {
        "version": 3,
        "target_language": "bn",
        "source_language": "en",
        "duration": 600.0,
        "segments": [{"src_start": 180.0, "src_end": 210.0, "src_text": "mid", "dst_text": "মাঝে"}],
    }
    sidecar.write_text(json.dumps(legacy_partial), encoding="utf-8")
    assert DubPipeline._load_dub_sidecar(sidecar, "bn", duration=600.0, require_complete=True) is None

    # Legacy v3 file spanning whole video -> accepted
    legacy_full = {
        "version": 3,
        "target_language": "bn",
        "source_language": "en",
        "duration": 600.0,
        "segments": [
            {"src_start": 2.0, "src_end": 10.0, "src_text": "start", "dst_text": "শুরু"},
            {"src_start": 580.0, "src_end": 595.0, "src_text": "end", "dst_text": "শেষ"},
        ],
    }
    sidecar.write_text(json.dumps(legacy_full), encoding="utf-8")
    assert DubPipeline._load_dub_sidecar(sidecar, "bn", duration=600.0, require_complete=True) is not None


def test_coverage_ledger_covered_end_from():
    from livedub.dub.ledger import CoverageLedger

    ledger = CoverageLedger()
    ledger.add_interval(0.0, 45.0)
    ledger.add_interval(180.0, 240.0)

    assert ledger.covered_end_from(0.0) == 45.0
    assert ledger.covered_end_from(20.0) == 45.0
    assert ledger.covered_end_from(60.0) == 60.0
    assert ledger.covered_end_from(180.0) == 240.0


def test_asr_sanitizes_nan_and_skips_tiny_tail_slice():
    import threading
    import numpy as np
    from livedub.dub.asr import ASREngine

    called_pcm = []

    class _FakeModel:
        def transcribe(self, audio, **_kwargs):
            called_pcm.append(audio)
            return [], type("Info", (), {"language": "en", "language_probability": 0.99})()

    engine = ASREngine.__new__(ASREngine)
    engine._model = _FakeModel()
    engine._lock = threading.Lock()
    engine._model_size = "tiny"
    engine._device = "cpu"
    engine._compute_type = "int8"

    tiny = np.zeros(800, dtype=np.float32)
    res_tiny = engine.transcribe(tiny)
    assert res_tiny.words == []
    assert res_tiny.raw_segments == []
    assert called_pcm == []

    dirty = np.full(3200, 0.1, dtype=np.float32)
    dirty[0] = np.nan
    dirty[1] = np.inf
    dirty[2] = -np.inf
    engine.transcribe(dirty)
    assert len(called_pcm) == 1
    assert np.isfinite(called_pcm[0]).all()


def test_mymemory_rejects_api_warning_banners(monkeypatch):
    import deep_translator
    import pytest
    from livedub.dub.translate import MyMemoryTranslatorProvider

    class _FakeMM:
        def __init__(self, source, target):
            self.source = source
            self.target = target

        def translate(self, _text):
            return "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."

    monkeypatch.setattr(deep_translator, "MyMemoryTranslator", _FakeMM)
    prov = MyMemoryTranslatorProvider()
    with pytest.raises(RuntimeError, match="MyMemory"):
        prov.translate(["Hello world"], "en-GB", "bn-IN")


def test_ai_translator_retries_503_and_rejects_none_content(monkeypatch):
    import requests
    import pytest
    from livedub.dub.translate import AITranslatorProvider

    prov = AITranslatorProvider(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        model="gpt-test",
    )

    calls = {"n": 0}

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict, text: str = ""):
            self.status_code = status_code
            self._payload = payload
            self.text = text or str(payload)

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"{self.status_code}", response=self)

    def _post_503_then_ok(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResp(503, {}, text="Service Unavailable")
        return _FakeResp(200, {"choices": [{"message": {"content": '{"translations": ["হ্যালো"]}'}}]})

    monkeypatch.setattr(prov._session, "post", _post_503_then_ok)
    monkeypatch.setattr("time.sleep", lambda *_a, **_kw: None)
    out = prov._call_openai_compat("sys", "user")
    assert '"translations"' in out
    assert calls["n"] == 2

    monkeypatch.setattr(
        prov._session,
        "post",
        lambda *_a, **_kw: _FakeResp(200, {"choices": [{"message": {"content": None}}]}),
    )
    with pytest.raises(ValueError, match="empty"):
        prov._call_openai_compat("sys", "user")


def test_extract_audio_slice_timeout_kills_ffmpeg_and_403_invalidates_cache(monkeypatch):
    import subprocess
    import pytest
    from livedub.dub import audio_extract
    from livedub.dub.stream import StreamManager

    killed = {"n": 0}

    class _HungProc:
        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout)

        def kill(self):
            killed["n"] += 1

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(audio_extract, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _HungProc())
    ticks = iter([0.0, 0.0, 100.0, 100.0])
    monkeypatch.setattr(audio_extract.time, "monotonic", lambda: next(ticks, 100.0))

    with pytest.raises(RuntimeError, match="timed out"):
        audio_extract.extract_audio_slice("local.mp4", 0.0, 5.0)
    assert killed["n"] == 1

    invalidated = []
    monkeypatch.setattr(StreamManager, "invalidate_cache", classmethod(lambda cls, url: invalidated.append(url)))
    monkeypatch.setattr(StreamManager, "is_stream_url", classmethod(lambda cls, s: s.startswith("http")))
    monkeypatch.setattr(StreamManager, "resolve_audio_source", classmethod(lambda cls, s: "https://cdn.example/fresh.mp4"))

    attempts = {"n": 0}

    class _403ThenOkProc:
        def __init__(self, fail: bool):
            self._fail = fail
            self.returncode = 1 if fail else 0

        def communicate(self, timeout=None):
            if self._fail:
                return b"", b"HTTP error 403 Forbidden"
            return (b"\x00\x00" * 1600), b""

        def kill(self):
            pass

        def wait(self, timeout=None):
            return self.returncode

    def _popen_403(*_a, **_kw):
        attempts["n"] += 1
        return _403ThenOkProc(fail=(attempts["n"] == 1))

    monkeypatch.setattr(subprocess, "Popen", _popen_403)
    monkeypatch.setattr(audio_extract.time, "monotonic", lambda: 0.0)

    pcm = audio_extract.extract_audio_slice("https://youtube.com/watch?v=abc", 0.0, 1.0)
    assert invalidated == ["https://youtube.com/watch?v=abc"]
    assert attempts["n"] == 2
    assert pcm is not None and pcm.size == 800


def test_edge_tts_cancels_immediately_and_sanitizes_params(tmp_path, monkeypatch):
    import asyncio
    import sys
    import time
    import types
    import pytest
    from livedub.dub.tts import EdgeTTSProvider
    from livedub.utils.cancel import CancellationToken, CancelledError

    provider = EdgeTTSProvider(concurrency=2)
    try:
        assert EdgeTTSProvider._sanitize_rate_vol("bad-rate") == "+0%"
        assert EdgeTTSProvider._sanitize_rate_vol("+25%") == "+25%"
        assert EdgeTTSProvider._sanitize_pitch("broken") == "+0Hz"
        assert EdgeTTSProvider._sanitize_pitch("-10Hz") == "-10Hz"

        class _SlowCommunicate:
            def __init__(self, **_kwargs):
                pass

            async def save(self, _path):
                await asyncio.sleep(30.0)

        fake_edge = types.SimpleNamespace(Communicate=_SlowCommunicate)
        monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

        token = CancellationToken(1)
        out = tmp_path / "clip.mp3"

        import threading
        t = threading.Timer(0.15, token.cancel)
        t.start()
        t0 = time.monotonic()
        with pytest.raises(CancelledError):
            provider.synthesize("Hello world", "en-US-AriaNeural", "bad", "bad", "bad", out, cancel_token=token)
        elapsed = time.monotonic() - t0
        t.join(timeout=1.0)
        assert elapsed < 2.0
        assert not out.exists()
    finally:
        provider.shutdown()


def test_dub_sidecar_filters_corrupt_entries_and_fingerprint_handles_missing(tmp_path):
    import json
    from livedub.dub.audio_extract import compute_file_fingerprint
    from livedub.dub.pipeline import DubPipeline

    sidecar = tmp_path / "lesson.dub"
    sidecar.write_text(
        json.dumps(
            {
                "version": 3,
                "complete": True,
                "target_language": "bn",
                "segments": [
                    "bad-string-entry",
                    {"src_start": 5.0, "src_end": 2.0, "src_text": "reversed"},
                    {"src_start": "nan", "src_end": 3.0, "src_text": "nan"},
                    {"src_start": 1.0, "src_end": 4.0, "src_text": "Hello", "dst_text": "হ্যালো"},
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = DubPipeline._load_dub_sidecar(sidecar, "bn", require_complete=True)
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded[0]["src_text"] == "Hello"

    # Non-existent or vanished path must return a deterministic hash without raising
    fp = compute_file_fingerprint(str(tmp_path / "does_not_exist.mp4"))
    assert len(fp) == 40


def test_export_dub_opus_skips_corrupt_clip_and_guards_nonfinite_duration(tmp_path, monkeypatch):
    import subprocess
    from livedub.dub import audio_export
    from livedub.dub.timeline import DubSegment

    bad_clip = tmp_path / "bad.mp3"
    good_clip = tmp_path / "good.mp3"
    bad_clip.write_bytes(b"bad")
    good_clip.write_bytes(b"good")
    out_opus = tmp_path / "out.dub.opus"

    calls = []

    def _fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if str(bad_clip) in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        if str(good_clip) in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"\x01\x00" * 400, stderr=b"")
        # Final opus encode call
        Path_out = cmd[-1]
        from pathlib import Path
        Path(Path_out).write_bytes(b"OggS")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(audio_export, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "run", _fake_run)

    segs = [
        DubSegment(id=1, src_start=0.0, src_end=1.0, src_text="bad", clip_path=bad_clip, clip_duration=1.0, status="ready"),
        DubSegment(id=2, src_start=1.5, src_end=3.0, src_text="good", clip_path=good_clip, clip_duration=float("nan"), status="ready"),
    ]
    ok = audio_export.export_dub_opus(float("inf"), segs, out_opus)
    assert ok is True
    assert out_opus.exists()


def test_pipeline_extends_window_until_full_stop_and_coalesces_legacy_sidecar(tmp_path, monkeypatch):
    import json
    import numpy as np
    from livedub.config import AppConfig
    from livedub.dub.asr import ASREngine, ASRResult
    from livedub.dub.cache import CacheManager
    from livedub.dub.pipeline import DubPipeline
    from livedub.dub.sentences import Word
    from livedub.dub.timeline import DubTimeline
    import livedub.dub.pipeline as pipe_mod

    # 1. Legacy .dub sidecar with comma-ended fragment coalesces cleanly up to full stop
    sidecar = tmp_path / "legacy_comma.dub"
    sidecar.write_text(
        json.dumps(
            {
                "version": 3,
                "complete": True,
                "target_language": "bn",
                "segments": [
                    {"src_start": 0.5, "src_end": 6.0, "src_text": "If you run this command,", "dst_text": "আপনি যদি এই কমান্ডটি চালান,"},
                    {"src_start": 6.2, "src_end": 11.0, "src_text": "the server starts cleanly.", "dst_text": "তাহলে সার্ভারটি সঠিকভাবে চালু হবে।"},
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = DubPipeline._load_dub_sidecar(sidecar, "bn", duration=20.0, require_complete=True)
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded[0]["src_text"] == "If you run this command, the server starts cleanly."
    assert loaded[0]["dst_text"].endswith("।")

    # 2. Live pipeline extends window past startup_window_seconds when no full stop appears yet
    cfg = AppConfig()
    cfg.dub.source_language = "en"
    cfg.dub.target_language = "bn"
    cfg.dub.startup_window_seconds = 10
    cfg.dub.buffer_seconds = 15
    cfg.dub.max_sentence_seconds = 12.0
    cfg.dub.continuous_processing = True

    cache = CacheManager(tmp_path / "cache")
    timeline = DubTimeline()

    class _FakeEdgeTTS:
        def synthesize_cached(self, _cache, txt, *_a, **_kw):
            clip = tmp_path / f"clip_{abs(hash(txt))}.mp3"
            clip.write_bytes(b"mp3")
            return clip, 2.0

    class _FakeAutoTTS:
        def __init__(self):
            self.edge = _FakeEdgeTTS()
            self._mithi = type("M", (), {"is_available": staticmethod(lambda _l: False)})()
            self.last_engine_used = "edge"

        def synthesize_cached(self, c, txt, *a, **_kw):
            return self.edge.synthesize_cached(c, txt)

    sent_to_translator: list[list[str]] = []

    class _FakeTranslator:
        name = "mock"
        provider_name = "mock"

        def translate(self, texts, _src, _dst, **_kw):
            sent_to_translator.append(list(texts))
            return [t.rstrip(".") + "।" for t in texts]

    extracted_spans: list[tuple[float, float]] = []

    def _fake_extract(_fp, start_s, dur_s, **_kw):
        extracted_spans.append((round(start_s, 2), round(start_s + dur_s, 2)))
        return np.zeros(3200, dtype=np.float32)

    class _FakeASR:
        is_loaded = True

        def ensure_loaded(self, *a, **kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            # Track which span was extracted last
            s, e = extracted_spans[-1]
            if s == 0.0 and e <= 11.0:
                # 0..10s: long comma sentence with NO full stop yet!
                words = [
                    Word("If", 0.5, 1.0),
                    Word("we", 1.1, 1.5),
                    Word("deploy", 1.6, 3.0),
                    Word("this,", 3.1, 9.5),
                ]
            elif s == 0.0:
                # Extended to 0..25s (< 35s duration): finishes full sentence at 16.0s + starts unfinished "Next"
                words = [
                    Word("If", 0.5, 1.0),
                    Word("we", 1.1, 1.5),
                    Word("deploy", 1.6, 3.0),
                    Word("this,", 3.1, 9.5),
                    Word("the", 9.8, 10.5),
                    Word("system", 10.6, 12.0),
                    Word("scales", 12.1, 14.0),
                    Word("cleanly.", 14.1, 16.0),
                    Word("Next", 17.0, 18.0),
                ]
            elif s == 16.0:
                words = [
                    Word("Next", 17.0, 18.0),
                    Word("step", 18.1, 19.5),
                    Word("is", 19.6, 20.5),
                    Word("done.", 20.6, 22.0),
                ]
            else:
                words = []
            return ASRResult(words=words, language="en", language_probability=0.99, raw_segments=[])

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", _fake_extract)
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _FakeASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _FakeTranslator())

    pipe = DubPipeline(cfg, cache, _FakeEdgeTTS(), timeline, tmp_path / "models")  # type: ignore[arg-type]
    pipe._auto_tts = _FakeAutoTTS()  # type: ignore[assignment]
    vid = tmp_path / "video.mp4"
    vid.write_bytes(b"00")

    from livedub.utils.cancel import CancellationToken
    tok = CancellationToken(1)
    pipe._generation = 1
    pipe._cancel_token = tok
    pipe._file_path = str(vid)
    pipe._duration = 35.0
    pipe._asr_worker(1, tok, 0.0)
    pipe.shutdown()
    cache.close()

    # Must NEVER have sent "If we deploy this," or dangling "Next" by itself!
    flat_sent = [item for batch in sent_to_translator for item in batch]
    assert "If we deploy this," not in flat_sent
    assert "Next" not in flat_sent
    assert flat_sent == [
        "If we deploy this, the system scales cleanly.",
        "Next step is done.",
    ]
    # Window 0..10 extended automatically to 0..25 before committing, then resumed at 16.0
    assert extracted_spans[0] == (0.0, 10.0)
    assert extracted_spans[1] == (0.0, 25.0)
    assert extracted_spans[2][0] == 16.0


def test_tts_silence_trim_and_adaptive_rate_calibration(tmp_path, monkeypatch):
    import subprocess
    from livedub.dub import tts as tts_mod
    from livedub.dub.tts import AutoTTSProvider, EdgeTTSProvider, _trim_mp3_silence

    # 1. _trim_mp3_silence replaces file cleanly when ffmpeg produces valid trimmed audio >= 0.15s
    sample = tmp_path / "clip.mp3"
    sample.write_bytes(b"untrimmed-bytes")
    durations = {str(sample): 3.2}

    def _fake_run(cmd, **_kwargs):
        trim_out = Path(cmd[-1])
        trim_out.write_bytes(b"trimmed-bytes")
        durations[str(trim_out)] = 2.1
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(tts_mod, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(tts_mod, "measure_mp3_duration", lambda p: durations.get(str(p), 0.0))
    monkeypatch.setattr(subprocess, "run", _fake_run)

    _trim_mp3_silence(sample)
    assert sample.read_bytes() == b"trimmed-bytes"

    # 2. Adaptive rate estimation preserves natural voice when video fast-forward can close gaps,
    # never drops below min_audio_speed, and speeds up for tight overflowing slots
    edge = EdgeTTSProvider(concurrency=1)
    try:
        auto = AutoTTSProvider(edge, tmp_path / "models")
        text = "এবার আমরা একটি উদাহরণ দেখে নেব এবং এটি ডিপ্লয় করব।"  # >6 chars
        # 42 non-space chars at 12 cps -> est_dur ~ 3.5s
        # Roomy 5.0s slot with 1.50x video fast-forward keeps voice at +0% (not sluggish!)
        natural_rate = auto.estimate_adaptive_rate(
            text,
            target_duration_s=5.0,
            base_rate="+0%",
            voice_key="bn-BD-NabanitaNeural",
            min_audio_speed=0.95,
            max_audio_speed=1.40,
            max_video_speed=1.50,
        )
        assert natural_rate == "+0%"

        # Even huge gaps respect min_audio_speed floor (never -25% sluggish speech)
        huge_gap_rate = auto.estimate_adaptive_rate(
            text,
            target_duration_s=12.0,
            base_rate="+0%",
            voice_key="bn-BD-NabanitaNeural",
            min_audio_speed=0.95,
            max_audio_speed=1.40,
            max_video_speed=1.50,
        )
        assert int(huge_gap_rate.rstrip("%")) >= -6

        # With video fast-forward disabled and lower min_audio_speed, allows gentle slowdown
        slow_rate = auto.estimate_adaptive_rate(
            text,
            target_duration_s=5.0,
            base_rate="+0%",
            voice_key="bn-BD-NabanitaNeural",
            min_audio_speed=0.78,
            max_audio_speed=1.30,
            max_video_speed=1.0,
        )
        assert slow_rate.startswith("-") and slow_rate.endswith("%")

        fast_rate = auto.estimate_adaptive_rate(
            text,
            target_duration_s=2.6,
            base_rate="+0%",
            voice_key="bn-BD-NabanitaNeural",
            min_audio_speed=0.95,
            max_audio_speed=1.40,
            max_video_speed=1.50,
        )
        assert fast_rate.startswith("+") and int(fast_rate.rstrip("%")) > 10

        # Near-exact match keeps +0% base rate
        near_rate = auto.estimate_adaptive_rate(text, target_duration_s=3.5, base_rate="+0%", voice_key="bn-BD-NabanitaNeural")
        assert near_rate == "+0%"

        # Rolling EMA updates per-voice speed accurately
        auto.record_observed_duration(text, dur_s=2.0, applied_rate="+0%", voice_key="bn-BD-NabanitaNeural")
        assert auto._voice_cps["bn-BD-NabanitaNeural"] > 12.0
    finally:
        edge.shutdown()


def test_edge_tts_shutdown_and_timeline_bisect_performance(tmp_path):
    import time
    from pathlib import Path
    from livedub.dub.timeline import DubSegment, DubTimeline
    from livedub.dub.tts import EdgeTTSProvider

    # 1. EdgeTTSProvider.shutdown() completes near-instantly (never stalls 2s waiting on stopped loop)
    p = EdgeTTSProvider(concurrency=2)
    t0 = time.monotonic()
    p.shutdown()
    assert (time.monotonic() - t0) < 0.35
    assert p._closed is True

    # 2. DubTimeline O(log N) binary-indexed lookups stay exact including overlaps & boundary padding
    tl = DubTimeline()
    clip = tmp_path / "c.mp3"
    clip.write_bytes(b"mp3")
    segs = [
        DubSegment(id=i + 1, src_start=float(i * 4), src_end=float(i * 4 + 3), src_text="a", clip_path=clip, clip_duration=2.0, status="ready")
        for i in range(500)
    ]
    # Add in reversed order to verify sort + bisect index consistency
    tl.add_segments(list(reversed(segs)))
    hit = tl.get_active_speech_span(1001.5)
    assert hit is not None and hit.id == 251
    assert tl.registry.get_segment_at(1001.5) is hit
    assert tl.get_active_speech_span(1003.5) is None  # inside [1003..1004] gap outside +/-0.15 pad
    assert len(tl.get_from(1990.0)) == 3
    assert len(tl.registry.get_ready_from(1990.0)) == 3


def test_ai_fallback_model_chain_recovery_and_google_last_resort(tmp_path: Path, monkeypatch):
    from livedub.dub import translate as tr_mod

    fake_now = [100.0]
    monkeypatch.setattr(tr_mod.time, "monotonic", lambda: fake_now[0])

    # 1. Optional fallback disabled -> primary failure goes directly to Google Translate
    no_fb = AITranslatorProvider(
        ai_provider="openai",
        base_url="https://primary.invalid/v1",
        model="gpt-4o-mini",
        api_key="p-key",
        fallback_enabled=False,
        fallback_model="llama-3.3-70b-versatile",
        fallback_api_key="f-key",
    )
    with (
        patch.object(no_fb._session, "post", side_effect=RuntimeError("primary down")),
        patch.object(no_fb._fallback, "translate", return_value=["গুগল অনুবাদ।"]) as mock_google,
    ):
        out = no_fb.translate(["Line 1"], "en", "bn")
        assert out == ["গুগল অনুবাদ।"]
        assert no_fb.active_provider_cache_id == "google"
        mock_google.assert_called_once()

    # 2. Fallback enabled -> primary fail switches to fallback AI, shares context, probes primary periodically & recovers
    fake_now[0] = 200.0
    prov = AITranslatorProvider(
        ai_provider="ollama_cloud",
        base_url="https://primary.example/v1",
        model="primary-model",
        api_key="p-key",
        fallback_enabled=True,
        fallback_ai_provider="groq",
        fallback_base_url="https://fallback.example/v1",
        fallback_model="fallback-model",
        fallback_api_key="f-key",
        recovery_check_s=30,
    )
    primary_ok = [False]
    fallback_ok = [True]
    calls: list[tuple[str, str]] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        model_name = json["model"]
        user_msg = json["messages"][1]["content"]
        calls.append((model_name, user_msg))
        if model_name == "primary-model":
            if not primary_ok[0]:
                raise RuntimeError("primary 503")
            return _make_openai_resp(["প্রাইমারি ফিরে এসেছে।"])
        if not fallback_ok[0]:
            raise RuntimeError("fallback 429")
        return _make_openai_resp(["ফলব্যাক অনুবাদ।"])

    cache = CacheManager(tmp_path, max_gb=0.5)
    try:
        ct = CachedTranslator(prov, cache, retries=0)
        with (
            patch.object(prov._session, "post", side_effect=fake_post),
            patch.object(prov._fallback, "translate", return_value=["গুগল শেষ ভরসা।"]) as mock_last_google,
        ):
            # Batch 1 (t=200s): primary fails -> switches smoothly to fallback AI without calling Google
            r1 = ct.translate_batch(["Primary fails now."], "en", "bn")
            assert r1 == ["ফলব্যাক অনুবাদ।"]
            assert ct.active_provider_name == "ai_fallback:groq:fallback-model"
            assert [m for m, _ in calls] == ["primary-model", "fallback-model"]
            mock_last_google.assert_not_called()
            # Must NOT pollute primary's cache key with fallback translation
            assert cache.get_translation("Primary fails now.", "en", "bn", prov.cache_provider_key()) is None

            # Batch 2 (t=210s, inside 30s cooldown): skips dead primary immediately -> uses fallback AI directly
            calls.clear()
            fake_now[0] = 210.0
            r2 = ct.translate_batch(["Fast fallback path."], "en", "bn")
            assert r2 == ["ফলব্যাক অনুবাদ।"]
            assert [m for m, _ in calls] == ["fallback-model"]

            # Batch 3 (t=235s >= cooldown): probes primary; still down -> fallback serves seamlessly & backs off to 60s
            calls.clear()
            fake_now[0] = 235.0
            r3 = ct.translate_batch(["Probe while down."], "en", "bn")
            assert r3 == ["ফলব্যাক অনুবাদ।"]
            assert [m for m, _ in calls] == ["primary-model", "fallback-model"]
            assert prov._cooldown_until == 235.0 + 60.0

            # Batch 4 (t=260s < 295s): primary back up, still waiting backed-off check -> fallback works
            calls.clear()
            fake_now[0] = 260.0
            primary_ok[0] = True
            r4 = ct.translate_batch(["Wait until check."], "en", "bn")
            assert [m for m, _ in calls] == ["fallback-model"]

            # Batch 5 (t=296s >= 295s): periodic check sees primary recovered -> switches cleanly back to primary!
            calls.clear()
            fake_now[0] = 296.0
            r5 = ct.translate_batch(["Primary recovered."], "en", "bn")
            assert r5 == ["প্রাইমারি ফিরে এসেছে।"]
            assert [m for m, _ in calls] == ["primary-model"]
            assert prov._primary_failures == 0
            assert ct.active_provider_name == "ai:ollama_cloud:primary-model"
            # Sliding context from earlier fallback translation is preserved seamlessly for recovered primary!
            assert "ফলব্যাক অনুবাদ।" in calls[0][1]

            # Batch 6: when BOTH primary and fallback fail, falls back last to Google Translate
            primary_ok[0] = False
            fallback_ok[0] = False
            calls.clear()
            r6 = ct.translate_batch(["Both AI models fail."], "en", "bn")
            assert r6 == ["গুগল শেষ ভরসা।"]
            assert ct.active_provider_name == "google"
            assert [m for m, _ in calls] == ["primary-model", "fallback-model"]
            mock_last_google.assert_called_once()
    finally:
        cache.close()


def test_asr_engine_streams_first_complete_sentence_early():
    import numpy as np
    from livedub.dub.asr import ASREngine

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float):
            self.word = word
            self.start = start
            self.end = end
            self.probability = 0.99

    class _FakeSeg:
        def __init__(self, text: str, start: float, end: float, words):
            self.text = text
            self.start = start
            self.end = end
            self.words = words
            self.no_speech_prob = 0.01
            self.avg_logprob = -0.1
            self.compression_ratio = 1.1

    class _FakeInfo:
        language = "en"
        language_probability = 0.99

    seg2_gate = threading.Event()
    streamed_hits: list[list[str]] = []

    class _FakeWhisperModel:
        def transcribe(self, pcm, **_kw):
            def _gen():
                yield _FakeSeg(
                    "First sentence is complete.",
                    0.5,
                    3.2,
                    [
                        _FakeWord("First", 0.5, 1.0),
                        _FakeWord("sentence", 1.1, 1.8),
                        _FakeWord("is", 1.9, 2.2),
                        _FakeWord("complete.", 2.3, 3.2),
                    ],
                )
                assert seg2_gate.wait(timeout=3.0)
                yield _FakeSeg(
                    "Second sentence arrives later.",
                    3.5,
                    6.8,
                    [
                        _FakeWord("Second", 3.5, 4.1),
                        _FakeWord("sentence", 4.2, 5.0),
                        _FakeWord("arrives", 5.1, 5.8),
                        _FakeWord("later.", 5.9, 6.8),
                    ],
                )

            return _gen(), _FakeInfo()

    engine = ASREngine()
    engine._model = _FakeWhisperModel()
    pcm = np.zeros(16000, dtype=np.float32)

    result_box = []

    def _run():
        res = engine.transcribe(
            pcm,
            time_offset=0.0,
            on_first_sentences=lambda sents: streamed_hits.append([s.text for s in sents]),
        )
        result_box.append(res)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    deadline = time.monotonic() + 2.0
    while not streamed_hits and time.monotonic() < deadline:
        time.sleep(0.01)

    # First sentence MUST arrive BEFORE seg2 is even yielded by Whisper!
    assert streamed_hits == [["First sentence is complete."]]
    seg2_gate.set()
    t.join(timeout=2.0)
    assert len(result_box) == 1
    assert len(result_box[0].raw_segments) == 2


def test_pipeline_async_startup_split_and_parallel_translations(tmp_path, monkeypatch):
    import numpy as np
    from PySide6.QtCore import QCoreApplication, Qt
    from livedub.dub import pipeline as pipe_mod
    from livedub.dub.asr import ASRResult, ASREngine
    from livedub.dub.sentences import Word
    from livedub.utils.cancel import CancellationToken

    _ = QCoreApplication.instance() or QCoreApplication([])
    cfg = AppConfig()
    cfg.dub.source_language = "en"
    cfg.dub.target_language = "bn"
    cfg.dub.startup_window_seconds = 14
    cfg.dub.buffer_seconds = 20
    cfg.dub.continuous_processing = True

    cache = CacheManager(tmp_path / "cache")
    timeline = DubTimeline()

    class _FakeEdgeTTS:
        def synthesize_cached(self, _c, txt, *_a, **_kw):
            clip = tmp_path / f"clip_{abs(hash(txt))}.mp3"
            clip.write_bytes(b"mp3")
            return clip, 1.8

    class _FakeAutoTTS:
        def __init__(self):
            self.edge = _FakeEdgeTTS()
            self._mithi = type("M", (), {"is_available": staticmethod(lambda _l: False)})()
            self.last_engine_used = "edge"

        def synthesize_cached(self, c, txt, *a, **_kw):
            return self.edge.synthesize_cached(c, txt)

    startup_fired = threading.Event()
    in_flight_lock = threading.Lock()
    active_cnt = 0
    max_concurrent = 0
    seen_batches: list[list[str]] = []

    class _ParallelTranslator:
        name = "mock"
        provider_name = "mock"

        def translate(self, texts, _src, _dst, **_kw):
            nonlocal active_cnt, max_concurrent
            seen_batches.append(list(texts))
            if texts == ["One."] or texts == ["One is ready."]:
                return [t.rstrip(".") + "।" for t in texts]
            # Wait for startup_ready on remaining batches to prove S0 doesn't wait behind them
            assert startup_fired.wait(timeout=3.0)
            with in_flight_lock:
                active_cnt += 1
                max_concurrent = max(max_concurrent, active_cnt)
            try:
                time.sleep(0.08)
                return [t.rstrip(".") + "।" for t in texts]
            finally:
                with in_flight_lock:
                    active_cnt -= 1

    class _FakeASR:
        is_loaded = True

        def ensure_loaded(self, *a, **kw):
            pass

        def transcribe(self, _pcm, time_offset=0.0, **_kw):
            if time_offset < 1.0:
                words = [
                    Word("One", 0.5, 1.0), Word("is", 1.1, 1.5), Word("ready.", 1.6, 3.0),
                    Word("Two", 3.5, 4.0), Word("runs.", 4.1, 5.5),
                    Word("Three", 6.0, 6.5), Word("runs.", 6.6, 8.0),
                    Word("Four", 8.5, 9.0), Word("runs.", 9.1, 11.0),
                ]
            else:
                words = [
                    Word("Five", 11.5, 12.0), Word("runs.", 12.1, 14.0),
                    Word("Six", 14.5, 15.0), Word("runs.", 15.1, 18.0),
                ]
            return ASRResult(words=words, language="en", language_probability=0.99, raw_segments=[])

    monkeypatch.setattr(pipe_mod, "extract_audio_slice", lambda *_a, **_kw: np.zeros(3200, dtype=np.float32))
    monkeypatch.setattr(ASREngine, "instance", classmethod(lambda cls: _FakeASR()))
    monkeypatch.setattr(pipe_mod, "build_translator", lambda *_a, **_kw: _ParallelTranslator())

    pipe = DubPipeline(cfg, cache, _FakeEdgeTTS(), timeline, tmp_path / "models")  # type: ignore[arg-type]
    pipe._auto_tts = _FakeAutoTTS()  # type: ignore[assignment]
    pipe.startup_ready.connect(lambda _g: startup_fired.set(), Qt.ConnectionType.DirectConnection)
    vid = tmp_path / "video.mp4"
    vid.write_bytes(b"00")
    try:
        tok = CancellationToken(1)
        pipe._generation = 1
        pipe._cancel_token = tok
        pipe._file_path = str(vid)
        pipe._duration = 20.0
        pipe._asr_worker(1, tok, 0.0)
        assert startup_fired.is_set()
        assert seen_batches[0] == ["One is ready."]
        assert max_concurrent >= 2
    finally:
        pipe.shutdown()
        cache.close()





