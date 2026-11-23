"""Unit tests for AITranslatorProvider: batch JSON, CSE prompt, and Google fallback."""

from unittest.mock import MagicMock, patch

from livedub.dub.translate import AITranslatorProvider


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
