"""Translation interface, providers (Google, MyMemory, LibreTranslate), batching & caching."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from abc import ABC, abstractmethod

from ..constants import DEFAULT_AI_SYSTEM_PROMPT, LANGUAGE_NAMES
from ..utils.net import create_session
from .cache import CacheManager

logger = logging.getLogger(__name__)

_GOOGLE_RATE_LOCK = threading.Lock()
_GOOGLE_LAST_REQ_T = 0.0
_GOOGLE_MIN_INTERVAL = 0.30


class Translator(ABC):
    """Abstract translation provider."""

    name: str = "base"

    @abstractmethod
    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        """Translate a list of strings from `src` to `dst`, preserving order and count."""


def _normalize_lang_for_google(code: str) -> str:
    if code == "zh":
        return "zh-CN"
    return code


class GoogleTranslatorProvider(Translator):
    name = "google"

    def __init__(self, timeout_s: int = 10) -> None:
        self._timeout_s = timeout_s
        self._session = create_session(timeout_s)

    def _rate_limit(self) -> None:
        global _GOOGLE_LAST_REQ_T
        with _GOOGLE_RATE_LOCK:
            now = time.monotonic()
            wait = _GOOGLE_MIN_INTERVAL - (now - _GOOGLE_LAST_REQ_T)
            if wait > 0:
                time.sleep(wait)
            _GOOGLE_LAST_REQ_T = time.monotonic()

    def _gtx_translate_one(self, text: str, s_code: str, d_code: str) -> str:
        for attempt in range(3):
            self._rate_limit()
            resp = self._session.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": s_code, "tl": d_code, "dt": "t", "q": text},
                timeout=self._timeout_s,
            )
            if resp.status_code == 429:
                wait_s = 2.5 * (attempt + 1)
                logger.warning("Google Translate 429 Too Many Requests; backing off for %.1fs...", wait_s)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                return "".join(str(part[0]) for part in data[0] if part and part[0] is not None).strip()
            raise RuntimeError("Unexpected response from Google gtx endpoint")
        raise RuntimeError("Google gtx failed after retries (rate-limited)")

    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        s_code = "auto" if (not src or src == "auto") else _normalize_lang_for_google(src)
        d_code = _normalize_lang_for_google(dst)

        # Batch using newline separation when total length is modest
        if len(texts) > 1:
            clean_texts = [t.replace("\n", " ").strip() for t in texts]
            joined = "\n".join(clean_texts)
            if len(joined) < 3500:
                try:
                    blob = self._gtx_translate_one(joined, s_code, d_code)
                    parts = [p.strip() for p in blob.splitlines() if p.strip()]
                    if len(parts) == len(texts):
                        return parts
                except Exception as exc:
                    logger.debug("Google gtx batch failed (%s); falling back to per-sentence.", exc)

        # Per-sentence via gtx, falling back to deep_translator -> MyMemory on rate-limit
        out: list[str] = []
        for t in texts:
            try:
                out.append(self._gtx_translate_one(t, s_code, d_code))
            except Exception as gtx_exc:
                try:
                    from deep_translator import GoogleTranslator
                    self._rate_limit()
                    res = GoogleTranslator(source=s_code, target=d_code).translate(t)
                    out.append(res if res is not None else t)
                except Exception:
                    try:
                        mm = MyMemoryTranslatorProvider()
                        out.append(mm.translate([t], src, dst)[0])
                    except Exception:
                        raise gtx_exc
        return out


class MyMemoryTranslatorProvider(Translator):
    name = "mymemory"

    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        from deep_translator import MyMemoryTranslator

        s_code = "en" if (not src or src == "auto") else src
        mm = MyMemoryTranslator(source=s_code, target=dst)
        out: list[str] = []
        for t in texts:
            res = mm.translate(t)
            out.append(res if res is not None else t)
        return out


class LibreTranslateProvider(Translator):
    name = "libretranslate"

    def __init__(self, url: str, api_key: str = "", timeout_s: int = 10) -> None:
        self._url = url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._session = create_session(timeout_s)

    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        if not self._url:
            raise RuntimeError("LibreTranslate URL is not configured")
        endpoint = f"{self._url}/translate"
        s_code = "auto" if (not src or src == "auto") else src
        out: list[str] = []
        for t in texts:
            payload: dict[str, str] = {"q": t, "source": s_code, "target": dst, "format": "text"}
            if self._api_key:
                payload["api_key"] = self._api_key
            resp = self._session.post(endpoint, json=payload, timeout=self._timeout_s)
            resp.raise_for_status()
            data = resp.json()
            out.append(str(data.get("translatedText", t)))
        return out


class AITranslatorProvider(Translator):
    """
    OpenAI-compatible & Anthropic AI translator with CSE technical-term preservation
    and automatic fallback to GoogleTranslatorProvider if API key is missing or call fails.
    """

    name = "ai"

    def __init__(
        self,
        ai_provider: str = "ollama_cloud",
        base_url: str = "https://ollama.com/v1",
        model: str = "gemma4:31b-cloud",
        api_key: str = "",
        system_prompt: str = DEFAULT_AI_SYSTEM_PROMPT,
        timeout_s: int = 20,
    ) -> None:
        self._ai_provider = ai_provider
        self._base_url = base_url.strip().rstrip("/")
        self._model = model.strip()
        self._api_key = api_key.strip()
        self._system_prompt = system_prompt.strip() or DEFAULT_AI_SYSTEM_PROMPT
        self._timeout_s = max(5, int(timeout_s))
        self._session = create_session(self._timeout_s)
        self._fallback = GoogleTranslatorProvider(timeout_s=self._timeout_s)

    @property
    def provider_cache_id(self) -> str:
        return f"ai:{self._ai_provider}:{self._model}"

    def _format_system_prompt(self, src: str, dst: str) -> tuple[str, str, str]:
        src_name = "auto-detected language" if (not src or src == "auto") else LANGUAGE_NAMES.get(src.split("-")[0].lower(), src)
        dst_name = LANGUAGE_NAMES.get(dst.split("-")[0].lower(), dst)
        # Use str.replace so literal JSON braces like {"translations": [...]} never raise KeyError
        prompt = self._system_prompt.replace("{src}", src_name).replace("{dst}", dst_name)
        prompt = prompt.replace("{{", "{").replace("}}", "}")
        return prompt, src_name, dst_name

    def _parse_json_translations(self, content: str, expected_count: int) -> list[str]:
        txt = content.strip()
        # Strip markdown code fences if present
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)

        items: list[str] | None = None

        # Extract JSON object or array
        obj_match = re.search(r"\{.*\}", txt, re.DOTALL)
        if obj_match:
            try:
                data = json.loads(obj_match.group(0))
                if isinstance(data, dict) and isinstance(data.get("translations"), list):
                    candidate = [str(x).strip() for x in data["translations"]]
                    if len(candidate) == expected_count:
                        return candidate
                    if 0 < len(candidate) < expected_count:
                        items = candidate  # partial — save and try to fill below
            except Exception:
                pass

        arr_match = re.search(r"\[.*\]", txt, re.DOTALL)
        if arr_match and items is None:
            try:
                data = json.loads(arr_match.group(0))
                if isinstance(data, list):
                    candidate = [str(x).strip() for x in data]
                    if len(candidate) == expected_count:
                        return candidate
                    if 0 < len(candidate) < expected_count:
                        items = candidate
            except Exception:
                pass

        if items is not None:
            # Partial response: use what we got, leave the rest empty (caller will fallback per-item)
            logger.warning(
                "AI returned %d/%d translations — using partial result.", len(items), expected_count
            )
            # Pad with empty strings so caller can detect missing entries
            return items + [""] * (expected_count - len(items))

        raise ValueError(f"AI response did not contain {expected_count} translations: {txt[:200]}")

    def _call_anthropic(self, sys_prompt: str, user_prompt: str) -> str:
        base = self._base_url
        url = base if base.endswith("/messages") else f"{base}/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self._model,
            "max_tokens": 4096,
            "system": sys_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0.3,
        }
        resp = self._session.post(url, headers=headers, json=payload, timeout=self._timeout_s)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")

    def _call_openai_compat(self, sys_prompt: str, user_prompt: str) -> str:
        base = self._base_url
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict = {
            "model": self._model,
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
        }
        for attempt in range(3):
            resp = self._session.post(url, headers=headers, json=payload, timeout=self._timeout_s)
            if resp.status_code == 429:
                wait_s = 2.0 * (attempt + 1)
                logger.warning("AI API 429 Too Many Requests; backing off for %.1fs...", wait_s)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in AI response: {data}")
            return str(choices[0]["message"]["content"])
        raise RuntimeError("AI completions failed after retries (429 Too Many Requests)")

    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        if not texts:
            return []
        # Automatic fallback to Google Translate when API key is not configured
        if not self._api_key and "localhost" not in self._base_url and "127.0.0.1" not in self._base_url:
            logger.info("AI API key is empty; falling back to Google Translate.")
            return self._fallback.translate(texts, src, dst)

        # Batch in chunks of 5 full sentences to avoid LLM token limits & rate-limiting
        CHUNK_SIZE = 5
        if len(texts) > CHUNK_SIZE:
            all_results: list[str] = []
            for i in range(0, len(texts), CHUNK_SIZE):
                chunk = texts[i : i + CHUNK_SIZE]
                all_results.extend(self.translate(chunk, src, dst))
            return all_results

        sys_prompt, src_name, dst_name = self._format_system_prompt(src, dst)
        numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
        user_prompt = (
            f"Translate these {len(texts)} sentences from {src_name} into {dst_name} in order "
            f"and return ONLY JSON {{\"translations\": [...]}} with {len(texts)} strings:\n\n{numbered}"
        )

        try:
            if self._ai_provider == "anthropic":
                raw = self._call_anthropic(sys_prompt, user_prompt)
            else:
                raw = self._call_openai_compat(sys_prompt, user_prompt)
            results = self._parse_json_translations(raw, len(texts))
            # Fill any empty slots (partial AI response) with Google Translate
            missing = [i for i, r in enumerate(results) if not r]
            if missing:
                fb = self._fallback.translate([texts[i] for i in missing], src, dst)
                for idx, tr in zip(missing, fb):
                    results[idx] = tr
            return results
        except Exception as exc:
            logger.warning("AI translation failed (%s); falling back to Google Translate.", exc)
            return self._fallback.translate(texts, src, dst)


def build_translator(
    provider: str,
    timeout_s: int = 20,
    libretranslate_url: str = "",
    libretranslate_key: str = "",
    ai_provider: str = "ollama_cloud",
    ai_base_url: str = "https://ollama.com/v1",
    ai_model: str = "gemma4:31b-cloud",
    ai_api_key: str = "",
    ai_system_prompt: str = DEFAULT_AI_SYSTEM_PROMPT,
) -> Translator:
    if provider == "ai":
        return AITranslatorProvider(
            ai_provider=ai_provider,
            base_url=ai_base_url,
            model=ai_model,
            api_key=ai_api_key,
            system_prompt=ai_system_prompt,
            timeout_s=timeout_s,
        )
    if provider == "mymemory":
        return MyMemoryTranslatorProvider()
    if provider == "libretranslate":
        return LibreTranslateProvider(libretranslate_url, libretranslate_key, timeout_s=timeout_s)
    return GoogleTranslatorProvider(timeout_s=timeout_s)


class CachedTranslator:
    """Handles caching, retries with exponential back-off, and same-language skip."""

    def __init__(self, provider: Translator, cache: CacheManager | None, retries: int = 3) -> None:
        self._provider = provider
        self._cache = cache
        self._retries = max(0, int(retries))

    @property
    def provider_name(self) -> str:
        return getattr(self._provider, "provider_cache_id", self._provider.name)

    def translate_batch(self, texts: list[str], src: str, dst: str) -> list[str]:
        if not texts:
            return []
        if src and src != "auto" and src.split("-")[0].lower() == dst.split("-")[0].lower():
            return list(texts)

        results: list[str | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for i, txt in enumerate(texts):
            if not txt.strip():
                results[i] = ""
                continue
            if self._cache is not None:
                cached = self._cache.get_translation(txt, src, dst, self._provider.name)
                if cached is not None:
                    results[i] = cached
                    continue
            missing_indices.append(i)
            missing_texts.append(txt)

        if missing_texts:
            translated = self._translate_with_retries(missing_texts, src, dst)
            for idx, orig, tr_txt in zip(missing_indices, missing_texts, translated):
                results[idx] = tr_txt
                if self._cache is not None and tr_txt:
                    self._cache.put_translation(orig, src, dst, self._provider.name, tr_txt)

        return [r if r is not None else orig for r, orig in zip(results, texts)]

    def _translate_with_retries(self, texts: list[str], src: str, dst: str) -> list[str]:
        last_exc: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                out = self._provider.translate(texts, src, dst)
                if len(out) == len(texts):
                    return out
                # Count mismatch fallback: one by one
                single_out: list[str] = []
                for t in texts:
                    single_out.extend(self._provider.translate([t], src, dst))
                return single_out
            except Exception as exc:
                last_exc = exc
                if attempt < self._retries:
                    if "429" in str(exc) or (hasattr(exc, "response") and getattr(exc.response, "status_code", None) == 429):
                        delay = max(2.5, 2.0 * (attempt + 1))
                    else:
                        delay = 0.5 * (2 ** attempt)
                    logger.warning(
                        "Translation attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1, self._retries + 1, exc, delay,
                    )
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc
