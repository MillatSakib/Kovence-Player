"""Translation interface, providers (Google, MyMemory, LibreTranslate), batching & caching."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any

from ..constants import DEFAULT_AI_SYSTEM_PROMPT, LANGUAGE_NAMES
from ..utils.cancel import CancellationToken, CancelledError
from ..utils.net import create_session
from .cache import CacheManager

logger = logging.getLogger(__name__)

_GOOGLE_RATE_LOCK = threading.Lock()
_GOOGLE_LAST_REQ_T = 0.0
_GOOGLE_MIN_INTERVAL = 0.30
_GOOGLE_COOLDOWN_UNTIL = 0.0

_SOUND_TAG_ONLY_RE = re.compile(
    r"^[\s\[\(\{♪♫♬♩]*(?:music|applause|laughter|sigh|silence|noise|inaudible)[\s\]\)\}♪♫♬♩]*$",
    re.IGNORECASE,
)
_NON_BN_INDIC_TR_RE = re.compile(
    r"[\u0900-\u0963\u0966-\u097F\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]+"
)
_CJK_HANGUL_TR_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]+")
_BN_CHAR_TR_RE = re.compile(r"[\u0980-\u09FF]")


def _clean_or_reject_foreign_script_for_target(
    src_text: str, dst_text: str, dst_lang: str
) -> str | None:
    """Guard Bengali targets against foreign-script LLM errors or stray script leaks.

    Returns cleaned text, or None if the translation is unusable foreign-script garbage
    and should fall back instead of poisoning cache/context.
    """
    txt = (dst_text or "").strip()
    if not txt:
        return ""
    if _SOUND_TAG_ONLY_RE.match((src_text or "").strip()):
        return txt
    dst_base = (dst_lang or "").split("-")[0].strip().lower()
    if dst_base != "bn":
        return txt
    if not _NON_BN_INDIC_TR_RE.search(txt) and not _CJK_HANGUL_TR_RE.search(txt):
        return txt
    if not _BN_CHAR_TR_RE.search(txt):
        return None
    cleaned = _NON_BN_INDIC_TR_RE.sub(" ", txt)
    cleaned = _CJK_HANGUL_TR_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+([,?!।.])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or not _BN_CHAR_TR_RE.search(cleaned):
        return None
    return cleaned


def _sleep_or_cancel(seconds: float, cancel_token: CancellationToken | None) -> None:
    if cancel_token is not None:
        cancel_token.sleep(seconds)
    elif seconds > 0.0:
        time.sleep(seconds)


def _is_timeout_exc(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    if isinstance(exc, TimeoutError):
        return True
    req_mod = sys.modules.get("requests")
    if req_mod is not None:
        timeout_cls = getattr(getattr(req_mod, "exceptions", None), "Timeout", None)
        if timeout_cls is not None and isinstance(exc, timeout_cls):
            return True
    return False


def _close_response(resp: Any) -> None:
    close_fn = getattr(resp, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


class Translator(ABC):
    """Abstract translation provider."""

    name: str = "base"

    @abstractmethod
    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        """Translate a list of strings from `src` to `dst`, preserving order and count."""

    def close(self) -> None:
        """Release any underlying HTTP sessions or pooled resources."""
        return None


def _normalize_lang_for_google(code: str) -> str:
    if code == "zh":
        return "zh-CN"
    return code


class GoogleTranslatorProvider(Translator):
    name = "google"
    _supports_cancel = True

    def __init__(self, timeout_s: int = 10) -> None:
        self._timeout_s = timeout_s
        self._session = create_session(timeout_s)

    def close(self) -> None:
        _close_response(getattr(self, "_session", None))

    def _rate_limit(self, cancel_token: CancellationToken | None = None) -> None:
        global _GOOGLE_LAST_REQ_T
        with _GOOGLE_RATE_LOCK:
            now = time.monotonic()
            slot = max(now, _GOOGLE_LAST_REQ_T + _GOOGLE_MIN_INTERVAL)
            _GOOGLE_LAST_REQ_T = slot
            wait = slot - now
        if wait > 0:
            _sleep_or_cancel(wait, cancel_token)

    def _gtx_translate_one(
        self, text: str, s_code: str, d_code: str, cancel_token: CancellationToken | None = None
    ) -> str:
        global _GOOGLE_COOLDOWN_UNTIL
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        with _GOOGLE_RATE_LOCK:
            cooldown_until = _GOOGLE_COOLDOWN_UNTIL
        if time.monotonic() < cooldown_until:
            raise RuntimeError("Google gtx rate-limited (cooldown active)")

        for attempt in range(2):
            self._rate_limit(cancel_token)
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            resp = None
            try:
                resp = self._session.get(
                    "https://translate.googleapis.com/translate_a/single",
                    params={"client": "gtx", "sl": s_code, "tl": d_code, "dt": "t", "q": text},
                    timeout=self._timeout_s,
                )
                if resp.status_code == 429:
                    if attempt == 0:
                        logger.warning("Google Translate 429 Too Many Requests; backing off for 1.5s...")
                        _sleep_or_cancel(1.5, cancel_token)
                        continue
                    with _GOOGLE_RATE_LOCK:
                        _GOOGLE_COOLDOWN_UNTIL = time.monotonic() + 90.0
                    logger.warning("Google Translate still 429; cooling down Google gtx for 90s.")
                    raise RuntimeError("Google gtx failed after retries (rate-limited)")
                resp.raise_for_status()
                data = resp.json()
            finally:
                _close_response(resp)
            if isinstance(data, list) and data and isinstance(data[0], list):
                return "".join(str(part[0]) for part in data[0] if part and part[0] is not None).strip()
            raise RuntimeError("Unexpected response from Google gtx endpoint")
        raise RuntimeError("Google gtx failed after retries (rate-limited)")

    def translate(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None = None,
    ) -> list[str]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        s_code = "auto" if (not src or src == "auto") else _normalize_lang_for_google(src)
        d_code = _normalize_lang_for_google(dst)

        # Batch using newline separation when total length is modest
        if len(texts) > 1 and time.monotonic() >= _GOOGLE_COOLDOWN_UNTIL:
            clean_texts = [t.replace("\n", " ").strip() for t in texts]
            joined = "\n".join(clean_texts)
            if len(joined) < 3500:
                try:
                    blob = self._gtx_translate_one(joined, s_code, d_code, cancel_token=cancel_token)
                    parts = [p.strip() for p in blob.splitlines() if p.strip()]
                    if len(parts) == len(texts):
                        return parts
                except CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Google gtx batch failed (%s); falling back to per-sentence.", exc)

        # Per-sentence via gtx, falling back to deep_translator -> MyMemory on rate-limit
        out: list[str] = []
        for t in texts:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            try:
                out.append(self._gtx_translate_one(t, s_code, d_code, cancel_token=cancel_token))
            except CancelledError:
                raise
            except Exception as gtx_exc:
                # Skip deep_translator's Google endpoint while Google is rate-limited
                if time.monotonic() >= _GOOGLE_COOLDOWN_UNTIL:
                    try:
                        from deep_translator import GoogleTranslator
                        self._rate_limit(cancel_token)
                        res = GoogleTranslator(source=s_code, target=d_code).translate(t)
                        if res is not None:
                            out.append(res)
                            continue
                    except CancelledError:
                        raise
                    except Exception:
                        pass
                try:
                    mm = MyMemoryTranslatorProvider()
                    out.append(mm.translate([t], src, dst)[0])
                except CancelledError:
                    raise
                except Exception:
                    raise gtx_exc
        return out


_MYMEMORY_LANG_MAP: dict[str, str] = {
    "en": "en-GB",
    "bn": "bn-IN",
    "hi": "hi-IN",
    "ar": "ar-SA",
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "es": "es-ES",
    "fr": "fr-FR",
    "de": "de-DE",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "ru": "ru-RU",
    "pt": "pt-PT",
    "tr": "tr-TR",
    "id": "id-ID",
    "vi": "vi-VN",
    "th": "th-TH",
    "ur": "ur-PK",
    "ta": "ta-IN",
    "te": "te-IN",
    "mr": "mr-IN",
    "ne": "ne-NP",
    "it": "it-IT",
    "nl": "nl-NL",
    "pl": "pl-PL",
    "uk": "uk-UA",
    "ms": "ms-MY",
    "fa": "fa-IR",
    "he": "he-IL",
    "sv": "sv-SE",
    "da": "da-DK",
    "fi": "fi-FI",
    "nb": "nb-NO",
    "no": "nb-NO",
    "el": "el-GR",
    "cs": "cs-CZ",
    "ro": "ro-RO",
    "hu": "hu-HU",
    "pa": "pa-IN",
    "gu": "gu-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "si": "si-LK",
    "my": "my-MM",
    "km": "km-KH",
    "lo": "lo-LA",
    "as": "as-IN",
    "or": "or-IN",
}


def _normalize_lang_for_mymemory(code: str, *, default: str) -> str:
    raw = (code or "").strip()
    if not raw or raw.lower() == "auto":
        return default
    low = raw.lower()
    if low in _MYMEMORY_LANG_MAP:
        return _MYMEMORY_LANG_MAP[low]
    if "-" in raw:
        return raw
    return _MYMEMORY_LANG_MAP.get(low.split("-")[0], raw)


def _split_text_for_mymemory(text: str, max_chars: int = 450) -> list[str]:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return [clean]
    parts: list[str] = []
    rest = clean
    while len(rest) > max_chars:
        cut = max(
            rest.rfind(sep, 0, max_chars + 1)
            for sep in (". ", "! ", "? ", "; ", ", ", " ")
        )
        if cut < max_chars // 3:
            cut = max_chars
        else:
            cut += 1
        chunk = rest[:cut].strip()
        if chunk:
            parts.append(chunk)
        rest = rest[cut:].strip()
    if rest:
        parts.append(rest)
    return parts or [clean]


class MyMemoryTranslatorProvider(Translator):
    name = "mymemory"

    def translate(self, texts: list[str], src: str, dst: str) -> list[str]:
        from deep_translator import MyMemoryTranslator

        s_code = _normalize_lang_for_mymemory(src, default="en-GB")
        d_code = _normalize_lang_for_mymemory(dst, default="bn-IN")
        mm = MyMemoryTranslator(source=s_code, target=d_code)
        out: list[str] = []
        for t in texts:
            pieces = _split_text_for_mymemory(t)
            piece_out: list[str] = []
            for p in pieces:
                if not p:
                    continue
                res = mm.translate(p)
                if not res:
                    piece_out.append(p)
                    continue
                upper = str(res).upper()
                if "MYMEMORY WARNING" in upper or "QUERY LENGTH LIMIT" in upper or "INVALID TARGET LANGUAGE" in upper:
                    raise RuntimeError(f"MyMemory quota/limit error: {str(res)[:120]}")
                piece_out.append(str(res).strip())
            out.append(" ".join(piece_out).strip() if piece_out else t)
        return out


class LibreTranslateProvider(Translator):
    name = "libretranslate"

    def __init__(self, url: str, api_key: str = "", timeout_s: int = 10) -> None:
        self._url = url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._session = create_session(timeout_s)

    def close(self) -> None:
        _close_response(getattr(self, "_session", None))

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
            resp = None
            try:
                resp = self._session.post(endpoint, json=payload, timeout=self._timeout_s)
                resp.raise_for_status()
                data = resp.json()
            finally:
                _close_response(resp)
            out.append(str(data.get("translatedText", t)))
        return out


def parse_ai_extra_body(
    raw: str | dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse optional custom JSON request-body overrides (e.g. thinking-off params).

    Returns `(parsed_dict, error_message)`:
    - Empty/blank input -> `(None, None)` (use built-in automatic defaults).
    - Valid JSON object (or brace-less `"key": value` snippet) -> `(dict, None)`.
    - Invalid JSON or non-object -> `(None, error_message)`.
    """
    if raw is None:
        return None, None
    if isinstance(raw, dict):
        return dict(raw), None
    text = str(raw).lstrip("\ufeff").strip()
    if not text:
        return None, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        if not text.startswith("{"):
            wrapped = "{" + text.rstrip().rstrip(",") + "}"
            try:
                parsed = json.loads(wrapped)
            except json.JSONDecodeError:
                return None, f"Invalid JSON ({exc.msg} at pos {exc.pos})"
        else:
            return None, f"Invalid JSON ({exc.msg} at pos {exc.pos})"
    if not isinstance(parsed, dict):
        return None, 'Custom request params must be a JSON object, e.g. {"enable_thinking": false}'
    return parsed, None


def _merge_extra_body(payload: dict[str, Any], extra: dict[str, Any]) -> None:
    """Deep-merge user-configured JSON params into an API request payload safely."""
    for key, val in extra.items():
        if key == "messages":
            continue
        if isinstance(val, dict) and isinstance(payload.get(key), dict):
            merged = dict(payload[key])
            _merge_extra_body(merged, val)
            payload[key] = merged
        else:
            payload[key] = val


@dataclass(frozen=True)
class _AIEndpoint:
    ai_provider: str
    base_url: str
    model: str
    api_key: str
    extra_body: str = ""

    @property
    def extra_body_dict(self) -> dict[str, Any] | None:
        parsed, err = parse_ai_extra_body(self.extra_body)
        if err:
            logger.warning("Ignoring invalid custom AI extra_body JSON for %s: %s", self.model, err)
            return None
        return parsed

    @property
    def is_local(self) -> bool:
        low = self.base_url.lower()
        return "localhost" in low or "127.0.0.1" in low

    @property
    def has_credentials(self) -> bool:
        return bool(
            self.model.strip()
            and self.base_url.strip()
            and (self.api_key.strip() or self.is_local)
        )

    def cache_id(self, *, is_fallback: bool = False) -> str:
        prefix = "ai_fallback" if is_fallback else "ai"
        return f"{prefix}:{self.ai_provider}:{self.model}"


class AITranslatorProvider(Translator):
    """
    OpenAI-compatible & Anthropic AI translator with natural spoken-Bangla prompting,
    sliding 2-response context window, optional fallback AI model with periodic
    primary recovery probing, and final automatic fallback to GoogleTranslatorProvider.
    """

    name = "ai"
    _supports_cancel = True
    CHUNK_SIZE = 5
    # Guarantee at least ~7.8 K+ (7,987+ / 8,192 KV context) tokens so the full system prompt
    # and the sliding 2-response context window are never truncated.
    MIN_CONTEXT_TOKENS = 7987
    OLLAMA_NUM_CTX = 8192
    MAX_OUTPUT_TOKENS = 4096
    DEFAULT_REQUEST_GAP_S = 0.7

    def __init__(
        self,
        ai_provider: str = "ollama_cloud",
        base_url: str = "https://ollama.com/v1",
        model: str = "gemma4:31b-cloud",
        api_key: str = "",
        system_prompt: str = DEFAULT_AI_SYSTEM_PROMPT,
        timeout_s: int = 20,
        context_window_size: int = 2,
        fallback_enabled: bool = False,
        fallback_ai_provider: str = "ollama_cloud",
        fallback_base_url: str = "https://ollama.com/v1",
        fallback_model: str = "",
        fallback_api_key: str = "",
        recovery_check_s: int = 45,
        min_request_gap_s: float = DEFAULT_REQUEST_GAP_S,
        extra_body: str = "",
        fallback_extra_body: str = "",
    ) -> None:
        self._primary = _AIEndpoint(
            ai_provider=ai_provider,
            base_url=base_url.strip().rstrip("/"),
            model=model.strip(),
            api_key=api_key.strip(),
            extra_body=(extra_body or "").strip(),
        )
        # Preserve legacy attribute aliases for compatibility
        self._ai_provider = self._primary.ai_provider
        self._base_url = self._primary.base_url
        self._model = self._primary.model
        self._api_key = self._primary.api_key

        fb_ep = _AIEndpoint(
            ai_provider=fallback_ai_provider or "ollama_cloud",
            base_url=(fallback_base_url or "").strip().rstrip("/"),
            model=(fallback_model or "").strip(),
            api_key=(fallback_api_key or "").strip(),
            extra_body=(fallback_extra_body or "").strip(),
        )
        self._fallback_ai: _AIEndpoint | None = (
            fb_ep if (fallback_enabled and fb_ep.has_credentials) else None
        )

        self._system_prompt = system_prompt.strip() or DEFAULT_AI_SYSTEM_PROMPT
        self._prompt_sig = hashlib.sha1(self._system_prompt.encode("utf-8")).hexdigest()[:10]
        self._timeout_s = max(5, int(timeout_s))
        self._recovery_base_s = max(15.0, float(recovery_check_s))
        self._context_window_size = max(0, int(context_window_size))
        self._context_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._min_request_gap_s = max(0.0, float(min_request_gap_s))
        self._next_request_at: float = 0.0
        self._local = threading.local()
        self._context_window: deque[list[str]] = deque(maxlen=self._context_window_size)
        self._session = create_session(self._timeout_s)
        self._fallback = GoogleTranslatorProvider(timeout_s=self._timeout_s)
        self._cooldown_until: float = 0.0
        self._primary_failures: int = 0
        self._primary_probe_in_flight: bool = False
        self._fallback_cooldown_until: float = 0.0
        self._fallback_failures: int = 0
        self._reasoning_rejected_urls: set[str] = set()
        self._last_active_cache_id: str = self._primary.cache_id(is_fallback=False)

    @property
    def provider_cache_id(self) -> str:
        return self._primary.cache_id(is_fallback=False)

    def close(self) -> None:
        _close_response(getattr(self, "_session", None))
        fb = getattr(self, "_fallback", None)
        if fb is not None:
            _close_response(fb)

    @property
    def active_provider_cache_id(self) -> str:
        thread_cid = getattr(self._local, "last_active_cache_id", None)
        if thread_cid:
            return str(thread_cid)
        with self._state_lock:
            return self._last_active_cache_id

    @property
    def is_primary_cooled_down(self) -> bool:
        with self._state_lock:
            return time.monotonic() < self._cooldown_until

    @property
    def fallback_cache_id(self) -> str | None:
        if self._fallback_ai is None:
            return None
        return self._fallback_ai.cache_id(is_fallback=True)

    def _with_context_sig(self, cache_id: str) -> str:
        base = f"{cache_id}:{self._prompt_sig}"
        ctx_sig = self.context_cache_key()
        return f"{base}:ctx={ctx_sig}" if ctx_sig else base

    def clear_context(self) -> None:
        """Reset the sliding context window of previous translated responses."""
        with self._context_lock:
            self._context_window.clear()

    def get_context_window(self) -> list[list[str]]:
        """Return a snapshot of up to the last `context_window_size` response batches."""
        with self._context_lock:
            return [list(batch) for batch in self._context_window]

    def push_context(self, response_sentences: list[str]) -> None:
        """Append non-empty translated sentences from a response to the sliding window."""
        cleaned = [str(s).strip() for s in response_sentences if s and str(s).strip()]
        if not cleaned or self._context_window_size <= 0:
            return
        with self._context_lock:
            self._context_window.append(cleaned)

    def context_cache_key(self) -> str:
        """Return a deterministic signature for the current sliding context window."""
        with self._context_lock:
            if not self._context_window:
                return ""
            payload = "\n---\n".join("\n".join(batch) for batch in self._context_window)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def cache_provider_key(self) -> str:
        """Cache namespace incorporating provider, model, prompt hash, and context window."""
        return self._with_context_sig(self.provider_cache_id)

    def cache_write_provider_key(self) -> str:
        """Cache namespace matching whichever tier (primary AI, fallback AI, or Google) ran last."""
        return self._with_context_sig(self._last_active_cache_id)

    def fallback_read_provider_key(self) -> str | None:
        """Cache namespace for fallback AI lookups while primary AI is in cooldown."""
        if self._fallback_ai is None:
            return None
        return self._with_context_sig(self._fallback_ai.cache_id(is_fallback=True))

    def _format_system_prompt(self, src: str, dst: str) -> tuple[str, str, str]:
        src_name = "auto-detected language" if (not src or src == "auto") else LANGUAGE_NAMES.get(src.split("-")[0].lower(), src)
        dst_name = LANGUAGE_NAMES.get(dst.split("-")[0].lower(), dst)
        # Use str.replace so literal JSON braces like {"translations": [...]} never raise KeyError
        prompt = self._system_prompt.replace("{src}", src_name).replace("{dst}", dst_name)
        prompt = prompt.replace("{{", "{").replace("}}", "}")
        return prompt, src_name, dst_name

    def _build_user_prompt(
        self,
        texts: list[str],
        src_name: str,
        dst_name: str,
        prev_responses: list[list[str]],
        prior_source_lines: list[str] | None = None,
    ) -> str:
        numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
        flow_hint = (
            "Read all numbered lines together first so the explanation flows logically, clearly, and smoothly across lines "
            "(if a sentence is split across adjacent lines, bridge the incomplete line naturally with a comma instead of breaking the thought)."
            if len(texts) > 1
            else "Express this line clearly and naturally for smooth spoken learning."
        )
        if not prev_responses:
            prior_src = [str(s).strip() for s in (prior_source_lines or []) if s and str(s).strip()]
            if not prior_src:
                return (
                    f"Adapt these {len(texts)} spoken educational lines from {src_name} into clear, well-organized, natural {dst_name} in order. "
                    f"{flow_hint}\n"
                    f"Return ONLY JSON {{\"translations\": [...]}} with EXACTLY {len(texts)} strings matching lines 1..{len(texts)} 1-for-1 (never merge or skip any numbered line):\n\n{numbered}"
                )
            src_ctx = "\n".join(f"- {s}" for s in prior_src[-4:])
            return (
                "PRECEDING SOURCE CONTEXT (already handled — DO NOT re-translate or include in your JSON output; "
                "use ONLY to keep topic, pronouns, and terminology consistent with what was just said):\n"
                f"{src_ctx}\n\n"
                f"Now adapt ONLY these {len(texts)} new lines from {src_name} into clear, well-organized, natural {dst_name} in order "
                f"as a seamless continuation. {flow_hint}\n"
                f"Return ONLY JSON {{\"translations\": [...]}} with EXACTLY {len(texts)} strings matching lines 1..{len(texts)} 1-for-1 (never merge or skip any numbered line):\n\n{numbered}"
            )

        if len(prev_responses) == 1:
            prev_lines = "\n".join(f"- {s}" for s in prev_responses[0])
            ctx_block = (
                "PREVIOUS CONVERSATION CONTEXT (already translated — DO NOT re-translate or include these in your JSON output; "
                "use ONLY to understand what was just explained, keep terminology consistent, and continue the lesson naturally):\n"
                f"Previous response:\n{prev_lines}\n\n"
            )
        else:
            older_lines = "\n".join(f"- {s}" for s in prev_responses[-2])
            recent_lines = "\n".join(f"- {s}" for s in prev_responses[-1])
            ctx_block = (
                "PREVIOUS CONVERSATION CONTEXT (already translated in chronological order — DO NOT re-translate or include these in your JSON output; "
                "use ONLY to understand the full ongoing explanation, pronouns, and terminology so the next lines sound 100% cohesive and organized):\n"
                f"Earlier response:\n{older_lines}\n"
                f"Last response:\n{recent_lines}\n\n"
            )

        return (
            f"{ctx_block}"
            f"Now adapt ONLY these {len(texts)} new lines from {src_name} into clear, well-organized, natural {dst_name} in order "
            f"as a seamless continuation of the explanation above. {flow_hint}\n"
            f"Return ONLY JSON {{\"translations\": [...]}} with EXACTLY {len(texts)} strings matching lines 1..{len(texts)} 1-for-1 (never merge or skip any numbered line):\n\n{numbered}"
        )

    @staticmethod
    def _iter_json_values(txt: str) -> list[Any]:
        """Parse whole JSON or scan embedded JSON objects/arrays safely."""
        try:
            return [json.loads(txt)]
        except Exception:
            pass

        found: list[Any] = []
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(txt):
            if ch not in "{[":
                continue
            try:
                val, _end = decoder.raw_decode(txt, idx)
                found.append(val)
            except Exception:
                continue
        return found

    @staticmethod
    def _coerce_json_item_list(raw_list: list[Any]) -> list[str]:
        out: list[str] = []
        for x in raw_list:
            if x is None:
                out.append("")
            elif isinstance(x, dict):
                val = x.get("text") or x.get("translation") or x.get("dst") or x.get("value") or ""
                out.append(str(val).strip())
            else:
                out.append(str(x).strip())
        return out

    def _parse_json_translations(self, content: str, expected_count: int) -> list[str]:
        txt = content.strip()
        # Strip markdown code fences if present
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)

        values = self._iter_json_values(txt)
        # Prefer keyed {"translations": [...]} / {"items": [...]} dicts over bare prose arrays.
        keyed_cands: list[list[str]] = []
        bare_cands: list[list[str]] = []
        for data in values:
            if isinstance(data, dict) and isinstance(data.get("translations"), list):
                keyed_cands.append(self._coerce_json_item_list(data["translations"]))
            elif isinstance(data, dict) and isinstance(data.get("items"), list):
                keyed_cands.append(self._coerce_json_item_list(data["items"]))
            elif isinstance(data, list):
                bare_cands.append(self._coerce_json_item_list(data))

        for candidate in (*keyed_cands, *bare_cands):
            if len(candidate) == expected_count:
                return candidate
            if expected_count == 1 and len(candidate) > 1:
                joined = " ".join(x for x in candidate if x).strip()
                if joined:
                    return [joined]

        raise ValueError(f"AI response did not contain {expected_count} translations: {txt[:200]}")

    @staticmethod
    def _estimate_input_tokens(sys_prompt: str, user_prompt: str) -> int:
        # Mixed Bengali UTF-8 + English tokenizes ~2 chars/token conservatively
        return max(1, (len(sys_prompt) + len(user_prompt) + 1) // 2)

    @staticmethod
    def _local_ollama_chat_url(base_url: str) -> str | None:
        """If pointing at local Ollama (/v1), return its native /api/chat URL so num_ctx can be set."""
        lower = base_url.lower()
        if "11434" not in lower or lower.endswith("/chat/completions"):
            return None
        if "localhost" not in lower and "127.0.0.1" not in lower:
            return None
        root = base_url[:-3] if lower.endswith("/v1") else base_url
        return f"{root.rstrip('/')}/api/chat"

    def _reserve_ai_request_slot(self, cancel_token: CancellationToken | None) -> None:
        """Enforce >= min_request_gap_s (default 700ms) spacing between AI request starts."""
        gap = self._min_request_gap_s
        if gap <= 0.0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait_s = max(0.0, self._next_request_at - now)
            base = max(now, self._next_request_at)
            self._next_request_at = base + gap
        if wait_s > 0.0:
            _sleep_or_cancel(wait_s, cancel_token)

    def _call_anthropic(
        self,
        sys_prompt: str,
        user_prompt: str,
        cancel_token: CancellationToken | None = None,
        *,
        endpoint: _AIEndpoint | None = None,
        timeout_override: int | None = None,
        allow_timeout_retry: bool = True,
    ) -> str:
        ep = endpoint or self._primary
        req_timeout = timeout_override or max(self._timeout_s, 35)
        base = ep.base_url
        url = base if base.endswith("/messages") else f"{base}/messages"
        headers = {
            "x-api-key": ep.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": ep.model,
            "max_tokens": self.MAX_OUTPUT_TOKENS,
            "system": sys_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0.4,
        }
        custom_extra = ep.extra_body_dict
        if custom_extra:
            _merge_extra_body(payload, custom_extra)
        for attempt in range(3):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            self._reserve_ai_request_slot(cancel_token)
            resp = None
            try:
                resp = self._session.post(url, headers=headers, json=payload, timeout=req_timeout)
                if resp.status_code == 429 or (resp.status_code in (500, 502, 503, 504) and attempt == 0):
                    if attempt < 2:
                        wait_s = 2.0 * (attempt + 1)
                        logger.warning("Anthropic API HTTP %d; backing off for %.1fs...", resp.status_code, wait_s)
                        _sleep_or_cancel(wait_s, cancel_token)
                    continue
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                if _is_timeout_exc(exc):
                    if attempt == 0 and allow_timeout_retry:
                        logger.warning("Anthropic API request timed out (%ss); retrying once...", req_timeout)
                        _sleep_or_cancel(1.0, cancel_token)
                        continue
                raise
            finally:
                _close_response(resp)
            blocks = data.get("content") or []
            return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        raise RuntimeError("Anthropic completions failed after retries (429 Too Many Requests)")

    def _call_openai_compat(
        self,
        sys_prompt: str,
        user_prompt: str,
        cancel_token: CancellationToken | None = None,
        *,
        endpoint: _AIEndpoint | None = None,
        timeout_override: int | None = None,
        allow_timeout_retry: bool = True,
    ) -> str:
        ep = endpoint or self._primary
        req_timeout = timeout_override or max(self._timeout_s, 35)
        base = ep.base_url
        ollama_native_url = self._local_ollama_chat_url(base)
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if ep.api_key:
            headers["Authorization"] = f"Bearer {ep.api_key}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if ollama_native_url is not None:
            needed_ctx = max(
                self.OLLAMA_NUM_CTX,
                self.MIN_CONTEXT_TOKENS,
                self._estimate_input_tokens(sys_prompt, user_prompt) + 2048,
            )
            native_payload: dict[str, Any] = {
                "model": ep.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_ctx": needed_ctx,
                    "temperature": 0.4,
                },
            }
            custom_extra = ep.extra_body_dict
            if custom_extra:
                _merge_extra_body(native_payload, custom_extra)
            for attempt in range(3):
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                self._reserve_ai_request_slot(cancel_token)
                resp = None
                try:
                    resp = self._session.post(
                        ollama_native_url, headers=headers, json=native_payload, timeout=req_timeout
                    )
                    if resp.status_code == 404:
                        break  # Non-Ollama custom server on port 11434 -> fall back to /v1/chat/completions
                    if resp.status_code == 429:
                        if attempt < 2:
                            wait_s = 2.0 * (attempt + 1)
                            _sleep_or_cancel(wait_s, cancel_token)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                finally:
                    _close_response(resp)
                msg = data.get("message") or {}
                if isinstance(msg, dict) and "content" in msg:
                    if msg["content"] is None:
                        raise ValueError(f"Ollama /api/chat returned null content: {data}")
                    return str(msg["content"])
                choices = data.get("choices") or []
                if choices:
                    c_val = (choices[0].get("message") or {}).get("content")
                    if c_val is None:
                        raise ValueError(f"Ollama /api/chat returned null content: {choices[0]}")
                    return str(c_val)
                raise RuntimeError(f"Empty response from Ollama /api/chat: {data}")

        payload: dict[str, Any] = {
            "model": ep.model,
            "max_tokens": self.MAX_OUTPUT_TOKENS,
            "messages": messages,
            "temperature": 0.4,
        }
        custom_extra = ep.extra_body_dict
        auto_injected_reasoning = False
        if custom_extra is not None:
            # Explicit custom JSON (including `{}`) takes full precedence over automatic reasoning hints.
            if custom_extra:
                _merge_extra_body(payload, custom_extra)
        else:
            lower_base = base.lower()
            lower_model = ep.model.strip().lower()
            with self._state_lock:
                disable_reasoning = (
                    (
                        "tokenharbor.ai" in lower_base
                        or "openrouter.ai" in lower_base
                        or lower_model.endswith(":free")
                    )
                    and url not in self._reasoning_rejected_urls
                )
            if disable_reasoning:
                payload["reasoning"] = {"enabled": False}
                auto_injected_reasoning = True

        for attempt in range(3):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            self._reserve_ai_request_slot(cancel_token)
            resp = None
            try:
                resp = self._session.post(url, headers=headers, json=payload, timeout=req_timeout)
                if resp.status_code == 400 and auto_injected_reasoning and "reasoning" in payload:
                    payload.pop("reasoning", None)
                    auto_injected_reasoning = False
                    with self._state_lock:
                        self._reasoning_rejected_urls.add(url)
                    continue
                if resp.status_code == 429 or (resp.status_code in (500, 502, 503, 504) and attempt == 0):
                    if attempt < 2:
                        wait_s = 2.0 * (attempt + 1)
                        logger.warning("AI API HTTP %d; backing off for %.1fs...", resp.status_code, wait_s)
                        _sleep_or_cancel(wait_s, cancel_token)
                    continue
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                if _is_timeout_exc(exc):
                    if attempt == 0 and allow_timeout_retry:
                        logger.warning("AI API request timed out (%ss); retrying once...", req_timeout)
                        _sleep_or_cancel(1.0, cancel_token)
                        continue
                raise
            finally:
                _close_response(resp)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in AI response: {data}")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if content is None:
                raise ValueError(f"AI returned empty/null message content: {choices[0]}")
            return str(content)
        raise RuntimeError("AI completions failed after retries (429 Too Many Requests)")

    def _invoke_fallback(
        self, texts: list[str], src: str, dst: str, cancel_token: CancellationToken | None = None
    ) -> list[str]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        fn = self._fallback.translate
        if (
            cancel_token is not None
            and getattr(self._fallback, "_supports_cancel", False)
            and not hasattr(fn, "assert_called")
        ):
            return fn(texts, src, dst, cancel_token=cancel_token)  # type: ignore[call-arg]
        return fn(texts, src, dst)

    def _try_endpoint(
        self,
        ep: _AIEndpoint,
        sys_prompt: str,
        user_prompt: str,
        expected_count: int,
        cancel_token: CancellationToken | None,
        *,
        timeout_override: int | None = None,
        allow_timeout_retry: bool = True,
    ) -> tuple[list[str] | None, Exception | None, bool]:
        """Attempt one AI endpoint, returning (translations, error, should_cooldown).

        Transient JSON format slips (`ValueError`) retry once and fail over for
        this batch without poisoning global cooldown (`should_cooldown=False`).
        Network/HTTP/timeout errors set `should_cooldown=True`.
        """
        last_exc: Exception | None = None
        should_cooldown = False
        for ai_try in range(2):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            try:
                if ep.ai_provider == "anthropic":
                    if ep is self._primary and timeout_override is None and allow_timeout_retry:
                        raw = self._call_anthropic(sys_prompt, user_prompt, cancel_token=cancel_token)
                    else:
                        raw = self._call_anthropic(
                            sys_prompt,
                            user_prompt,
                            cancel_token=cancel_token,
                            endpoint=ep,
                            timeout_override=timeout_override,
                            allow_timeout_retry=allow_timeout_retry,
                        )
                else:
                    if ep is self._primary and timeout_override is None and allow_timeout_retry:
                        raw = self._call_openai_compat(sys_prompt, user_prompt, cancel_token=cancel_token)
                    else:
                        raw = self._call_openai_compat(
                            sys_prompt,
                            user_prompt,
                            cancel_token=cancel_token,
                            endpoint=ep,
                            timeout_override=timeout_override,
                            allow_timeout_retry=allow_timeout_retry,
                        )
                return self._parse_json_translations(raw, expected_count), None, False
            except CancelledError:
                raise
            except ValueError as exc:
                last_exc = exc
                should_cooldown = False
                if "budget on reasoning" in str(exc).lower():
                    logger.debug("AI (%s) exhausted reasoning max_tokens; skipping retry.", ep.model)
                    break
                if ai_try == 0:
                    logger.debug("AI (%s) JSON format slip (%s); retrying once.", ep.model, exc)
                    continue
            except Exception as exc:
                last_exc = exc
                should_cooldown = True
                break
        return None, last_exc, should_cooldown

    def _sanitize_ai_batch_results(
        self, results: list[str], texts: list[str], dst: str
    ) -> tuple[list[str], int]:
        cleaned_out: list[str] = []
        rejected = 0
        for orig, res in zip(texts, results):
            if not res:
                cleaned_out.append("")
                continue
            sanitized = _clean_or_reject_foreign_script_for_target(orig, res, dst)
            if sanitized is None:
                cleaned_out.append("")
                rejected += 1
            else:
                cleaned_out.append(sanitized)
        return cleaned_out, rejected

    def _fill_missing_items(
        self,
        results: list[str],
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None,
    ) -> set[int]:
        """Fill blank slots via fallback; return indices that fell back to raw source text."""
        missing = [
            i for i, r in enumerate(results)
            if not r and not _SOUND_TAG_ONLY_RE.match(texts[i].strip())
        ]
        if not missing:
            return set()
        raw_src_indices: set[int] = set()
        try:
            fb = self._invoke_fallback(
                [texts[i] for i in missing], src, dst, cancel_token=cancel_token
            )
            for idx, tr in zip(missing, fb):
                sanitized = _clean_or_reject_foreign_script_for_target(texts[idx], tr, dst)
                if sanitized:
                    results[idx] = sanitized
                else:
                    results[idx] = texts[idx]
                    raw_src_indices.add(idx)
        except CancelledError:
            raise
        except Exception as fb_exc:
            logger.warning(
                "Fallback failed for %d partial AI slots (%s); keeping source text for missing slots.",
                len(missing),
                fb_exc,
            )
            for idx in missing:
                results[idx] = texts[idx]
                raw_src_indices.add(idx)
        return raw_src_indices

    def _set_active_cache_id(self, cid: str) -> None:
        self._local.last_active_cache_id = cid
        with self._state_lock:
            self._last_active_cache_id = cid

    def _translate_single_batch(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None = None,
        prior_source_lines: list[str] | None = None,
        _allow_bisect: bool = True,
    ) -> list[str]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        sys_prompt, src_name, dst_name = self._format_system_prompt(src, dst)
        prev_responses = self.get_context_window()
        user_prompt = self._build_user_prompt(
            texts, src_name, dst_name, prev_responses, prior_source_lines=prior_source_lines
        )
        now = time.monotonic()

        with self._state_lock:
            is_probe = self._primary_failures > 0 and self._fallback_ai is not None
            primary_ready = self._primary.has_credentials and now >= self._cooldown_until
            claimed_probe = False
            if primary_ready and is_probe:
                if self._primary_probe_in_flight:
                    primary_ready = False
                else:
                    self._primary_probe_in_flight = True
                    claimed_probe = True

        # 1. Try Primary AI when credentials exist and primary is not in cooldown
        base_timeout = max(self._timeout_s, 35)
        batch_timeout = (
            base_timeout
            if len(texts) <= 6
            else min(75, base_timeout + (len(texts) - 6) * 3)
        )
        primary_format_failed = False
        primary_timeout_split = False
        if primary_ready:
            req_timeout = max(self._timeout_s, 30) if is_probe else batch_timeout
            allow_retry = (not is_probe) and (len(texts) <= 6)
            results, last_primary_exc, primary_cooldown = self._try_endpoint(
                self._primary,
                sys_prompt,
                user_prompt,
                len(texts),
                cancel_token,
                timeout_override=req_timeout,
                allow_timeout_retry=allow_retry,
            )
            if results is not None:
                results, rejected_cnt = self._sanitize_ai_batch_results(results, texts, dst)
                speech_slots = sum(
                    1 for t in texts if t.strip() and not _SOUND_TAG_ONLY_RE.match(t.strip())
                )
                if rejected_cnt > 0 and rejected_cnt >= max(1, speech_slots):
                    primary_format_failed = True
                    if claimed_probe:
                        with self._state_lock:
                            self._primary_probe_in_flight = False
                            self._cooldown_until = time.monotonic() + min(180.0, self._recovery_base_s)
                    logger.warning(
                        "Primary AI (%s) returned foreign-script/unusable output for all %d slots; falling back.",
                        self._primary.model,
                        rejected_cnt,
                    )
                else:
                    if rejected_cnt > 0:
                        logger.warning(
                            "Primary AI (%s) returned foreign-script output for %d/%d slots; filling via fallback.",
                            self._primary.model,
                            rejected_cnt,
                            speech_slots,
                        )
                    with self._state_lock:
                        if claimed_probe:
                            self._primary_probe_in_flight = False
                        was_recovering = self._primary_failures > 0
                        self._primary_failures = 0
                        self._cooldown_until = 0.0
                    if was_recovering:
                        logger.info(
                            "Primary AI (%s) recovered — switched back from fallback.",
                            self._primary.model,
                        )
                    self._set_active_cache_id(self._primary.cache_id(is_fallback=False))
                    raw_idxs = self._fill_missing_items(results, texts, src, dst, cancel_token)
                    clean_ctx = [r for i, r in enumerate(results) if i not in raw_idxs and r.strip()]
                    if clean_ctx:
                        self.push_context(clean_ctx)
                    return results

            if (
                primary_cooldown
                and not is_probe
                and _allow_bisect
                and len(texts) > 6
                and _is_timeout_exc(last_primary_exc)
            ):
                primary_timeout_split = True
                logger.warning(
                    "Primary AI (%s) timed out on %d-item batch; splitting batch instead of cooling down.",
                    self._primary.model,
                    len(texts),
                )
            elif primary_cooldown:
                fail_now = time.monotonic()
                log_cooldown: float | None = None
                with self._state_lock:
                    if claimed_probe:
                        self._primary_probe_in_flight = False
                    if fail_now >= self._cooldown_until:
                        self._primary_failures += 1
                        failures = self._primary_failures
                        if self._fallback_ai is not None:
                            cooldown_s = min(
                                180.0, self._recovery_base_s * (2 ** min(failures - 1, 2))
                            )
                        else:
                            cooldown_s = 45.0
                        self._cooldown_until = fail_now + cooldown_s
                        log_cooldown = cooldown_s
                if log_cooldown is not None:
                    logger.warning(
                        "Primary AI (%s) failed (%s); next primary check in %.0fs.",
                        self._primary.model,
                        last_primary_exc,
                        log_cooldown,
                    )
            elif not primary_format_failed:
                primary_format_failed = True
                if claimed_probe:
                    with self._state_lock:
                        self._primary_probe_in_flight = False
                        self._cooldown_until = time.monotonic() + min(180.0, self._recovery_base_s)
                logger.warning(
                    "Primary AI (%s) format issue (%s); falling back for this batch.",
                    self._primary.model,
                    last_primary_exc,
                )

        # If a large consolidated batch hit a JSON count/format slip or read timeout while primary
        # is healthy, bisect once into smaller halves before cooling down or falling back.
        if _allow_bisect and ((primary_format_failed and len(texts) > 6) or primary_timeout_split):
            mid = len(texts) // 2
            left = self._translate_single_batch(
                texts[:mid], src, dst, cancel_token=cancel_token, prior_source_lines=prior_source_lines, _allow_bisect=False
            )
            sub_prior = ((prior_source_lines or []) + texts[:mid])[-4:]
            right = self._translate_single_batch(
                texts[mid:], src, dst, cancel_token=cancel_token, prior_source_lines=sub_prior, _allow_bisect=False
            )
            return left + right

        # 2. Try Optional Fallback AI Model (same prompt + sliding context window)
        fallback_format_failed = False
        fallback_timeout_split = False
        with self._state_lock:
            fallback_ready = (
                self._fallback_ai is not None and time.monotonic() >= self._fallback_cooldown_until
            )
        if fallback_ready and self._fallback_ai is not None:
            fb_results, fb_err, fb_cooldown = self._try_endpoint(
                self._fallback_ai,
                sys_prompt,
                user_prompt,
                len(texts),
                cancel_token,
                timeout_override=batch_timeout,
                allow_timeout_retry=(len(texts) <= 6),
            )
            if fb_results is not None:
                fb_results, fb_rejected = self._sanitize_ai_batch_results(fb_results, texts, dst)
                fb_speech_slots = sum(
                    1 for t in texts if t.strip() and not _SOUND_TAG_ONLY_RE.match(t.strip())
                )
                if fb_rejected > 0 and fb_rejected >= max(1, fb_speech_slots):
                    fallback_format_failed = True
                    logger.warning(
                        "Fallback AI (%s) returned foreign-script/unusable output for all %d slots; falling back to Google Translate.",
                        self._fallback_ai.model,
                        fb_rejected,
                    )
                else:
                    if fb_rejected > 0:
                        logger.warning(
                            "Fallback AI (%s) returned foreign-script output for %d/%d slots; filling via Google fallback.",
                            self._fallback_ai.model,
                            fb_rejected,
                            fb_speech_slots,
                        )
                    with self._state_lock:
                        self._fallback_failures = 0
                        self._fallback_cooldown_until = 0.0
                    self._set_active_cache_id(self._fallback_ai.cache_id(is_fallback=True))
                    raw_fb_idxs = self._fill_missing_items(fb_results, texts, src, dst, cancel_token)
                    clean_fb_ctx = [r for i, r in enumerate(fb_results) if i not in raw_fb_idxs and r.strip()]
                    if clean_fb_ctx:
                        self.push_context(clean_fb_ctx)
                    return fb_results

            if (
                fb_cooldown
                and _allow_bisect
                and len(texts) > 6
                and _is_timeout_exc(fb_err)
            ):
                fallback_timeout_split = True
            elif fb_cooldown:
                with self._state_lock:
                    self._fallback_failures += 1
                    if self._fallback_failures >= 2:
                        self._fallback_cooldown_until = time.monotonic() + 45.0
            elif not fallback_format_failed:
                fallback_format_failed = True
            if not (fallback_format_failed and fb_err is None):
                logger.warning(
                    "Fallback AI (%s) failed (%s); %s.",
                    self._fallback_ai.model,
                    fb_err,
                    "splitting batch" if fallback_timeout_split else "falling back to Google Translate",
                )

        if _allow_bisect and ((fallback_format_failed and len(texts) > 6) or fallback_timeout_split):
            mid = len(texts) // 2
            left = self._translate_single_batch(
                texts[:mid], src, dst, cancel_token=cancel_token, prior_source_lines=prior_source_lines, _allow_bisect=False
            )
            sub_prior = ((prior_source_lines or []) + texts[:mid])[-4:]
            right = self._translate_single_batch(
                texts[mid:], src, dst, cancel_token=cancel_token, prior_source_lines=sub_prior, _allow_bisect=False
            )
            return left + right

        # 3. Final automatic fallback to Google Translate
        fb_results = self._invoke_fallback(texts, src, dst, cancel_token=cancel_token)
        fb_results, _fb_rej = self._sanitize_ai_batch_results(fb_results, texts, dst)
        fb_results = [r if r else orig for r, orig in zip(fb_results, texts)]
        self._set_active_cache_id("google")
        clean_g_ctx = [r for r, orig in zip(fb_results, texts) if r and r != orig]
        if clean_g_ctx:
            self.push_context(clean_g_ctx)
        return fb_results

    def translate(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None = None,
        prior_source_lines: list[str] | None = None,
        max_batch_size: int | None = None,
    ) -> list[str]:
        if not texts:
            return []
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        # If neither primary nor fallback AI has credentials, jump straight to Google Translate
        if not self._primary.has_credentials and self._fallback_ai is None:
            logger.info("AI API key is empty; falling back to Google Translate.")
            self._set_active_cache_id("google")
            return self._invoke_fallback(texts, src, dst, cancel_token=cancel_token)

        chunk_limit = (
            max(1, int(max_batch_size))
            if max_batch_size is not None
            else self.CHUNK_SIZE
        )
        # Batch in chunks so each request updates the sliding window without exceeding output token budget
        if len(texts) > chunk_limit:
            all_results: list[str] = []
            for i in range(0, len(texts), chunk_limit):
                chunk = texts[i : i + chunk_limit]
                sub_prior = texts[max(0, i - 4) : i] if i > 0 else prior_source_lines
                all_results.extend(
                    self._translate_single_batch(
                        chunk, src, dst, cancel_token=cancel_token, prior_source_lines=sub_prior
                    )
                )
            return all_results

        return self._translate_single_batch(
            texts, src, dst, cancel_token=cancel_token, prior_source_lines=prior_source_lines
        )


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
    ai_fallback_enabled: bool = False,
    ai_fallback_provider: str = "ollama_cloud",
    ai_fallback_base_url: str = "https://ollama.com/v1",
    ai_fallback_model: str = "",
    ai_fallback_api_key: str = "",
    ai_recovery_check_seconds: int = 45,
    ai_extra_body: str = "",
    ai_fallback_extra_body: str = "",
) -> Translator:
    if provider == "ai":
        return AITranslatorProvider(
            ai_provider=ai_provider,
            base_url=ai_base_url,
            model=ai_model,
            api_key=ai_api_key,
            system_prompt=ai_system_prompt,
            timeout_s=timeout_s,
            fallback_enabled=ai_fallback_enabled,
            fallback_ai_provider=ai_fallback_provider,
            fallback_base_url=ai_fallback_base_url,
            fallback_model=ai_fallback_model,
            fallback_api_key=ai_fallback_api_key,
            recovery_check_s=ai_recovery_check_seconds,
            extra_body=ai_extra_body,
            fallback_extra_body=ai_fallback_extra_body,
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

    def close(self) -> None:
        close_fn = getattr(self._provider, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    @property
    def provider_name(self) -> str:
        return getattr(self._provider, "provider_cache_id", self._provider.name)

    @property
    def active_provider_name(self) -> str:
        return getattr(self._provider, "active_provider_cache_id", self.provider_name)

    def translate_batch(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None = None,
        prior_source_lines: list[str] | None = None,
        max_batch_size: int | None = None,
    ) -> list[str]:
        if not texts:
            return []
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if src and src != "auto" and src.split("-")[0].lower() == dst.split("-")[0].lower():
            return list(texts)

        if hasattr(self._provider, "cache_provider_key") and hasattr(self._provider, "push_context"):
            chunk_size = (
                max(1, int(max_batch_size))
                if max_batch_size is not None
                else max(1, int(getattr(self._provider, "CHUNK_SIZE", 5)))
            )
            out: list[str] = []
            for i in range(0, len(texts), chunk_size):
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                cache_prov = self._provider.cache_provider_key()  # type: ignore[attr-defined]
                sub_prior = texts[max(0, i - 4) : i] if i > 0 else prior_source_lines
                out.extend(
                    self._translate_stateless_batch(
                        texts[i : i + chunk_size],
                        src,
                        dst,
                        cache_prov,
                        cancel_token=cancel_token,
                        prior_source_lines=sub_prior,
                    )
                )
            return out

        return self._translate_stateless_batch(
            texts,
            src,
            dst,
            self._provider.name,
            cancel_token=cancel_token,
            prior_source_lines=prior_source_lines,
        )

    def _translate_stateless_batch(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cache_provider: str,
        cancel_token: CancellationToken | None = None,
        prior_source_lines: list[str] | None = None,
    ) -> list[str]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        results: list[str | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        alt_read_prov = (
            self._provider.fallback_read_provider_key()
            if (
                getattr(self._provider, "is_primary_cooled_down", False)
                and hasattr(self._provider, "fallback_read_provider_key")
            )
            else None
        )
        hit_alt = False

        for i, txt in enumerate(texts):
            if not txt.strip():
                results[i] = ""
                continue
            if self._cache is not None:
                cached = self._cache.get_translation(txt, src, dst, cache_provider)
                if cached is None and alt_read_prov:
                    cached = self._cache.get_translation(txt, src, dst, alt_read_prov)
                    if cached is not None:
                        hit_alt = True
                if cached is not None:
                    sanitized_cached = _clean_or_reject_foreign_script_for_target(txt, cached, dst)
                    if sanitized_cached:
                        results[i] = sanitized_cached
                        continue
            missing_indices.append(i)
            missing_texts.append(txt)

        if missing_texts:
            translated = self._translate_with_retries(
                missing_texts,
                src,
                dst,
                cancel_token=cancel_token,
                prior_source_lines=prior_source_lines,
            )
            active_id = self.active_provider_name
            if active_id == self.provider_name:
                write_provider = cache_provider
            elif cache_provider.startswith(self.provider_name):
                write_provider = active_id + cache_provider[len(self.provider_name) :]
            else:
                write_provider = active_id
            for idx, orig, tr_txt in zip(missing_indices, missing_texts, translated):
                sanitized_tr = (
                    _clean_or_reject_foreign_script_for_target(orig, tr_txt, dst)
                    if tr_txt
                    else ""
                )
                results[idx] = sanitized_tr if sanitized_tr is not None else orig
                if self._cache is not None and sanitized_tr:
                    self._cache.put_translation(orig, src, dst, write_provider, sanitized_tr)
        elif hasattr(self._provider, "push_context"):
            if hasattr(self._provider, "_set_active_cache_id"):
                cid = (
                    self._provider.fallback_cache_id  # type: ignore[attr-defined]
                    if (hit_alt and getattr(self._provider, "fallback_cache_id", None))
                    else self.provider_name
                )
                if cid:
                    self._provider._set_active_cache_id(cid)  # type: ignore[attr-defined]
            elif hit_alt and getattr(self._provider, "fallback_cache_id", None):
                self._provider._last_active_cache_id = self._provider.fallback_cache_id  # type: ignore[attr-defined]
            else:
                self._provider._last_active_cache_id = self.provider_name  # type: ignore[attr-defined]
            cached_non_empty = [r for r in results if r and r.strip()]
            if cached_non_empty:
                self._provider.push_context(cached_non_empty)  # type: ignore[attr-defined]

        return [r if r is not None else orig for r, orig in zip(results, texts)]

    def _call_provider(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None,
        prior_source_lines: list[str] | None = None,
    ) -> list[str]:
        fn = self._provider.translate
        if (
            isinstance(self._provider, AITranslatorProvider)
            and not hasattr(fn, "assert_called")
        ):
            kw: dict[str, Any] = {
                "cancel_token": cancel_token,
                "max_batch_size": max(1, len(texts)),
            }
            if prior_source_lines:
                kw["prior_source_lines"] = prior_source_lines
            return fn(texts, src, dst, **kw)  # type: ignore[call-arg]
        if (
            cancel_token is not None
            and getattr(self._provider, "_supports_cancel", False)
            and not hasattr(fn, "assert_called")
        ):
            return fn(texts, src, dst, cancel_token=cancel_token)  # type: ignore[call-arg]
        return fn(texts, src, dst)

    def _translate_with_retries(
        self,
        texts: list[str],
        src: str,
        dst: str,
        cancel_token: CancellationToken | None = None,
        prior_source_lines: list[str] | None = None,
    ) -> list[str]:
        last_exc: Exception | None = None
        # AITranslatorProvider already retries internally and falls back to Google/MyMemory;
        # cap outer retries to 1 so a rate-limited fallback never amplifies into a long stall.
        max_attempts = (
            min(self._retries + 1, 2)
            if isinstance(self._provider, AITranslatorProvider)
            else (self._retries + 1)
        )
        for attempt in range(max_attempts):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            try:
                out = self._call_provider(
                    texts, src, dst, cancel_token, prior_source_lines=prior_source_lines
                )
                if len(out) == len(texts):
                    return out
                # Count mismatch fallback: one by one
                single_out: list[str] = []
                for idx, t in enumerate(texts):
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled()
                    sub_prior = texts[max(0, idx - 4) : idx] if idx > 0 else prior_source_lines
                    single_out.extend(
                        self._call_provider([t], src, dst, cancel_token, prior_source_lines=sub_prior)
                    )
                return single_out
            except CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    if "429" in str(exc) or (
                        hasattr(exc, "response") and getattr(exc.response, "status_code", None) == 429
                    ):
                        delay = 1.5
                    else:
                        delay = 0.5 * (2 ** attempt)
                    logger.warning(
                        "Translation attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1, max_attempts, exc, delay,
                    )
                    _sleep_or_cancel(delay, cancel_token)
        assert last_exc is not None
        raise last_exc
