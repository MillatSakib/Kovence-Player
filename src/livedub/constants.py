"""Application-wide constants, registries, and language/voice defaults."""

from __future__ import annotations

APP_NAME = "Kovence Player"
APP_ID = "kovence-player"
APP_VERSION = "1.0.0"

# Model registry: additional models (tiny/base/medium/tts) can be added here without UI changes.
MODEL_REGISTRY: dict[str, dict] = {
    "whisper-small": {
        "title": "Whisper small (multilingual ASR)",
        "repo": "Systran/faster-whisper-small",
        "approx_size_mb": 480,
        "format": "ctranslate2",
        "type": "asr",
    },
    "xtts-v2": {
        "title": "Coqui XTTS-v2 (offline TTS)",
        "repo": "coqui/XTTS-v2",
        "approx_size_mb": 1850,
        "format": "xtts",
        "type": "tts",
    },
}

# Languages natively supported by Coqui XTTS-v2 (Bangla 'bn' falls back to Edge TTS)
XTTS_SUPPORTED_LANGUAGES: frozenset[str] = frozenset({
    "en", "es", "fr", "de", "it", "pt", "pl", "tr",
    "ru", "nl", "cs", "ar", "zh", "ja", "hu", "ko", "hi",
})

# Supported target languages (Bangla first, per specification §10).
# Tuple: (iso_code, display_name, locale_prefixes)
SUPPORTED_LANGUAGES: list[tuple[str, str, tuple[str, ...]]] = [
    ("bn", "বাংলা (Bengali)", ("bn-BD", "bn-IN", "bn-")),
    ("en", "English", ("en-US", "en-GB", "en-AU", "en-IN", "en-")),
    ("hi", "हिन्दी (Hindi)", ("hi-IN", "hi-")),
    ("ur", "اردو (Urdu)", ("ur-PK", "ur-IN", "ur-")),
    ("ar", "العربية (Arabic)", ("ar-SA", "ar-EG", "ar-AE", "ar-")),
    ("es", "Español (Spanish)", ("es-ES", "es-MX", "es-US", "es-")),
    ("fr", "Français (French)", ("fr-FR", "fr-CA", "fr-")),
    ("de", "Deutsch (German)", ("de-DE", "de-AT", "de-")),
    ("pt", "Português (Portuguese)", ("pt-BR", "pt-PT", "pt-")),
    ("ru", "Русский (Russian)", ("ru-RU", "ru-")),
    ("tr", "Türkçe (Turkish)", ("tr-TR", "tr-")),
    ("ja", "日本語 (Japanese)", ("ja-JP", "ja-")),
    ("ko", "한국어 (Korean)", ("ko-KR", "ko-")),
    ("zh", "中文 (Chinese)", ("zh-CN", "zh-TW", "zh-HK", "zh-")),
    ("it", "Italiano (Italian)", ("it-IT", "it-")),
    ("nl", "Nederlands (Dutch)", ("nl-NL", "nl-BE", "nl-")),
    ("pl", "Polski (Polish)", ("pl-PL", "pl-")),
    ("sv", "Svenska (Swedish)", ("sv-SE", "sv-")),
    ("vi", "Tiếng Việt (Vietnamese)", ("vi-VN", "vi-")),
    ("th", "ไทย (Thai)", ("th-TH", "th-")),
    ("id", "Bahasa Indonesia", ("id-ID", "id-")),
    ("ms", "Bahasa Melayu", ("ms-MY", "ms-")),
    ("fa", "فارسی (Persian)", ("fa-IR", "fa-")),
    ("ta", "தமிழ் (Tamil)", ("ta-IN", "ta-")),
    ("te", "తెలుగు (Telugu)", ("te-IN", "te-")),
    ("mr", "मराठी (Marathi)", ("mr-IN", "mr-")),
    ("gu", "ગુજરાતી (Gujarati)", ("gu-IN", "gu-")),
]

LANGUAGE_NAMES: dict[str, str] = {code: name for code, name, _ in SUPPORTED_LANGUAGES}

# Offline fallback voices when edge_tts.list_voices() cannot be reached (§10).
# Each entry: (ShortName, FriendlyName, Locale, Gender)
FALLBACK_VOICES: dict[str, list[tuple[str, str, str, str]]] = {
    "bn": [
        ("bn-BD-NabanitaNeural", "Nabanita (Bangladesh)", "bn-BD", "Female"),
        ("bn-BD-PradeepNeural", "Pradeep (Bangladesh)", "bn-BD", "Male"),
        ("bn-IN-TanishaaNeural", "Tanishaa (India)", "bn-IN", "Female"),
        ("bn-IN-BashkarNeural", "Bashkar (India)", "bn-IN", "Male"),
    ],
    "en": [
        ("en-US-JennyNeural", "Jenny (US)", "en-US", "Female"),
        ("en-US-GuyNeural", "Guy (US)", "en-US", "Male"),
        ("en-GB-SoniaNeural", "Sonia (UK)", "en-GB", "Female"),
        ("en-GB-RyanNeural", "Ryan (UK)", "en-GB", "Male"),
    ],
    "hi": [
        ("hi-IN-SwaraNeural", "Swara (India)", "hi-IN", "Female"),
        ("hi-IN-MadhurNeural", "Madhur (India)", "hi-IN", "Male"),
    ],
    "ur": [
        ("ur-PK-UzmaNeural", "Uzma (Pakistan)", "ur-PK", "Female"),
        ("ur-PK-AsadNeural", "Asad (Pakistan)", "ur-PK", "Male"),
    ],
    "ar": [
        ("ar-SA-ZariyahNeural", "Zariyah (Saudi Arabia)", "ar-SA", "Female"),
        ("ar-SA-HamedNeural", "Hamed (Saudi Arabia)", "ar-SA", "Male"),
    ],
    "es": [
        ("es-ES-ElviraNeural", "Elvira (Spain)", "es-ES", "Female"),
        ("es-MX-DaliaNeural", "Dalia (Mexico)", "es-MX", "Female"),
    ],
    "fr": [
        ("fr-FR-DeniseNeural", "Denise (France)", "fr-FR", "Female"),
        ("fr-FR-HenriNeural", "Henri (France)", "fr-FR", "Male"),
    ],
    "de": [
        ("de-DE-KatjaNeural", "Katja (Germany)", "de-DE", "Female"),
        ("de-DE-ConradNeural", "Conrad (Germany)", "de-DE", "Male"),
    ],
    "pt": [
        ("pt-BR-FranciscaNeural", "Francisca (Brazil)", "pt-BR", "Female"),
        ("pt-PT-RaquelNeural", "Raquel (Portugal)", "pt-PT", "Female"),
    ],
    "ru": [
        ("ru-RU-SvetlanaNeural", "Svetlana (Russia)", "ru-RU", "Female"),
        ("ru-RU-DmitryNeural", "Dmitry (Russia)", "ru-RU", "Male"),
    ],
    "tr": [
        ("tr-TR-EmelNeural", "Emel (Turkey)", "tr-TR", "Female"),
        ("tr-TR-AhmetNeural", "Ahmet (Turkey)", "tr-TR", "Male"),
    ],
    "ja": [
        ("ja-JP-NanamiNeural", "Nanami (Japan)", "ja-JP", "Female"),
        ("ja-JP-KeitaNeural", "Keita (Japan)", "ja-JP", "Male"),
    ],
    "ko": [
        ("ko-KR-SunHiNeural", "SunHi (Korea)", "ko-KR", "Female"),
        ("ko-KR-InJoonNeural", "InJoon (Korea)", "ko-KR", "Male"),
    ],
    "zh": [
        ("zh-CN-XiaoxiaoNeural", "Xiaoxiao (China)", "zh-CN", "Female"),
        ("zh-CN-YunxiNeural", "Yunxi (China)", "zh-CN", "Male"),
    ],
}

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".ts", ".m2ts", ".3gp",
)
AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a", ".aac", ".wma",
)
PLAYLIST_EXTENSIONS: tuple[str, ...] = (".m3u", ".m3u8")
MEDIA_EXTENSIONS: tuple[str, ...] = VIDEO_EXTENSIONS + AUDIO_EXTENSIONS + PLAYLIST_EXTENSIONS
SUBTITLE_EXTENSIONS: tuple[str, ...] = (".srt", ".ass", ".ssa", ".vtt", ".sub")

ASPECT_RATIOS: list[tuple[str, str]] = [
    ("Auto", "-1"),
    ("16:9", "16:9"),
    ("4:3", "4:3"),
    ("21:9", "21:9"),
    ("1:1", "1:1"),
]

SPEED_PRESETS: list[float] = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]

# AI / OpenAI-compatible provider presets: (id, display_name, default_base_url, default_model)
AI_PROVIDER_PRESETS: list[tuple[str, str, str, str]] = [
    ("ollama_cloud", "Ollama Cloud", "https://ollama.com/v1", "gemma4:31b-cloud"),
    ("openai", "OpenAI", "https://api.openai.com/v1", "gpt-4o-mini"),
    ("anthropic", "Anthropic (Claude)", "https://api.anthropic.com/v1", "claude-3-5-haiku-latest"),
    ("groq", "Groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    ("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "google/gemini-2.0-flash-001"),
    ("deepseek", "DeepSeek", "https://api.deepseek.com/v1", "deepseek-chat"),
    ("together", "Together AI", "https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    ("google_ai_studio", "Google AI Studio", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    ("mistral", "Mistral AI", "https://api.mistral.ai/v1", "mistral-small-latest"),
    ("cloudflare", "Cloudflare Workers AI", "https://api.cloudflare.com/client/v4/accounts/ACCOUNT_ID/ai/v1", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
    ("vercel", "Vercel AI Gateway", "https://ai-gateway.vercel.sh/v1", "openai/gpt-4o-mini"),
    ("custom", "Custom OpenAI-Compatible", "http://localhost:11434/v1", "llama3.2"),
]

DEFAULT_AI_SYSTEM_PROMPT: str = (
    "You are an expert live-dubbing translator for a Computer Science & Engineering (CSE) student. "
    "Translate each numbered input line from {src} into natural, lively, expressive, spoken-style {dst} "
    "(rich conversational tone, never stiff or word-for-word literal).\n"
    "STRICT RULES:\n"
    "1. Write 100% of the output in {dst} script (NO Latin/English letters) so the TTS voice reads it smoothly.\n"
    "2. NEVER literally translate CSE, technical, programming, AI/ML, or contextual English terms, acronyms, "
    "or idioms into native words; instead, transliterate their exact English pronunciation into {dst} script "
    "(for example in Bengali: 'end to end' -> 'এন্ড টু এন্ড', 'AWS' -> 'এ ডাব্লিউ এস', 'MLflow' -> 'এম এল ফ্লো', "
    "'MLOps' -> 'এম এল অপস', 'Kubernetes' -> 'কুবারনেটিস', 'API' -> 'এ পি আই', 'Docker' -> 'ডকার', "
    "'backend' -> 'ব্যাকএন্ড', 'pipeline' -> 'পাইপলাইন', 'framework' -> 'ফ্রেমওয়ার্ক', 'database' -> 'ডেটাবেস').\n"
    "3. For natural TTS pronunciation in Bengali, ALWAYS include explicit trailing 'ো' (O-kar) on words "
    "pronounced with an O-sound (e.g., write 'চলো' instead of 'চল', 'বলো' instead of 'বল', 'করো' instead of 'কর', "
    "'দেখো' instead of 'দেখ', 'জানো' instead of 'জান').\n"
    "4. Keep the exact same number of output items in the exact same order (1-to-1 with input).\n"
    "5. Respond ONLY with valid JSON: {{\"translations\": [\"...\", \"...\"]}}."
)
