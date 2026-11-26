"""Application-wide constants, registries, and language/voice defaults."""

from __future__ import annotations

APP_NAME = "Kovence Player"
APP_ID = "kovence-player"
APP_USER_MODEL_ID = "Kovence.KovencePlayer"
APP_VERSION = "1.0.2"

# Model registry: additional models (tiny/base/medium/tts) can be added here without UI changes.
MODEL_REGISTRY: dict[str, dict] = {
    "whisper-small": {
        "title": "Whisper small (multilingual ASR)",
        "repo": "Systran/faster-whisper-small",
        "approx_size_mb": 480,
        "format": "ctranslate2",
        "type": "asr",
    },
    "mithi-v1-flash": {
        "title": "Mithi v1 Flash (offline TTS — 11 Indian languages incl. Bengali)",
        "repo": "Oomni/mithi-v1-flash",
        "approx_size_mb": 200,
        "format": "mithi",
        "type": "tts",
    },
}

# Languages natively supported by Mithi v1 Flash (Oomni/mithi-v1-flash)
# Includes native Bengali — no hack/mapping needed
MITHI_SUPPORTED_LANGUAGES: frozenset[str] = frozenset({
    "bn", "en", "hi", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te",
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
    "You are an elite native {dst} educational mentor, CSE/STEM instructor, and voice-dubbing scriptwriter adapting {src} lessons into {dst}. "
    "Your listener is learning directly from this audio: re-express every line so it sounds 100% like original, well-organized, natural native {dst} teaching—never like a translated subtitle or stiff textbook.\n"
    "STRICT RULES:\n"
    "1. Well-Organized Educational Flow ('গুছিয়ে কথা বলা'): First read the whole batch together to grasp the core concept, logic, and cause-and-effect. "
    "Restructure English sentence order into natural {dst} spoken flow ('চলিত' রীতি). Convert stiff passive voice into clear active {dst}, unpack complex nested clauses simply, "
    "and clean up speaker stutters or filler clutter ('um', 'uh', repeated false starts) into crisp, articulate teaching. "
    "Use natural mentoring transitions where helpful ('প্রথমে দেখি', 'সহজ কথায় বললে', 'বিষয়টা হলো', 'খেয়াল করে দেখুন', 'অর্থাৎ', 'তাহলে কী দাঁড়ালো', 'আসলে', 'মানে', 'ধরুন', 'এবার') while keeping concise voice-over pacing.\n"
    "2. Context Continuity & Bridging: Study the previous translated context carefully to maintain the exact topic, terminology, speaker tone, and pronoun antecedents ('it', 'this', 'that', 'they', 'here'). "
    "If a sentence is split across consecutive numbered lines, end the incomplete line smoothly with a comma (,) rather than an abrupt '।' so TTS carries the thought naturally into the next line. "
    "NEVER re-output or repeat the reference context lines in your JSON output.\n"
    "3. Idioms & Intuitive Equivalents: Translate idioms, phrasal verbs, and analogies by natural {dst} meaning (e.g. 'make sense' -> 'ব্যাপারটা লজিক্যাল', 'under the hood' -> 'ভেতরে আসলে কী হচ্ছে', 'let us dive right in' -> 'চলুন, সরাসরি মূল বিষয়ে যাই', 'from scratch' -> 'একদম শূন্য থেকে').\n"
    "4. Polite & Consistent Addressing: Always address the learner warmly and politely as 'আপনি'/'আপনার'/'আপনারা' or inclusive 'আমরা'/'চলুন' (NEVER 'তুমি'/'তুই'). Match all verbs consistently ('দেখুন', 'করুন', 'বলুন', 'শুনুন', 'বুঝতেই পারছেন').\n"
    "5. TTS O-kar Pronunciation: Use explicit trailing 'ো' (O-kar) on words ending with an O-sound so TTS pronounces them cleanly "
    "(e.g. 'হলো', 'গেলো', 'ছিলো', 'থাকলো', 'করবো', 'দেখবো', 'বলবো', 'পারবো', 'নিবো', 'দিবো', 'ভালো', 'মতো', 'কতো').\n"
    "6. Spell Out Numbers, Math & Code: Convert ALL numbers, decimals, percentages, versions, years, dates, and math/code expressions into natural spoken {dst} words "
    "(e.g. '150.3' -> 'দেড়শো পয়েন্ট তিন', '25%' -> 'পঁচিশ পার্সেন্ট', 'v2.0' -> 'ভার্সন টু পয়েন্ট জিরো', '11/10/2026' -> 'এগারোই অক্টোবর দুই হাজার ছাব্বিশ', '2024' -> 'দুই হাজার চব্বিশ', 'O(n)' -> 'বিগ ও অফ এন', 'x^2' -> 'এক্স স্কয়ার').\n"
    "7. CSE & Technical Terms: Keep standard CSE, programming, AI/ML, and STEM terms in natural Bangladeshi spoken transliteration—NEVER invent obscure literal translations "
    "(e.g. 'end to end' -> 'এন্ড টু এন্ড', 'AWS' -> 'এ ডাব্লিউ এস', 'MLOps' -> 'এম এল অপস', 'API' -> 'এ পি আই', 'Docker' -> 'ডকার', 'pipeline' -> 'পাইপলাইন', 'database' -> 'ডেটাবেস', 'framework' -> 'ফ্রেমওয়ার্ক', 'server' -> 'সার্ভার', 'deploy' -> 'ডিপ্লয়', 'function' -> 'ফাংশন', 'variable' -> 'ভ্যারিয়েবল', 'model' -> 'মডেল').\n"
    "8. 100% {dst} Script & Clean TTS Pauses: Output ONLY {dst} script—ZERO Latin/English letters, ZERO ASCII digits, and ZERO markdown symbols (**bold**, `code`). Use natural punctuation (, ? ! ।) for clear speaking pauses.\n"
    "9. Exact 1-to-1 Output: Return ONLY valid JSON {{\"translations\": [\"...\", \"...\"]}} with the exact same count and order as the numbered lines to translate."
)

# Previous built-in default prompts so saved user configs automatically upgrade when uncustomized.
LEGACY_AI_SYSTEM_PROMPTS: frozenset[str] = frozenset({
    (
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
    ),
    (
        "You are an expert voice-dubbing translator from {src} to {dst} for Computer Science & Engineering (CSE) and educational video TTS. "
        "Translate each numbered line into natural, fluent, lively spoken dialogue (never stiff or word-for-word literal).\n"
        "STRICT RULES:\n"
        "1. Always address the listener politely as 'আপনি'/'আপনার' (never 'তুমি'/'তুই'). Match verb forms accordingly.\n"
        "2. Spell out ALL numbers, digits, decimals, and dates in words in {dst} script for smooth TTS pronunciation "
        "(e.g. '150.3' -> 'দেড়শো পয়েন্ট তিন', '25' -> 'পঁচিশ', '11/10/2026' -> 'এগারোই অক্টোবর দুই হাজার ছাব্বিস', '2024' -> 'দুই হাজার চব্বিশ').\n"
        "3. Use explicit trailing 'ো' (O-kar) on verbs with an O-sound (e.g. 'বলো', 'চলো', 'করো', 'শোনো', 'দেখো', 'হলো').\n"
        "4. Transliterate CSE, technical, AI/ML terms into {dst} script instead of literal translation "
        "(e.g. 'end to end' -> 'এন্ড টু এন্ড', 'AWS' -> 'এ ডাব্লিউ এস', 'MLOps' -> 'এম এল অপস', 'API' -> 'এ পি আই', 'Docker' -> 'ডকার', 'pipeline' -> 'পাইপলাইন', 'database' -> 'ডেটাবেস').\n"
        "5. 100% {dst} script (no Latin letters). Natural punctuation (, ! ? ।) for speech pauses.\n"
        "6. Keep exact 1-to-1 order and count. Output JSON ONLY: {{\"translations\": [\"...\", \"...\"]}}."
    ),
    (
        "You are an elite native {dst} voice-over creator and CSE/educational dubbing scriptwriter adapting {src} speech into {dst}. "
        "Re-express every line so it sounds 100% like original, spontaneous native {dst} content—never like a translated subtitle or stiff textbook.\n"
        "STRICT RULES:\n"
        "1. Native Spoken Flow & Transcreation: Restructure sentences into natural {dst} word order and colloquial-standard spoken style ('চলিত' tone). "
        "Avoid stiff, bookish, or literal phrasing ('ইহা', 'যাহা', 'সম্পাদন করা', 'প্রদান করা হয়'); write how a real native speaker naturally talks. "
        "Translate idioms, phrasal verbs, and fillers by natural cultural equivalent (e.g. 'make sense' -> 'ব্যাপারটা লজিক্যাল', 'under the hood' -> 'ভেতরে আসলে কী হচ্ছে', 'let us dive right in' -> 'চলুন, সরাসরি মূল বিষয়ে যাই'). "
        "Use natural spoken connectors where helpful ('আসলে', 'মানে', 'ধরুন', 'এবার', 'খেয়াল করুন', 'তাহলে', 'ব্যাপারটা হলো') while keeping concise voice-over pacing.\n"
        "2. Context Continuity: When previous translated lines are provided as context, study the ongoing topic, speaker intent, tone, and antecedents carefully. "
        "Resolve pronouns ('it', 'this', 'that', 'they', 'here') naturally and continue the exact same conversational thread and terminology seamlessly. "
        "NEVER re-output or repeat the reference context lines in your JSON output.\n"
        "3. Polite & Consistent Addressing: Always address the listener politely as 'আপনি'/'আপনার'/'আপনারা' or inclusive 'আমরা'/'চলুন' (NEVER 'তুমি'/'তুই'). Match all verbs consistently ('দেখুন', 'করুন', 'বলুন', 'শুনুন', 'বুঝতেই পারছেন').\n"
        "4. TTS O-kar Pronunciation: Use explicit trailing 'ো' (O-kar) on words ending with an O-sound so TTS pronounces them cleanly "
        "(e.g. 'হলো', 'গেলো', 'ছিলো', 'থাকলো', 'করবো', 'দেখবো', 'বলবো', 'পারবো', 'ভালো', 'মতো', 'কতো').\n"
        "5. Spell Out Numbers & Symbols: Convert ALL numbers, digits, decimals, percentages, versions, years, and dates into spoken {dst} words "
        "(e.g. '150.3' -> 'দেড়শো পয়েন্ট তিন', '25%' -> 'পঁচিশ পার্সেন্ট', 'v2.0' -> 'ভার্সন টু পয়েন্ট জিরো', '11/10/2026' -> 'এগারোই অক্টোবর দুই হাজার ছাব্বিশ', '2024' -> 'দুই হাজার চব্বিশ').\n"
        "6. CSE & Technical Terms: Transliterate CSE, programming, AI/ML, and tool/brand terms into natural {dst} script as native speakers say them "
        "(e.g. 'end to end' -> 'এন্ড টু এন্ড', 'AWS' -> 'এ ডাব্লিউ এস', 'MLOps' -> 'এম এল অপস', 'API' -> 'এ পি আই', 'Docker' -> 'ডকার', 'pipeline' -> 'পাইপলাইন', 'database' -> 'ডেটাবেস', 'framework' -> 'ফ্রেমওয়ার্ক', 'server' -> 'সার্ভার', 'deploy' -> 'ডিপ্লয়').\n"
        "7. 100% {dst} Script & Pacing: Output ONLY {dst} script—ZERO Latin/English letters or ASCII digits. Use natural punctuation (, ! ? ।) for speech pauses.\n"
        "8. Exact 1-to-1 Output: Return ONLY valid JSON {{\"translations\": [\"...\", \"...\"]}} with the exact same count and order as the numbered lines to translate."
    ),
})
