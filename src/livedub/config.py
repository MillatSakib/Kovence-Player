"""Configuration dataclasses, validation/clamping, migration, and atomic persistence."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .constants import DEFAULT_AI_SYSTEM_PROMPT, LEGACY_AI_SYSTEM_PROMPTS
from .paths import AppPaths

logger = logging.getLogger(__name__)

CURRENT_SCHEMA_VERSION = 1

DEFAULT_SHORTCUTS: dict[str, str] = {
    "play_pause": "Space",
    "play_pause_alt": "K",
    "open_file": "Ctrl+O",
    "open_url": "Ctrl+U",
    "seek_back_short": "Left",
    "seek_fwd_short": "Right",
    "seek_back_tiny": "Shift+Left",
    "seek_fwd_tiny": "Shift+Right",
    "seek_back_long": "Ctrl+Left",
    "seek_fwd_long": "Ctrl+Right",
    "volume_up": "Up",
    "volume_down": "Down",
    "mute": "M",
    "fullscreen": "F",
    "toggle_playlist": "Ctrl+P",
    "always_on_top": "Ctrl+T",
    "next_track": "N",
    "prev_track": "P",
    "speed_down": "[",
    "speed_up": "]",
    "speed_reset": "Backspace",
    "frame_back": ",",
    "frame_fwd": ".",
    "screenshot": "S",
    "ab_loop": "L",
    "media_info": "I",
    "sub_track": "J",
    "sub_visible": "V",
    "audio_track": "Shift+A",
    "sub_delay_down": "Z",
    "sub_delay_up": "X",
    "audio_delay_down": "Ctrl+Z",
    "audio_delay_up": "Ctrl+X",
    "toggle_dub": "D",
    "replay_sentence": "R",
    "dub_offset_down": "Ctrl+[",
    "dub_offset_up": "Ctrl+]",
    "dub_settings": "Shift+D",
    "settings": "Ctrl+,",
    "quit": "Ctrl+Q",
}


def _clamp(val: float | int, lo: float | int, hi: float | int) -> float | int:
    return max(lo, min(hi, val))


def _as_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        if val.lower() in ("1", "true", "yes", "on"):
            return True
        if val.lower() in ("0", "false", "no", "off"):
            return False
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _is_finite_number(val: Any) -> bool:
    import math

    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def has_ai_endpoint_creds(base_url: str, model: str, api_key: str) -> bool:
    """Return True when an AI endpoint has a URL+model and either an API key or localhost target."""
    from urllib.parse import urlparse

    url = (base_url or "").strip()
    mdl = (model or "").strip()
    key = (api_key or "").strip()
    if not url or not mdl:
        return False
    if key:
        return True
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        host = ""
    return host in ("localhost", "127.0.0.1", "::1")


def _as_int(val: Any, default: int, lo: int, hi: int) -> int:
    import math

    if isinstance(val, bool):
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(_clamp(int(round(f)), lo, hi))
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(val: Any, default: float, lo: float, hi: float) -> float:
    import math

    if isinstance(val, bool):
        return default
    try:
        v = float(val)
        if not math.isfinite(v):
            return default
        return float(_clamp(v, lo, hi))
    except (TypeError, ValueError, OverflowError):
        return default


def _as_choice(val: Any, default: str, choices: tuple[str, ...]) -> str:
    if isinstance(val, str) and val in choices:
        return val
    return default


@dataclass
class DubConfig:
    enabled: bool = False
    target_language: str = "bn"
    source_language: str = "auto"
    buffer_seconds: int = 90
    startup_window_seconds: int = 20
    resume_lookahead_seconds: int = 8
    max_audio_speed: float = 1.40
    min_audio_speed: float = 0.95
    inter_sentence_gap_seconds: float = 0.22
    max_bridge_gap_seconds: float = 6.0
    overflow_strategy: str = "pause_video"
    sync_tolerance_seconds: float = 2.0
    max_drift_seconds: float = 5.0
    min_video_speed: float = 0.80
    max_video_speed: float = 1.50
    volume: int = 100
    original_volume_during_speech: int = 0
    original_volume_otherwise: int = 0
    audio_offset_ms: int = 0
    show_dub_captions: bool = True
    show_source_captions: bool = False
    skip_when_same_language: bool = True
    fallback_to_original_on_failure: bool = True
    continuous_processing: bool = True
    max_sentence_seconds: float = 12.0
    privacy_acknowledged: bool = False


@dataclass
class TTSConfig:
    engine: str = "edge"  # edge | mithi | auto (default is edge, mithi selectable if downloaded)
    voice: str = "bn-IN-BashkarNeural"  # Edge TTS voice
    voice_by_language: dict[str, str] = field(default_factory=dict)
    rate: str = "+0%"
    pitch: str = "+0Hz"
    volume: str = "+0%"
    show_all_voices: bool = False
    concurrency: int = 3
    mithi_voice: str = "charvi"  # Mithi v1 Flash voice: "charvi" (female) or "satvik" (male)


@dataclass
class ModelConfig:
    id: str = "whisper-small"
    dir: str = ""
    hf_endpoint: str = "https://huggingface.co"


@dataclass
class ASRConfig:
    device: str = "auto"
    compute_type: str = "auto"
    cpu_threads: int = 0
    beam_size: int = 1
    vad_filter: bool = True


@dataclass
class TranslateConfig:
    provider: str = "google"  # google | ai | mymemory | libretranslate
    timeout_s: int = 35
    retries: int = 3
    libretranslate_url: str = ""
    libretranslate_key: str = ""
    ai_provider: str = "ollama_cloud"
    ai_base_url: str = "https://ollama.com/v1"
    ai_model: str = "gemma4:31b-cloud"
    ai_api_key: str = ""
    ai_extra_body: str = ""  # Optional JSON object merged into primary AI request body (e.g. disable thinking)
    ai_system_prompt: str = DEFAULT_AI_SYSTEM_PROMPT
    ai_fallback_enabled: bool = False
    ai_fallback_provider: str = "ollama_cloud"
    ai_fallback_base_url: str = "https://ollama.com/v1"
    ai_fallback_model: str = ""
    ai_fallback_api_key: str = ""
    ai_fallback_extra_body: str = ""  # Optional JSON object merged into fallback AI request body
    ai_recovery_check_seconds: int = 45


@dataclass
class CacheConfig:
    dir: str = ""
    max_gb: float = 2.0


@dataclass
class UIConfig:
    language: str = "en"
    theme: str = "system"
    log_level: str = "INFO"


@dataclass
class PlayerConfig:
    volume: int = 80
    hwdec: str = "auto-safe"
    vo: str = ""
    resume_position: bool = True
    autoplay_next: bool = True
    repeat: str = "off"
    shuffle: bool = False
    seek_short: int = 5
    seek_long: int = 30
    controls_autohide_s: int = 2
    screenshot_dir: str = ""
    recent_max: int = 10
    audio_device: str = "auto"
    subtitle_size: int = 55
    subtitle_visible: bool = True


@dataclass
class WindowConfig:
    remember_geometry: bool = True
    geometry: str = ""
    state: str = ""
    screen_name: str = ""
    screen_serial: str = ""
    screen_model: str = ""
    screen_geometry: list[int] = field(default_factory=list)
    window_rect: list[int] = field(default_factory=list)
    maximized: bool = False
    playlist_visible: bool = False
    always_on_top: bool = False


@dataclass
class AppConfig:
    schema_version: int = CURRENT_SCHEMA_VERSION
    dub: DubConfig = field(default_factory=DubConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    translate: TranslateConfig = field(default_factory=TranslateConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    player: PlayerConfig = field(default_factory=PlayerConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    shortcuts: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SHORTCUTS))
    _extra: dict[str, Any] = field(default_factory=dict, repr=False)


def validate_and_clamp(cfg: AppConfig) -> AppConfig:
    """Validate and clamp every config value to its specification range."""
    d = cfg.dub
    d.enabled = _as_bool(d.enabled, False)
    if not isinstance(d.target_language, str) or not d.target_language.strip():
        d.target_language = "bn"
    if not isinstance(d.source_language, str) or not d.source_language.strip():
        d.source_language = "auto"
    d.buffer_seconds = _as_int(d.buffer_seconds, 90, 20, 300)
    d.startup_window_seconds = _as_int(d.startup_window_seconds, 20, 5, 60)
    d.resume_lookahead_seconds = _as_int(d.resume_lookahead_seconds, 8, 2, 60)
    d.max_audio_speed = round(_as_float(d.max_audio_speed, 1.40, 1.00, 2.00), 2)
    d.min_audio_speed = round(_as_float(d.min_audio_speed, 0.95, 0.50, 1.00), 2)
    if d.min_audio_speed > d.max_audio_speed:
        d.min_audio_speed = d.max_audio_speed
    d.inter_sentence_gap_seconds = round(_as_float(d.inter_sentence_gap_seconds, 0.22, 0.05, 0.80), 2)
    d.max_bridge_gap_seconds = round(_as_float(d.max_bridge_gap_seconds, 6.0, 0.0, 20.0), 1)
    d.overflow_strategy = _as_choice(
        d.overflow_strategy, "pause_video", ("pause_video", "slow_video", "none")
    )
    d.sync_tolerance_seconds = round(_as_float(d.sync_tolerance_seconds, 2.0, 0.5, 10.0), 2)
    d.max_drift_seconds = round(_as_float(d.max_drift_seconds, 5.0, 1.0, 15.0), 1)
    d.min_video_speed = round(_as_float(d.min_video_speed, 0.80, 0.25, 1.00), 2)
    d.max_video_speed = round(_as_float(d.max_video_speed, 1.50, 1.00, 2.50), 2)
    if d.min_video_speed > d.max_video_speed:
        d.min_video_speed = d.max_video_speed
    d.volume = _as_int(d.volume, 100, 0, 150)
    d.original_volume_during_speech = _as_int(d.original_volume_during_speech, 0, 0, 100)
    d.original_volume_otherwise = _as_int(d.original_volume_otherwise, 0, 0, 100)
    d.audio_offset_ms = _as_int(d.audio_offset_ms, 0, -2000, 2000)
    d.show_dub_captions = _as_bool(d.show_dub_captions, True)
    d.show_source_captions = _as_bool(d.show_source_captions, False)
    d.skip_when_same_language = _as_bool(d.skip_when_same_language, True)
    d.fallback_to_original_on_failure = _as_bool(d.fallback_to_original_on_failure, True)
    d.continuous_processing = _as_bool(d.continuous_processing, True)
    d.max_sentence_seconds = round(_as_float(d.max_sentence_seconds, 12.0, 4.0, 30.0), 1)
    d.privacy_acknowledged = _as_bool(d.privacy_acknowledged, False)

    t = cfg.tts
    t.engine = _as_choice(t.engine, "edge", ("edge", "mithi", "auto"))
    if not isinstance(t.voice, str) or not t.voice.strip():
        t.voice = "bn-IN-BashkarNeural"
    if not isinstance(t.voice_by_language, dict):
        t.voice_by_language = {}
    t.show_all_voices = _as_bool(t.show_all_voices, False)
    t.concurrency = _as_int(t.concurrency, 3, 1, 8)
    if not isinstance(t.mithi_voice, str) or t.mithi_voice not in ("charvi", "satvik"):
        t.mithi_voice = "charvi"
    for attr, default in (("rate", "+0%"), ("pitch", "+0Hz"), ("volume", "+0%")):
        v = getattr(t, attr)
        if not isinstance(v, str) or not v.strip():
            setattr(t, attr, default)

    m = cfg.model
    if not isinstance(m.id, str) or not m.id.strip():
        m.id = "whisper-small"
    if not isinstance(m.dir, str):
        m.dir = ""
    if not isinstance(m.hf_endpoint, str) or not m.hf_endpoint.startswith("http"):
        m.hf_endpoint = "https://huggingface.co"
    m.hf_endpoint = m.hf_endpoint.rstrip("/")

    a = cfg.asr
    a.device = _as_choice(a.device, "auto", ("auto", "cpu", "cuda"))
    a.compute_type = _as_choice(a.compute_type, "auto", ("auto", "int8", "float16", "float32"))
    a.cpu_threads = _as_int(a.cpu_threads, 0, 0, 128)
    a.beam_size = _as_int(a.beam_size, 1, 1, 10)
    a.vad_filter = _as_bool(a.vad_filter, True)

    tr_c = cfg.translate
    tr_c.provider = _as_choice(tr_c.provider, "google", ("google", "ai", "mymemory", "libretranslate"))
    tr_c.timeout_s = _as_int(tr_c.timeout_s, 35, 2, 120)
    tr_c.retries = _as_int(tr_c.retries, 3, 0, 10)
    if not isinstance(tr_c.libretranslate_url, str):
        tr_c.libretranslate_url = ""
    if not isinstance(tr_c.libretranslate_key, str):
        tr_c.libretranslate_key = ""
    if not isinstance(tr_c.ai_provider, str) or not tr_c.ai_provider:
        tr_c.ai_provider = "ollama_cloud"
    if not isinstance(tr_c.ai_base_url, str):
        tr_c.ai_base_url = "https://ollama.com/v1"
    if not isinstance(tr_c.ai_model, str):
        tr_c.ai_model = "gemma4:31b-cloud"
    if not isinstance(tr_c.ai_api_key, str):
        tr_c.ai_api_key = ""
    if not isinstance(tr_c.ai_extra_body, str):
        tr_c.ai_extra_body = ""
    if tr_c.provider == "ai" and not has_ai_endpoint_creds(
        tr_c.ai_base_url, tr_c.ai_model, tr_c.ai_api_key
    ):
        tr_c.provider = "google"
    if tr_c.provider == "libretranslate" and not tr_c.libretranslate_key.strip():
        tr_c.provider = "google"
    if (
        not isinstance(tr_c.ai_system_prompt, str)
        or not tr_c.ai_system_prompt.strip()
        or tr_c.ai_system_prompt.strip() in LEGACY_AI_SYSTEM_PROMPTS
    ):
        tr_c.ai_system_prompt = DEFAULT_AI_SYSTEM_PROMPT
    tr_c.ai_fallback_enabled = _as_bool(tr_c.ai_fallback_enabled, False)
    if not isinstance(tr_c.ai_fallback_provider, str) or not tr_c.ai_fallback_provider:
        tr_c.ai_fallback_provider = "ollama_cloud"
    if not isinstance(tr_c.ai_fallback_base_url, str):
        tr_c.ai_fallback_base_url = "https://ollama.com/v1"
    if not isinstance(tr_c.ai_fallback_model, str):
        tr_c.ai_fallback_model = ""
    if not isinstance(tr_c.ai_fallback_api_key, str):
        tr_c.ai_fallback_api_key = ""
    if not isinstance(tr_c.ai_fallback_extra_body, str):
        tr_c.ai_fallback_extra_body = ""
    tr_c.ai_recovery_check_seconds = _as_int(tr_c.ai_recovery_check_seconds, 45, 15, 300)

    c = cfg.cache
    if not isinstance(c.dir, str):
        c.dir = ""
    c.max_gb = round(_as_float(c.max_gb, 2.0, 0.1, 100.0), 2)

    u = cfg.ui
    u.language = _as_choice(u.language, "en", ("en", "bn"))
    u.theme = _as_choice(u.theme, "system", ("dark", "light", "system"))
    u.log_level = _as_choice(u.log_level, "INFO", ("DEBUG", "INFO", "WARNING", "ERROR"))

    p = cfg.player
    p.volume = _as_int(p.volume, 80, 0, 130)
    if not isinstance(p.hwdec, str) or not p.hwdec:
        p.hwdec = "auto-safe"
    if not isinstance(p.vo, str):
        p.vo = ""
    p.resume_position = _as_bool(p.resume_position, True)
    p.autoplay_next = _as_bool(p.autoplay_next, True)
    p.repeat = _as_choice(p.repeat, "off", ("off", "one", "all"))
    p.shuffle = _as_bool(p.shuffle, False)
    p.seek_short = _as_int(p.seek_short, 5, 1, 120)
    p.seek_long = _as_int(p.seek_long, 30, 5, 600)
    p.controls_autohide_s = _as_int(p.controls_autohide_s, 3, 1, 30)
    if not isinstance(p.screenshot_dir, str):
        p.screenshot_dir = ""
    p.recent_max = _as_int(p.recent_max, 10, 0, 50)
    if not isinstance(p.audio_device, str) or not p.audio_device:
        p.audio_device = "auto"
    p.subtitle_size = _as_int(p.subtitle_size, 55, 15, 120)
    p.subtitle_visible = _as_bool(p.subtitle_visible, True)

    w = cfg.window
    w.remember_geometry = _as_bool(w.remember_geometry, True)
    if not isinstance(w.screen_name, str):
        w.screen_name = ""
    if not isinstance(w.screen_serial, str):
        w.screen_serial = ""
    if not isinstance(w.screen_model, str):
        w.screen_model = ""
    w.screen_geometry = (
        [int(v) for v in w.screen_geometry]
        if isinstance(w.screen_geometry, list)
        and len(w.screen_geometry) == 4
        and all(_is_finite_number(v) for v in w.screen_geometry)
        else []
    )
    w.window_rect = (
        [int(v) for v in w.window_rect]
        if isinstance(w.window_rect, list)
        and len(w.window_rect) == 4
        and all(_is_finite_number(v) for v in w.window_rect)
        else []
    )
    if not isinstance(w.geometry, str):
        w.geometry = ""
    if not isinstance(w.state, str):
        w.state = ""
    w.maximized = _as_bool(w.maximized, False)
    w.playlist_visible = _as_bool(w.playlist_visible, False)
    w.always_on_top = _as_bool(w.always_on_top, False)

    # Ensure all default shortcuts exist
    merged_shortcuts = dict(DEFAULT_SHORTCUTS)
    if isinstance(cfg.shortcuts, dict):
        for k, v in cfg.shortcuts.items():
            if isinstance(k, str) and isinstance(v, str):
                merged_shortcuts[k] = v
    cfg.shortcuts = merged_shortcuts

    return cfg


def migrate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Migrate older config schemas forward while preserving unknown keys."""
    data = copy.deepcopy(raw)
    version = data.get("schema_version", 0)
    if not isinstance(version, int):
        version = 0

    if version < 1:
        # v0 -> v1: normalize legacy flat keys if any
        data["schema_version"] = 1

    # Upgrade legacy speed bounds saved before configurable video fast-forward (0.95-1.40 audio, 0.80-1.50 video)
    dub_raw = data.get("dub")
    if isinstance(dub_raw, dict) and "max_video_speed" not in dub_raw:
        if dub_raw.get("min_audio_speed") == 0.78:
            dub_raw["min_audio_speed"] = 0.95
        if dub_raw.get("max_audio_speed") == 1.30:
            dub_raw["max_audio_speed"] = 1.40
        if dub_raw.get("min_video_speed") == 0.70:
            dub_raw["min_video_speed"] = 0.80
        dub_raw["max_video_speed"] = 1.50

    data["schema_version"] = CURRENT_SCHEMA_VERSION
    return data


def _populate_dataclass(cls: type, raw: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    """Create dataclass instance from dict, returning (instance, unknown_keys)."""
    instance = cls()
    if not isinstance(raw, dict):
        return instance, {}
    known = set(instance.__dataclass_fields__.keys())
    extra: dict[str, Any] = {}
    for k, v in raw.items():
        if k in known:
            setattr(instance, k, v)
        else:
            extra[k] = v
    return instance, extra


def config_from_dict(raw: dict[str, Any]) -> AppConfig:
    """Deserialize and validate an AppConfig from a raw JSON dict."""
    migrated = migrate_config(raw)
    cfg = AppConfig()
    extra_root: dict[str, Any] = {}

    section_map: list[tuple[str, type]] = [
        ("dub", DubConfig),
        ("tts", TTSConfig),
        ("model", ModelConfig),
        ("asr", ASRConfig),
        ("translate", TranslateConfig),
        ("cache", CacheConfig),
        ("ui", UIConfig),
        ("player", PlayerConfig),
        ("window", WindowConfig),
    ]
    known_sections = {name for name, _ in section_map} | {"schema_version", "shortcuts"}

    for key, val in migrated.items():
        if key not in known_sections:
            extra_root[key] = val

    for name, cls in section_map:
        obj, sec_extra = _populate_dataclass(cls, migrated.get(name))
        setattr(cfg, name, obj)
        if sec_extra:
            extra_root[f"__extra_{name}"] = sec_extra

    if isinstance(migrated.get("shortcuts"), dict):
        cfg.shortcuts = dict(migrated["shortcuts"])

    cfg._extra = extra_root
    return validate_and_clamp(cfg)


def config_to_dict(cfg: AppConfig) -> dict[str, Any]:
    """Serialize AppConfig to a JSON-compatible dict, preserving unknown keys."""
    data: dict[str, Any] = {
        "schema_version": cfg.schema_version,
        "dub": asdict(cfg.dub),
        "tts": asdict(cfg.tts),
        "model": asdict(cfg.model),
        "asr": asdict(cfg.asr),
        "translate": asdict(cfg.translate),
        "cache": asdict(cfg.cache),
        "ui": asdict(cfg.ui),
        "player": asdict(cfg.player),
        "window": asdict(cfg.window),
        "shortcuts": dict(cfg.shortcuts),
    }
    for k, v in cfg._extra.items():
        if k.startswith("__extra_") and isinstance(v, dict):
            sec = k[len("__extra_"):]
            if sec in data and isinstance(data[sec], dict):
                for sk, sv in v.items():
                    data[sec].setdefault(sk, sv)
        else:
            data.setdefault(k, v)
    return data


def load_config(path: Path) -> AppConfig:
    """Load config from disk, returning validated defaults on missing/corrupt file."""
    if not path.exists():
        cfg = validate_and_clamp(AppConfig())
        try:
            save_config(cfg, path)
        except OSError as exc:
            logger.warning("Could not write initial config to %s (%s)", path, exc)
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Root config must be a JSON object")
        return config_from_dict(raw)
    except Exception as exc:
        logger.warning("Failed to load config from %s (%s); using defaults.", path, exc)
        try:
            corrupt_path = path.with_suffix(".json.corrupt")
            if not corrupt_path.exists():
                path.replace(corrupt_path)
        except OSError:
            pass
        return validate_and_clamp(AppConfig())


def atomic_write_json(path: Path, data: Any, *, fsync: bool = False) -> None:
    """Write JSON atomically via a temporary file in the same directory + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_config(cfg: AppConfig, path: Path, *, fsync: bool = False) -> None:
    """Validate and atomically save config to disk."""
    validate_and_clamp(cfg)
    atomic_write_json(path, config_to_dict(cfg), fsync=fsync)


def reset_section(cfg: AppConfig, section: str) -> None:
    """Reset a single config section to its factory defaults."""
    mapping: dict[str, Any] = {
        "dub": DubConfig,
        "tts": TTSConfig,
        "model": ModelConfig,
        "asr": ASRConfig,
        "translate": TranslateConfig,
        "cache": CacheConfig,
        "ui": UIConfig,
        "player": PlayerConfig,
        "window": WindowConfig,
    }
    if section == "shortcuts":
        cfg.shortcuts = dict(DEFAULT_SHORTCUTS)
    elif section in mapping:
        setattr(cfg, section, mapping[section]())


class ResumeStore:
    """Persists per-file playback resume positions."""

    def __init__(self, path: Path, max_entries: int = 500) -> None:
        self._path = path
        self._max_entries = max_entries
        self._data: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cleaned: dict[str, float] = {}
                for k, v in raw.items():
                    try:
                        fv = float(v)
                        if math.isfinite(fv) and fv >= 0.0:
                            cleaned[str(k)] = fv
                    except (TypeError, ValueError):
                        continue
                self._data = cleaned
        except Exception as exc:
            logger.warning("Failed to read resume positions: %s", exc)

    def get(self, media_key: str) -> float:
        return self._data.get(media_key, 0.0)

    def set(self, media_key: str, position_s: float) -> None:
        try:
            pos = float(position_s)
        except (TypeError, ValueError):
            return
        if not math.isfinite(pos):
            return
        if pos < 2.0:
            self._data.pop(media_key, None)
        else:
            # Move to end for simple LRU
            self._data.pop(media_key, None)
            self._data[media_key] = round(pos, 2)
            while len(self._data) > self._max_entries:
                oldest = next(iter(self._data))
                self._data.pop(oldest, None)

    def flush(self) -> None:
        try:
            atomic_write_json(self._path, self._data)
        except Exception as exc:
            logger.warning("Failed to flush resume positions: %s", exc)


class RecentFilesStore:
    """Persists recently opened media files/URLs."""

    def __init__(self, path: Path, max_items: int = 10) -> None:
        self._path = path
        self._max_items = max_items
        self._items: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._items = [str(x) for x in raw]
        except Exception as exc:
            logger.warning("Failed to read recent files: %s", exc)

    def items(self) -> list[str]:
        return list(self._items[: self._max_items])

    def set_max(self, max_items: int) -> None:
        self._max_items = max(0, max_items)
        self._items = self._items[: self._max_items]

    def add(self, item: str) -> None:
        if self._max_items <= 0:
            return
        if item in self._items:
            self._items.remove(item)
        self._items.insert(0, item)
        self._items = self._items[: self._max_items]
        self.flush()

    def clear(self) -> None:
        self._items.clear()
        self.flush()

    def flush(self) -> None:
        try:
            atomic_write_json(self._path, self._items)
        except Exception as exc:
            logger.warning("Failed to flush recent files: %s", exc)
