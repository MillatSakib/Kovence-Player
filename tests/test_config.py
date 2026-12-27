"""Unit tests for config.py: defaults, clamping, migration, unknown keys, reset."""

import json
from pathlib import Path

from livedub.config import (
    AppConfig,
    config_from_dict,
    load_config,
    reset_section,
    save_config,
)
from livedub.constants import DEFAULT_AI_SYSTEM_PROMPT, LEGACY_AI_SYSTEM_PROMPTS


def test_exact_spec_defaults():
    cfg = AppConfig()
    assert cfg.dub.enabled is False
    assert cfg.dub.target_language == "bn"
    assert cfg.dub.source_language == "auto"
    assert cfg.dub.buffer_seconds == 90
    assert cfg.dub.startup_window_seconds == 20
    assert cfg.dub.resume_lookahead_seconds == 8
    assert cfg.dub.max_audio_speed == 1.40
    assert cfg.dub.min_audio_speed == 0.95
    assert cfg.dub.overflow_strategy == "pause_video"
    assert cfg.dub.sync_tolerance_seconds == 2.0
    assert cfg.dub.max_drift_seconds == 5.0
    assert cfg.dub.min_video_speed == 0.80
    assert cfg.dub.max_video_speed == 1.50
    assert cfg.tts.voice == "bn-IN-BashkarNeural"
    assert cfg.tts.engine == "edge"
    assert cfg.translate.provider == "google"
    assert cfg.ui.theme == "system"
    assert cfg.model.id == "whisper-small"
    assert cfg.shortcuts.get("replay_sentence") == "R"


def test_clamping_and_validation():
    raw = {
        "dub": {
            "buffer_seconds": 9999,
            "startup_window_seconds": 1,
            "max_audio_speed": 5.0,
            "min_audio_speed": 0.1,
            "overflow_strategy": "invalid_mode",
            "sync_tolerance_seconds": -3.0,
            "max_drift_seconds": 99.0,
            "min_video_speed": 0.01,
            "max_video_speed": 9.0,
            "audio_offset_ms": 99999,
        },
        "player": {"volume": 500, "repeat": "bogus"},
    }
    cfg = config_from_dict(raw)
    assert cfg.dub.buffer_seconds == 300
    assert cfg.dub.startup_window_seconds == 5
    assert cfg.dub.max_audio_speed == 2.0
    assert cfg.dub.min_audio_speed == 0.50
    assert cfg.dub.overflow_strategy == "pause_video"
    assert cfg.dub.sync_tolerance_seconds == 0.5
    assert cfg.dub.max_drift_seconds == 15.0
    assert cfg.dub.min_video_speed == 0.25
    assert cfg.dub.max_video_speed == 2.50
    assert cfg.dub.audio_offset_ms == 2000
    assert cfg.player.volume == 130
    assert cfg.player.repeat == "off"


def test_migration_and_unknown_keys_preserved(tmp_path: Path):
    cfg_path = tmp_path / "config.json"
    raw = {
        "schema_version": 0,
        "custom_root_key": "keep_me",
        "dub": {"buffer_seconds": 120, "future_dub_flag": 42},
    }
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.schema_version == 1
    assert cfg.dub.buffer_seconds == 120
    save_config(cfg, cfg_path)

    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["custom_root_key"] == "keep_me"
    assert saved["dub"]["future_dub_flag"] == 42


def test_reset_section():
    cfg = AppConfig()
    cfg.dub.buffer_seconds = 180
    reset_section(cfg, "dub")
    assert cfg.dub.buffer_seconds == 90


def test_legacy_ai_system_prompt_auto_upgrades_and_custom_preserved():
    for old_prompt in LEGACY_AI_SYSTEM_PROMPTS:
        cfg = config_from_dict({"translate": {"ai_system_prompt": old_prompt}})
        assert cfg.translate.ai_system_prompt == DEFAULT_AI_SYSTEM_PROMPT

    custom_prompt = "Custom prompt from {src} to {dst} returning {{\"translations\": []}}"
    cfg_custom = config_from_dict({"translate": {"ai_system_prompt": custom_prompt}})
    assert cfg_custom.translate.ai_system_prompt == custom_prompt


def test_load_config_backs_up_corrupt_json_and_returns_defaults(tmp_path):
    from livedub.config import AppConfig, load_config

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{not valid json", encoding="utf-8")

    cfg = load_config(cfg_path)
    assert isinstance(cfg, AppConfig)
    backup = cfg_path.with_suffix(".json.corrupt")
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == "{not valid json"


def test_resume_store_preserves_valid_entries_on_corrupt_and_nonfinite_data(tmp_path):
    from livedub.config import ResumeStore

    resume_path = tmp_path / "resume.json"
    resume_path.write_text(
        '{"valid.mp4": 42.5, "nan.mp4": NaN, "inf.mp4": Infinity, "bad_shape.mp4": "corrupt", "neg.mp4": -5.0}',
        encoding="utf-8",
    )

    store = ResumeStore(resume_path)
    assert store.get("valid.mp4") == 42.5
    assert store.get("nan.mp4") == 0.0
    assert store.get("inf.mp4") == 0.0
    assert store.get("bad_shape.mp4") == 0.0
    assert store.get("neg.mp4") == 0.0

    store.set("rejected_nan.mp4", float("nan"))
    assert store.get("rejected_nan.mp4") == 0.0


def test_cache_manager_recovers_from_corrupt_sqlite_db(tmp_path):
    import sqlite3
    from livedub.dub.cache import CacheManager

    db_path = tmp_path / "livedub_cache.db"
    db_path.write_bytes(b"corrupt sqlite header bytes")
    wal_path = tmp_path / "livedub_cache.db-wal"
    wal_path.write_bytes(b"stale wal")

    cm = CacheManager(tmp_path)
    assert (tmp_path / "livedub_cache.db.corrupt").exists()
    assert not wal_path.exists() or wal_path.read_bytes() != b"stale wal"
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT 1").fetchone()
        assert row == (1,)
    cm.close()


def test_legacy_speed_defaults_auto_upgrade_while_custom_preserved():
    old_defaults = config_from_dict(
        {
            "dub": {
                "min_audio_speed": 0.78,
                "max_audio_speed": 1.30,
                "min_video_speed": 0.70,
            }
        }
    )
    assert old_defaults.dub.min_audio_speed == 0.95
    assert old_defaults.dub.max_audio_speed == 1.40
    assert old_defaults.dub.min_video_speed == 0.80
    assert old_defaults.dub.max_video_speed == 1.50

    custom = config_from_dict(
        {
            "dub": {
                "min_audio_speed": 0.78,
                "max_audio_speed": 1.30,
                "min_video_speed": 0.70,
                "max_video_speed": 1.25,
            }
        }
    )
    assert custom.dub.min_audio_speed == 0.78
    assert custom.dub.max_audio_speed == 1.30
    assert custom.dub.min_video_speed == 0.70
    assert custom.dub.max_video_speed == 1.25


def test_translate_fallback_defaults_and_clamping():
    default_cfg = AppConfig()
    assert default_cfg.translate.ai_fallback_enabled is False
    assert default_cfg.translate.ai_fallback_model == ""
    assert default_cfg.translate.ai_recovery_check_seconds == 45

    clamped = config_from_dict(
        {
            "translate": {
                "ai_fallback_enabled": True,
                "ai_fallback_provider": "groq",
                "ai_fallback_base_url": "https://api.groq.com/openai/v1",
                "ai_fallback_model": "llama-3.3-70b-versatile",
                "ai_fallback_api_key": "fb-key",
                "ai_recovery_check_seconds": 3,
            }
        }
    )
    assert clamped.translate.ai_fallback_enabled is True
    assert clamped.translate.ai_fallback_provider == "groq"
    assert clamped.translate.ai_fallback_model == "llama-3.3-70b-versatile"
    assert clamped.translate.ai_recovery_check_seconds == 15



