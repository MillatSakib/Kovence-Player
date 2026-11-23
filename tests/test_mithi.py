"""Unit tests for Mithi TTS provider and phonemization fix."""

from pathlib import Path
import pytest
from livedub.dub.tts import MithiProvider
from livedub.paths import AppPaths


def test_patch_model_dir_fixes_buggy_g2p_indexing(tmp_path: Path):
    """Test that patch_model_dir correctly replaces the buggy [0] indexing."""
    model_dir = tmp_path / "mithi-v1-flash"
    mithi_tts = model_dir / "mithi_tts"
    mithi_tts.mkdir(parents=True)
    frontend_py = mithi_tts / "frontend.py"

    buggy_code = (
        'def _phonemize_hi(chunk):\n'
        '    ps = _g2p["hi"](chunk)[0]\n'
        '    return ps\n\n'
        'def _phonemize(text, text_norm, lang):\n'
        '    words = []\n'
        '    if LATIN_RUN.fullmatch(run):\n'
        '        words.append(_g2p["en"](run)[0])\n'
        '    elif lang == "hi":\n'
        '        words.append(_phonemize_hi(run))\n'
        '    else:\n'
        '        words.append(_g2p[lang](run)[0])\n'
    )
    frontend_py.write_text(buggy_code, encoding="utf-8")

    MithiProvider.patch_model_dir(model_dir)

    patched_code = frontend_py.read_text(encoding="utf-8")
    assert '_unwrap_g2p_result' in patched_code
    assert '_g2p["hi"](chunk)[0]' not in patched_code
    assert '_g2p["en"](run)[0]' not in patched_code
    assert '_g2p[lang](run)[0]' not in patched_code
    assert 'words.append(_unwrap_g2p_result(_g2p[lang](run)))' in patched_code


def test_bengali_phonemization_not_truncated():
    """Verify Bengali text is phonemized into full words and phrases rather than single chars."""
    models_dir = AppPaths().models_dir / "mithi-v1-flash"
    if not (models_dir / "mithi_tts" / "frontend.py").exists():
        pytest.skip("Mithi model not downloaded on this machine")

    import sys
    sys.path.insert(0, str(models_dir))
    try:
        from mithi_tts import frontend as fe
        text = "আমি ভাত খাব"
        norm, ps = fe.phonemes(text, "bn")
        # Ensure it has multiple phonemes representing the full sentence
        assert len(ps.strip()) > 5
        assert "ˌ" in ps or "m" in ps
        assert "b" in ps or "k" in ps or "t" in ps
    finally:
        if str(models_dir) in sys.path:
            sys.path.remove(str(models_dir))


def test_mithi_synthesize_bengali(tmp_path: Path):
    """Test end-to-end Bengali speech synthesis produces intelligible, valid audio."""
    models_dir = AppPaths().models_dir
    provider = MithiProvider(models_dir)
    if not provider.is_available("bn"):
        pytest.skip("Mithi not available for bn on this machine")

    out_mp3 = tmp_path / "test_bn.mp3"
    text = "নমস্কার, কেমন আছেন?"
    dur = provider.synthesize(text, "bn", "charvi", out_mp3)

    assert out_mp3.exists()
    assert out_mp3.stat().st_size > 5000
    # A 3-word sentence must be significantly longer than 0.25s (typically 1.2s - 2.5s)
    assert dur >= 1.0
