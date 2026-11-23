"""Tests for UI improvements:
1. Fullscreen on current monitor.
2. Dynamic TTS Engine & Default TTS selection in Settings.
3. Dynamic Translation Mechanism options in Settings.
4. Prevention of wheel scroll on input widgets.
5. Default theme is system.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QSlider,
    QSpinBox,
    QWidget,
)

from livedub.config import AppConfig
from livedub.dub.cache import CacheManager
from livedub.dub.model_manager import ModelManager
from livedub.dub.tts import EdgeTTSProvider
from livedub.paths import AppPaths
from livedub.player.dub_audio_player import DubAudioPlayer
from livedub.ui.settings_dialog import SettingsDialog
from livedub.ui.theme import PreventInputScrollFilter


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_theme_default_is_system():
    cfg = AppConfig()
    assert cfg.ui.theme == "system"


def test_prevent_input_scroll_filter(qapp):
    filter_obj = PreventInputScrollFilter()
    qapp.installEventFilter(filter_obj)

    # 1. QSpinBox
    sb = QSpinBox()
    sb.setRange(0, 100)
    sb.setValue(25)
    we = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    qapp.sendEvent(sb, we)
    assert sb.value() == 25, "SpinBox value should not change on wheel event"

    # Also test child QLineEdit inside QSpinBox
    child_edit = sb.findChild(QLineEdit)
    if child_edit:
        qapp.sendEvent(child_edit, we)
        assert sb.value() == 25, "SpinBox value should not change when wheel is sent to child QLineEdit"

    # 2. QDoubleSpinBox
    dsb = QDoubleSpinBox()
    dsb.setRange(0.0, 10.0)
    dsb.setValue(3.5)
    qapp.sendEvent(dsb, we)
    assert dsb.value() == 3.5, "DoubleSpinBox value should not change on wheel event"

    # 3. QComboBox (closed)
    cb = QComboBox()
    cb.addItems(["First", "Second", "Third"])
    cb.setCurrentIndex(0)
    qapp.sendEvent(cb, we)
    assert cb.currentIndex() == 0, "ComboBox index should not change on wheel event when closed"

    # 4. QSlider
    sld = QSlider(Qt.Orientation.Horizontal)
    sld.setRange(0, 100)
    sld.setValue(50)
    qapp.sendEvent(sld, we)
    assert sld.value() == 50, "Slider value should not change on wheel event"

    qapp.removeEventFilter(filter_obj)


def test_settings_dialog_dynamic_tts_and_translation(qapp, tmp_path: Path):
    cfg = AppConfig()
    paths = AppPaths(config_override=tmp_path / "config.json")
    cache = MagicMock(spec=CacheManager)
    cache.get_cache_size_bytes.return_value = 0
    cache.cache_dir = tmp_path / "cache"

    model_mgr = MagicMock(spec=ModelManager)
    # Initially Mithi is NOT installed
    model_mgr.is_installed.return_value = False

    tts = MagicMock(spec=EdgeTTSProvider)
    dub_player = MagicMock(spec=DubAudioPlayer)

    dlg = SettingsDialog(
        cfg=cfg,
        paths=paths,
        cache=cache,
        model_manager=model_mgr,
        tts=tts,
        dub_player=dub_player,
        audio_devices=[],
    )

    # --- Verify TTS Section when Mithi is NOT installed ---
    assert dlg.cmb_mithi_voice.isEnabled() is False
    assert dlg.cmb_default_tts.isEnabled() is False
    assert dlg.cmb_default_tts.count() == 1
    assert dlg.cmb_default_tts.currentData() == "edge"

    # --- Verify TTS Section when Mithi IS installed ---
    model_mgr.is_installed.return_value = True
    dlg._update_tts_ui_state()
    assert dlg.cmb_mithi_voice.isEnabled() is True
    assert dlg.cmb_default_tts.isEnabled() is True
    # Options should include edge, mithi, auto
    data_list = [dlg.cmb_default_tts.itemData(i) for i in range(dlg.cmb_default_tts.count())]
    assert "edge" in data_list
    assert "mithi" in data_list

    # --- Verify Translation Section ---
    # By default, Google Translate is selected
    assert dlg.cmb_tr_provider.currentData() == "google"

    # Initially AI and LibreTranslate have no keys, so their options are disabled
    ai_idx = dlg.cmb_tr_provider.findData("ai")
    lt_idx = dlg.cmb_tr_provider.findData("libretranslate")
    assert ai_idx >= 0
    assert lt_idx >= 0

    model = dlg.cmb_tr_provider.model()
    ai_item = model.item(ai_idx)
    lt_item = model.item(lt_idx)

    assert not (ai_item.flags() & Qt.ItemFlag.ItemIsEnabled), "AI item should be disabled without key"
    assert not (lt_item.flags() & Qt.ItemFlag.ItemIsEnabled), "LibreTranslate item should be disabled without key"

    # Enter AI key
    dlg.ed_ai_key.setText("test-ai-key-12345")
    assert ai_item.flags() & Qt.ItemFlag.ItemIsEnabled, "AI item should become enabled when key is entered"

    # Select AI provider
    dlg.cmb_tr_provider.setCurrentIndex(ai_idx)
    assert dlg.cmb_tr_provider.currentData() == "ai"

    # Clear AI key -> should fallback to google
    dlg.ed_ai_key.setText("")
    assert not (ai_item.flags() & Qt.ItemFlag.ItemIsEnabled)
    assert dlg.cmb_tr_provider.currentData() == "google", "Should fallback to google when AI key is cleared"

    # Enter LibreTranslate key
    dlg.ed_lt_key.setText("test-lt-key-999")
    assert lt_item.flags() & Qt.ItemFlag.ItemIsEnabled, "LibreTranslate should be enabled when key is entered"

    # Clear LibreTranslate key
    dlg.ed_lt_key.setText("")
    assert not (lt_item.flags() & Qt.ItemFlag.ItemIsEnabled)


def test_mainwindow_fullscreen_toggle(qapp, tmp_path: Path):
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "config.json")
    cfg = AppConfig()
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    win.show()

    initial_geom = win.geometry()
    win.action_toggle_fullscreen()
    assert win.isFullScreen() is True
    assert win.menuBar().isHidden() is True
    assert win.status_bar.isHidden() is True

    win.action_toggle_fullscreen()
    assert win.isFullScreen() is False
    assert win.menuBar().isVisible() is True
    assert win.status_bar.isVisible() is True
    assert win.geometry() == initial_geom

    win.close()


def test_control_bar_dub_toggle_button(qapp):
    from livedub.ui.control_bar import ControlBar

    bar = ControlBar()
    # Initially False
    bar.set_dub_enabled(False)
    assert bar.btn_dub_toggle.text() == "Enable Dubbing"

    bar.set_dub_enabled(True)
    assert bar.btn_dub_toggle.text() == "Disable Dubbing"

    clicked = []
    bar.dub_toggle_clicked.connect(lambda: clicked.append(True))
    bar.btn_dub_toggle.click()
    assert len(clicked) == 1


def test_mainwindow_dub_toggle_restores_audio_track(qapp, tmp_path: Path):
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "config.json")
    cfg = AppConfig()
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)

    # Initial state: dubbing disabled
    assert win.cfg.dub.enabled is False
    assert win.control_bar.btn_dub_toggle.text() == "Enable Dubbing"

    # Simulate an external audio track added as when .dub.opus is present
    win.mpv.get_audio_tracks = MagicMock(return_value=[
        {"id": 1, "type": "audio", "external": False, "selected": False},
        {"id": 2, "type": "audio", "external": True, "selected": True},
    ])
    win.mpv.set_audio_track = MagicMock()
    win.mpv.set_mute = MagicMock()
    win.mpv.set_volume = MagicMock()

    # Now simulate dubbing being active
    win.cfg.dub.enabled = True
    win.control_bar.set_dub_enabled(True)
    win._using_pregenerated_opus = True
    assert win.control_bar.btn_dub_toggle.text() == "Disable Dubbing"

    # User clicks Disable Dubbing
    win.action_toggle_dub()
    assert win.cfg.dub.enabled is False
    assert win.control_bar.btn_dub_toggle.text() == "Enable Dubbing"
    assert win._using_pregenerated_opus is False

    # Verify track 1 (internal audio) was restored!
    win.mpv.set_audio_track.assert_called_with(1)
    win.mpv.set_volume.assert_called_with(win.cfg.player.volume)

    win.close()
