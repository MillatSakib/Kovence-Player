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
        initial_tab=4,
    )
    from livedub.ui.theme import apply_theme

    apply_theme(qapp, "light", "en")
    dlg.show()
    qapp.processEvents()
    assert dlg.cmb_mithi_voice.height() >= 28
    assert dlg.cmb_voice.height() >= 28
    assert dlg.cmb_default_tts.height() >= 28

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


def test_pre_qt_platform_fixes_prefers_wayland(monkeypatch):
    from livedub import __main__ as entry

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)

    entry._apply_pre_qt_platform_fixes()
    assert os.environ.get("QT_QPA_PLATFORM") == "wayland;xcb"
    assert os.environ.get("WAYLAND_DISPLAY") == "wayland-0"

    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    entry._apply_pre_qt_platform_fixes()
    assert "WAYLAND_DISPLAY" not in os.environ


def test_windows_app_user_model_id_and_multi_size_app_icon(qapp, monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from PySide6.QtCore import QSize
    from livedub import __main__ as entry
    from livedub.constants import APP_USER_MODEL_ID
    from livedub.paths import get_resources_dir
    from livedub.ui.icons import load_app_icon
    from livedub.utils.win_shell import set_windows_app_user_model_id

    calls: list[str] = []

    class _FakeFn:
        argtypes = None
        restype = None

        def __call__(self, app_id: str) -> int:
            calls.append(app_id)
            return 0

    fake_fn = _FakeFn()
    fake_windll = SimpleNamespace(
        shell32=SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=fake_fn)
    )

    # Non-Windows is a clean no-op
    monkeypatch.setattr("sys.platform", "linux")
    assert set_windows_app_user_model_id() is False
    assert calls == []

    # Windows sets AppUserModelID cleanly with wchar_p argtypes before Qt/mpv
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(os, "add_dll_directory", lambda _p: None, raising=False)
    assert set_windows_app_user_model_id() is True
    assert fake_fn.argtypes == [ctypes.c_wchar_p]
    assert calls == [APP_USER_MODEL_ID]

    entry._apply_pre_qt_platform_fixes()
    assert calls == [APP_USER_MODEL_ID, APP_USER_MODEL_ID]

    # App icon has crisp multi-resolution pixmaps (including taskbar 32/40/48/256) and .ico exists
    app_icon = load_app_icon()
    assert not app_icon.isNull()
    sizes = {(s.width(), s.height()) for s in app_icon.availableSizes()}
    assert (16, 16) in sizes
    assert (32, 32) in sizes
    assert (48, 48) in sizes
    assert (256, 256) in sizes
    assert not app_icon.pixmap(QSize(32, 32)).isNull()
    assert (get_resources_dir() / "icons" / "kovence-player.ico").exists()


def test_windows_window_and_shortcut_property_store(tmp_path: Path, monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from livedub.constants import APP_NAME, APP_USER_MODEL_ID
    from livedub.utils import win_shell

    # 1. Verify ABI struct sizes on host pointer architecture
    assert ctypes.sizeof(win_shell._GUID) == 16
    assert ctypes.sizeof(win_shell._PROPERTYKEY) == 20
    assert ctypes.sizeof(win_shell._PROPVARIANT) == 8 + 2 * ctypes.sizeof(ctypes.c_void_p)

    # Build a real in-memory COM IPropertyStore vtable to exercise SetValue / Commit / Release
    recorded: list[tuple[int, str]] = []
    commits: list[int] = []
    releases: list[int] = []

    def _qi(_this, _riid, _ppv):
        return 0

    def _addref(_this):
        return 1

    def _release(_this):
        releases.append(1)
        return 0

    def _getcount(_this, _cnt):
        return 0

    def _getat(_this, _idx, _pkey):
        return 0

    def _getvalue(_this, _pkey, _pv):
        return 0

    def _setvalue(_this, pkey_ptr, pv_ptr):
        key = ctypes.cast(pkey_ptr, ctypes.POINTER(win_shell._PROPERTYKEY)).contents
        pv = ctypes.cast(pv_ptr, ctypes.POINTER(win_shell._PROPVARIANT)).contents
        assert pv.vt == win_shell._VT_LPWSTR
        recorded.append((int(key.pid), str(pv.pwszVal or "")))
        return 0

    def _commit(_this):
        commits.append(1)
        return 0

    vtbl = win_shell._IPropertyStoreVtbl()
    vtbl.QueryInterface = win_shell._IPropertyStoreVtbl._fields_[0][1](_qi)
    vtbl.AddRef = win_shell._IPropertyStoreVtbl._fields_[1][1](_addref)
    vtbl.Release = win_shell._IPropertyStoreVtbl._fields_[2][1](_release)
    vtbl.GetCount = win_shell._IPropertyStoreVtbl._fields_[3][1](_getcount)
    vtbl.GetAt = win_shell._IPropertyStoreVtbl._fields_[4][1](_getat)
    vtbl.GetValue = win_shell._IPropertyStoreVtbl._fields_[5][1](_getvalue)
    vtbl.SetValue = win_shell._IPropertyStoreVtbl._fields_[6][1](_setvalue)
    vtbl.Commit = win_shell._IPropertyStoreVtbl._fields_[7][1](_commit)
    store = win_shell._IPropertyStore(ctypes.pointer(vtbl))

    com_calls: list[str] = []

    def _co_init(_pv, _flags):
        com_calls.append("init")
        return 0

    def _co_uninit():
        com_calls.append("uninit")

    def _get_for_window(hwnd, riid, ppv_out):
        assert int(getattr(hwnd, "value", hwnd)) == 0x1234
        ptr_out = ctypes.cast(ppv_out, ctypes.POINTER(ctypes.c_void_p))
        ptr_out[0] = ctypes.addressof(store)
        return 0

    def _get_from_parsing(path, _pbc, flags, _riid, ppv_out):
        assert flags == win_shell._GPS_READWRITE
        assert path.endswith("Kovence Player.lnk")
        ptr_out = ctypes.cast(ppv_out, ctypes.POINTER(ctypes.c_void_p))
        ptr_out[0] = ctypes.addressof(store)
        return 0

    fake_windll = SimpleNamespace(
        ole32=SimpleNamespace(CoInitializeEx=_co_init, CoUninitialize=_co_uninit),
        shell32=SimpleNamespace(
            SHGetPropertyStoreForWindow=_get_for_window,
            SHGetPropertyStoreFromParsingName=_get_from_parsing,
        ),
    )

    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    # 2. Verify installed KovencePlayer.exe relaunch spec & window PropertyStore population
    fake_launcher = tmp_path / "KovencePlayer.exe"
    fake_launcher.write_bytes(b"MZ")
    monkeypatch.setattr(win_shell, "get_app_root", lambda: tmp_path)

    assert win_shell.set_windows_window_app_properties(0x1234) is True
    by_pid = dict(recorded)
    assert by_pid[win_shell._PID_APP_USER_MODEL_ID] == APP_USER_MODEL_ID
    assert by_pid[win_shell._PID_RELAUNCH_DISPLAY_NAME] == APP_NAME
    assert by_pid[win_shell._PID_RELAUNCH_COMMAND] == f'"{fake_launcher.resolve()}"'
    assert by_pid[win_shell._PID_RELAUNCH_ICON] == f"{fake_launcher.resolve()},0"
    assert len(commits) == 1
    assert len(releases) == 1

    # 3. Verify shortcut .lnk AppUserModelID stamping
    recorded.clear()
    lnk_file = tmp_path / "Kovence Player.lnk"
    lnk_file.write_bytes(b"L")
    assert win_shell.set_windows_shortcut_app_id(lnk_file) is True
    assert recorded == [(win_shell._PID_APP_USER_MODEL_ID, APP_USER_MODEL_ID)]
    assert com_calls == ["init", "uninit"]
    assert len(commits) == 2
    assert len(releases) == 2


def test_mainwindow_maximized_fullscreen_roundtrip(qapp, tmp_path: Path):
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "config.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.showMaximized()
    assert win.isMaximized() is True

    win.action_toggle_fullscreen()
    assert win.isFullScreen() is True
    assert win.menuBar().isHidden() is True
    assert win.status_bar.isHidden() is True

    win.action_toggle_fullscreen()
    assert win.isFullScreen() is False
    assert win.isMaximized() is True
    assert win.menuBar().isVisible() is True
    assert win.status_bar.isVisible() is True

    win.close()


def test_mainwindow_fullscreen_autohide_respects_active_popup(qapp, tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QMenu
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "config.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.show()
    win.action_toggle_fullscreen()
    assert win.control_bar.isVisible() is True

    dummy_popup = QMenu(win)
    monkeypatch.setattr(QApplication, "activePopupWidget", staticmethod(lambda: dummy_popup))
    win._hide_controls_in_fullscreen()
    assert win.control_bar.isVisible() is True
    assert win.cursor().shape() != Qt.CursorShape.BlankCursor

    monkeypatch.setattr(QApplication, "activePopupWidget", staticmethod(lambda: None))
    win._hide_controls_in_fullscreen()
    assert win.control_bar.isVisible() is False
    assert win.cursor().shape() == Qt.CursorShape.BlankCursor

    win.action_toggle_fullscreen()
    win.close()


def test_mainwindow_always_on_top_preserves_fullscreen(qapp, tmp_path: Path):
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "config.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.show()
    win.action_toggle_fullscreen()
    assert win.isFullScreen() is True

    win.action_toggle_ontop()
    assert win.cfg.window.always_on_top is True
    assert win.isFullScreen() is True

    win.action_toggle_fullscreen()
    win.close()


def test_videowidget_overlays_mouse_transparent_and_events(qapp):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent
    from livedub.ui.video_widget import VideoWidget

    vw = VideoWidget()
    vw.resize(800, 450)
    vw.show()

    for overlay in (vw.video_surface, vw.caption_label, vw.toast_label, vw.osd_label, vw.idle_widget):
        assert overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True

    dbl_hits = []
    ctx_hits = []
    vw.double_clicked.connect(lambda: dbl_hits.append(True))
    vw.context_menu_requested.connect(lambda pt: ctx_hits.append(pt))

    pos = QPointF(400, 225)
    gpos = QPointF(vw.mapToGlobal(pos.toPoint()))
    ev_press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        pos,
        gpos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    qapp.sendEvent(vw, ev_press)
    assert ev_press.isAccepted() is True

    ev_dbl = QMouseEvent(
        QMouseEvent.Type.MouseButtonDblClick,
        pos,
        gpos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    qapp.sendEvent(vw, ev_dbl)
    assert len(dbl_hits) == 1

    ev_r = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        pos,
        gpos,
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    qapp.sendEvent(vw, ev_r)
    assert len(ctx_hits) == 1

    vw.shutdown()
    vw.close()


def test_mpv_backend_render_mode_defers_load_until_context():
    from livedub.player.mpv_backend import MpvBackend

    backend = MpvBackend(wid=0, use_render_context=True)
    assert backend.uses_render_context is True
    backend._mpv.loadfile = MagicMock()

    backend.load("/tmp/sample.mp4", start_paused=True, start_pos=12.5)
    backend._mpv.loadfile.assert_not_called()
    assert backend._pending_load == ("/tmp/sample.mp4", True, 12.5)

    backend.play()
    assert backend._pending_load == ("/tmp/sample.mp4", False, 12.5)
    assert backend.is_paused is False

    backend.pause()
    assert backend._pending_load == ("/tmp/sample.mp4", True, 12.5)

    backend.stop()
    assert backend._pending_load is None
    backend.shutdown()


def test_vector_icons_and_pro_control_bar(qapp):
    from PySide6.QtCore import QSize
    from livedub.ui.control_bar import ControlBar
    from livedub.ui.icons import make_icon
    from livedub.ui.playlist_panel import PlaylistPanel
    from livedub.ui.theme import DARK_QSS, LIGHT_QSS, apply_theme

    icon_names = (
        "play", "pause", "stop", "prev", "next",
        "volume_high", "volume_low", "volume_muted",
        "subtitles", "playlist", "fullscreen", "fullscreen_exit",
        "shuffle", "repeat", "repeat_one", "dub_wave",
    )
    for name in icon_names:
        ic = make_icon(name, "#e2e8f0", 18)
        assert not ic.isNull(), f"Icon {name} failed to render"
        assert not ic.pixmap(QSize(18, 18)).isNull()

    bar = ControlBar()
    # Transport & utility buttons use crisp SVG icons with pro button geometry (>= 32px)
    for btn in (bar.btn_play, bar.btn_stop, bar.btn_prev, bar.btn_next, bar.btn_mute, bar.btn_subs, bar.btn_playlist, bar.btn_fullscreen):
        assert not btn.icon().isNull()
        assert btn.width() >= 34
        assert btn.height() >= 32
        assert btn.text() == ""

    assert bar.btn_play.width() >= 40
    assert bar.btn_play.height() >= 34
    assert bar.btn_play.width() == bar.btn_play.height()
    assert "#FF5E00" in DARK_QSS and "#FF5E00" in LIGHT_QSS
    assert "border-radius: 20px" in DARK_QSS and "border-radius: 20px" in LIGHT_QSS
    assert bar.btn_dub_toggle.height() >= 30
    assert bar.dub_chip.height() >= 30

    assert bar.btn_play.isEnabled() is False
    bar.set_paused(False)
    assert bar._paused is True
    bar.set_media_loaded(True)
    assert bar.btn_play.isEnabled() is True
    bar.set_paused(False)
    assert bar._paused is False
    bar.set_muted(True)
    bar.set_fullscreen(True)
    bar.set_subtitles_active(False)
    bar.set_playlist_visible(True)
    assert bar.btn_subs.isChecked() is False
    assert bar.btn_playlist.isChecked() is True

    # Test theme application across system/dark/light modes
    apply_theme(qapp, "dark", "en")
    style_name = qapp.style().name().lower() if hasattr(qapp.style(), "name") else qapp.style().metaObject().className().lower()
    assert "fusion" in style_name or "stylesheet" in qapp.style().metaObject().className().lower()
    assert qapp.styleSheet() == DARK_QSS

    apply_theme(qapp, "light", "en")
    assert qapp.styleSheet() == LIGHT_QSS

    apply_theme(qapp, "system", "en")
    assert qapp.styleSheet() in (DARK_QSS, LIGHT_QSS)

    bar.refresh_theme(False)
    bar.refresh_theme(True)

    pl = PlaylistPanel()
    assert not pl.btn_shuffle.icon().isNull()
    assert not pl.btn_repeat.icon().isNull()
    pl.set_repeat_mode("one")
    assert pl.btn_repeat.text() == "One"


def test_mpv_backend_stream_load_and_end_file_error():
    from livedub.player.mpv_backend import MpvBackend

    backend = MpvBackend(wid=0, use_render_context=False)
    backend._mpv.loadfile = MagicMock()

    backend.load(
        "https://cdn.example/video.m3u8",
        start_paused=False,
        start_pos=0.0,
        audio_url="https://cdn.example/audio.webm",
        title="Sample YouTube Title",
        http_headers={"User-Agent": "CustomAgent", "Referer": "https://www.youtube.com/"},
    )
    assert backend._mpv.audio_files == ["https://cdn.example/audio.webm"]
    assert backend._mpv.force_media_title == "Sample YouTube Title"
    assert backend._mpv.user_agent == "CustomAgent"
    assert backend._mpv.http_header_fields == ["Referer: https://www.youtube.com/"]
    backend._mpv.loadfile.assert_called_once_with("https://cdn.example/video.m3u8", "replace")

    # Loading a local file resets previous stream audio/title/header overrides
    backend.load("/tmp/local_video.mp4", start_paused=True, start_pos=5.0)
    assert backend._mpv.audio_files == []
    assert backend._mpv.force_media_title == ""
    assert backend._mpv.http_header_fields == []

    # Trigger registered end-file callback with error reason
    from types import SimpleNamespace
    import mpv as _mpv

    errors: list[str] = []
    backend.error_occurred.connect(errors.append)
    end_cb = next(
        cb for cb in backend._mpv._event_callbacks if getattr(cb, "__name__", "") == "_on_end_file"
    )
    end_ev = SimpleNamespace(
        event_id=SimpleNamespace(value=_mpv.MpvEventID.from_str("end-file")),
        as_dict=lambda: {"reason": "error", "file_error": "loading failed (HTTP 403)"},
    )
    end_cb(end_ev)
    assert errors == ["loading failed (HTTP 403)"]
    backend.shutdown()


def test_main_window_youtube_async_load_and_stale_token(qapp, tmp_path, monkeypatch):
    from unittest.mock import patch
    from livedub.config import AppConfig
    from livedub.dub.stream import PlaybackStream, StreamManager
    from livedub.paths import AppPaths
    from livedub.ui.main_window import MainWindow

    monkeypatch.setattr(StreamManager, "needs_extraction", classmethod(lambda cls, u: "youtube.com" in u))

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    with patch("livedub.ui.main_window.run_in_thread") as mock_thread:
        win.open_sources([yt_url])
        assert win._current_source == yt_url
        assert win._resolving_stream is True
        mock_thread.assert_called_once()
        token = win._load_generation

    # Simulate stale resolution response -> ignored
    stale = PlaybackStream(source_url=yt_url, video_url="https://stale/url.m3u8", title="Stale")
    with patch.object(win.mpv, "load") as mock_load:
        win._on_stream_resolved(token - 1, yt_url, stale)
        mock_load.assert_not_called()

    # Simulate valid resolution response -> calls mpv.load while preserving _current_source
    resolved = PlaybackStream(
        source_url=yt_url,
        video_url="https://valid/1080.m3u8",
        audio_url="https://valid/audio.webm",
        title="Never Gonna Give You Up",
        http_headers={"Referer": "https://www.youtube.com/"},
    )
    with patch.object(win.mpv, "load") as mock_load:
        win._on_stream_resolved(token, yt_url, resolved)
        assert win._resolving_stream is False
        assert win._current_source == yt_url
        mock_load.assert_called_once_with(
            "https://valid/1080.m3u8",
            start_paused=False,
            start_pos=0.0,
            audio_url="https://valid/audio.webm",
            title="Never Gonna Give You Up",
            http_headers={"Referer": "https://www.youtube.com/"},
        )
    win.close()


def test_settings_dialog_apply_button_dirty_state(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.dub.tts import VoiceInfo

    paths = AppPaths(config_override=tmp_path / "cfg_apply.json")
    cfg = AppConfig()
    cache = MagicMock(spec=CacheManager)
    cache.cache_dir = tmp_path / "cache"
    cache.get_cache_size_bytes.return_value = 0
    model_mgr = MagicMock(spec=ModelManager)
    model_mgr.is_installed.return_value = False
    model_mgr.get_status.return_value = "not_installed"
    tts = MagicMock(spec=EdgeTTSProvider)
    dub_player = MagicMock(spec=DubAudioPlayer)

    with patch("livedub.ui.settings_dialog.run_in_thread"):
        dlg = SettingsDialog(
            cfg=cfg,
            paths=paths,
            cache=cache,
            model_manager=model_mgr,
            tts=tts,
            dub_player=dub_player,
            audio_devices=[],
        )

    applied_configs: list[AppConfig] = []
    dlg.settings_applied.connect(applied_configs.append)

    # 1. Initially no changes -> Apply must be disabled
    assert dlg._btn_apply.isEnabled() is False

    # 2. Async voices arriving for initial saved voice must keep Apply disabled
    dlg._on_voices_loaded(
        [
            VoiceInfo(
                short_name=cfg.tts.voice,
                locale="bn-BD",
                gender="Female",
                friendly_name="Nabanita",
            ),
            VoiceInfo(
                short_name="bn-BD-PradeepNeural",
                locale="bn-BD",
                gender="Male",
                friendly_name="Pradeep",
            ),
        ]
    )
    assert dlg._btn_apply.isEnabled() is False

    # 3. Preview text edit is transient and must not enable Apply
    dlg.ed_preview.setText("Temporary preview text")
    assert dlg._btn_apply.isEnabled() is False

    # 4. Modifying a setting enables Apply; reverting disables it again
    orig_vol = dlg.spn_player_vol.value()
    dlg.spn_player_vol.setValue(orig_vol + 5)
    assert dlg._btn_apply.isEnabled() is True

    dlg.spn_player_vol.setValue(orig_vol)
    assert dlg._btn_apply.isEnabled() is False

    # 5. Also verify text/combo/checkbox/slider/shortcut edits enable Apply, and clicking Apply disables it
    dlg.spn_player_vol.setValue(min(130, orig_vol + 10))
    dlg.chk_resume.setChecked(not dlg.chk_resume.isChecked())
    assert dlg._btn_apply.isEnabled() is True

    dlg._btn_apply.click()
    assert len(applied_configs) == 1
    assert applied_configs[0].player.volume == min(130, orig_vol + 10)
    assert dlg._btn_apply.isEnabled() is False

    # 6. A new edit after Apply re-enables Apply
    dlg.sld_rate.setValue(15)
    assert dlg._btn_apply.isEnabled() is True

    # 7. Clicking Apply applies the new change and disables Apply again
    dlg._btn_apply.click()
    assert len(applied_configs) == 2
    assert applied_configs[1].tts.rate == "+15%"
    assert dlg._btn_apply.isEnabled() is False

    # 8. Shortcut conflict prevents Apply from succeeding or clearing dirty state
    keys = list(dlg._shortcut_edits.keys())
    if len(keys) >= 2:
        seq0 = dlg._shortcut_edits[keys[0]].keySequence()
        dlg._shortcut_edits[keys[1]].setKeySequence(seq0)
        assert dlg._btn_apply.isEnabled() is True
        with patch("livedub.ui.settings_dialog.QMessageBox.warning") as mock_warn:
            dlg._btn_apply.click()
            mock_warn.assert_called_once()
        assert len(applied_configs) == 2
        assert dlg._btn_apply.isEnabled() is True

    dlg.close()


def test_main_window_same_language_unmutes_and_resolving_dub_toggle(qapp, tmp_path, monkeypatch):
    from unittest.mock import patch
    from livedub.config import AppConfig
    from livedub.dub.stream import StreamManager
    from livedub.paths import AppPaths
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = True
    cfg.dub.privacy_acknowledged = True
    cfg.player.volume = 85
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg_yt_dub.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=False, initial_files=[])

    # Simulate same_language_detected (e.g. Bangla YouTube video when target=bn)
    win.mpv.set_mute(True)
    win.mpv.set_volume(0.0)
    with patch.object(win.sync, "stop") as mock_stop, patch.object(win.mpv, "play") as mock_play:
        win._on_same_language_detected("Bengali")
        mock_stop.assert_called_once()
        mock_play.assert_called_once()
    assert win.mpv.is_muted() is False
    assert win.mpv.get_volume() == 85.0

    # Enabling dub while stream URL is still resolving marks _dub_starting_for_file without "no audio track"
    win.cfg.dub.enabled = False
    monkeypatch.setattr(StreamManager, "needs_extraction", classmethod(lambda cls, u: True))
    with patch.object(win.model_manager, "is_installed", return_value=True), patch("livedub.ui.main_window.run_in_thread"):
        win.open_sources(["https://youtu.be/aircAruvnKk"])
        assert win._resolving_stream is True
        win.action_toggle_dub()
        assert win.cfg.dub.enabled is True
        assert win._dub_starting_for_file is True

    win.close()


def test_light_mode_model_manager_chips_icons_and_dub_chip(qapp, tmp_path: Path):
    from livedub.ui.dub_status_chip import DubStatusChip
    from livedub.ui.icons import make_icon
    from livedub.ui.model_manager_dialog import ModelManagerDialog, _chip_stylesheet
    from livedub.ui.theme import apply_theme

    apply_theme(qapp, "light", "en")
    for icon_name in ("download", "trash", "folder", "close"):
        assert not make_icon(icon_name, "#1e293b", 15).isNull()

    # In Light Mode, "Not installed" badge must use light background + dark legible text (never dark charcoal #2b303b)
    not_inst_css = _chip_stylesheet("not_installed")
    assert "#2b303b" not in not_inst_css
    assert "color:" in not_inst_css and "background-color:" in not_inst_css

    mm = MagicMock(spec=ModelManager)
    mm.get_status.side_effect = lambda mid, *a: "installed" if "whisper" in mid else "not_installed"
    mm.is_installed.side_effect = lambda mid, *a: "whisper" in mid
    mm.get_task.return_value = None
    mm.get_model_dir.return_value = tmp_path

    cfg = AppConfig()
    cfg.ui.theme = "light"
    dlg = ModelManagerDialog(mm, cfg, banner_msg="Need model")
    row_not_inst = dlg.widget._rows[1]
    assert "#2b303b" not in row_not_inst.status_chip.styleSheet()
    assert not row_not_inst.btn_download.icon().isNull()
    assert not row_not_inst.btn_open.icon().isNull()

    chip = DubStatusChip()
    chip.set_dark_mode(False)
    chip.set_state("off")
    assert "#e2e8f0" in chip.styleSheet()
    assert "#475569" in chip.styleSheet()
    dlg.close()

    # Verify Dark Mode switching updates styles cleanly
    apply_theme(qapp, "dark", "en")
    dlg.widget.refresh_theme()
    assert "#1e2533" in row_not_inst.status_chip.styleSheet()


def test_play_button_disabled_when_no_video_loaded(qapp, tmp_path: Path, monkeypatch):
    from unittest.mock import patch
    from livedub.config import AppConfig
    from livedub.dub.stream import StreamManager
    from livedub.paths import AppPaths
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg_idle_play.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    # 1. Idle state at startup: Play button must be disabled and paused=True (Play icon)
    assert win.control_bar.btn_play.isEnabled() is False
    assert win.control_bar._paused is True

    # Clicking disabled button, toggling play/pause (Spacebar), or stray unpause events must do nothing
    with patch.object(win.mpv, "toggle_pause") as mock_toggle:
        win.control_bar.btn_play.click()
        win.action_toggle_play_pause()
        mock_toggle.assert_not_called()
    win._on_pause_changed(False)
    assert win.control_bar._paused is True
    assert win.control_bar.btn_play.isEnabled() is False

    # 2. Loading a local video enables Play button and allows toggle_play_pause
    sample = tmp_path / "demo.mp4"
    sample.write_bytes(b"\x00" * 16)
    with patch.object(win.mpv, "load"):
        win.open_sources([str(sample)])
    assert win._current_source == str(sample)
    assert win.control_bar.btn_play.isEnabled() is True

    with patch.object(win.mpv, "toggle_pause") as mock_toggle:
        win.action_toggle_play_pause()
        mock_toggle.assert_called_once()

    # 3. Stopping video disables Play button and resets icon/time
    win.control_bar.set_paused(False)
    win.action_stop()
    assert win._current_source == ""
    assert win.control_bar.btn_play.isEnabled() is False
    assert win.control_bar._paused is True

    # 4. While resolving a stream URL and on stream failure, Play remains disabled
    monkeypatch.setattr(StreamManager, "needs_extraction", classmethod(lambda cls, u: True))
    with patch("livedub.ui.main_window.run_in_thread"):
        win.open_sources(["https://youtu.be/aircAruvnKk"])
    assert win._resolving_stream is True
    assert win.control_bar.btn_play.isEnabled() is False
    with patch.object(win.mpv, "toggle_pause") as mock_toggle:
        win.action_toggle_play_pause()
        mock_toggle.assert_not_called()

    win._on_stream_resolved(win._load_generation, "https://youtu.be/aircAruvnKk", RuntimeError("boom"))
    assert win._current_source == ""
    assert win.control_bar.btn_play.isEnabled() is False
    assert win.control_bar._paused is True

    win.close()


def test_seek_relative_exact_single_tap_and_consecutive_virtual_target(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg_seek_single.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    # Idle: no media loaded -> seek_relative is ignored
    with patch.object(win.mpv, "seek") as mock_seek:
        win.seek_relative(5.0)
        mock_seek.assert_not_called()

    sample = tmp_path / "clip.mp4"
    sample.write_bytes(b"\x00" * 16)
    win._current_source = str(sample)
    win._current_duration = 120.0
    win.control_bar.set_duration(120.0)
    win.mpv._time_pos = 10.0

    with patch.object(win.mpv, "seek") as mock_seek:
        win.seek_relative(5.0)
        mock_seek.assert_called_once_with(15.0, relative=False, precision="exact")
        assert win.control_bar._pos == 15.0

        # Simulate a second tap after >= 150ms BEFORE libmpv updates mpv._time_pos (still 10.0)
        win._last_seek_input_ts -= 0.25
        win.seek_relative(5.0)
        assert mock_seek.call_count == 2
        assert mock_seek.call_args_list[-1].args == (20.0,)
        assert mock_seek.call_args_list[-1].kwargs == {"relative": False, "precision": "exact"}
        assert win.control_bar._pos == 20.0

        # SeekBar drag / seek_to resets virtual target and seeks exact
        win.seek_to(45.0)
        assert mock_seek.call_args_list[-1].args == (45.0,)
        assert mock_seek.call_args_list[-1].kwargs == {"relative": False, "precision": "exact"}

    win.close()


def test_seek_relative_held_arrow_coalescing_and_exact_settle(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg_seek_hold.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    sample = tmp_path / "long_clip.mp4"
    sample.write_bytes(b"\x00" * 16)
    win._current_source = str(sample)
    win._current_duration = 300.0
    win.control_bar.set_duration(300.0)
    win.mpv._time_pos = 20.0

    with patch.object(win.mpv, "seek") as mock_seek:
        # 30 rapid repeats as when holding the Right arrow key
        for _ in range(30):
            win.seek_relative(5.0)

        assert win._seek_scrubbing is True
        assert win.control_bar._pos == 170.0
        assert mock_seek.call_count <= 3, "Held key repeats must coalesce instead of issuing 30 seeks"

        # When key is released and settle timer fires, one final exact seek lands at 170.0s
        win._settle_pending_seek()
        assert win._seek_scrubbing is False
        assert mock_seek.call_args_list[-1].args == (170.0,)
        assert mock_seek.call_args_list[-1].kwargs == {"relative": False, "precision": "exact"}

    win.close()


def test_lazy_dub_audio_player_defers_mpv_until_play(monkeypatch):
    import mpv as real_mpv

    created: list[dict] = []

    class _FakeMpv:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.volume = 100
            self.mute = False
            self.audio_device = "auto"
            self.speed = 1.0
            self.pause = False
            self.loadfile_calls: list[tuple[str, str]] = []
            self.terminated = False

        def event_callback(self, _name):
            return lambda fn: fn

        def loadfile(self, path: str, mode: str) -> None:
            self.loadfile_calls.append((path, mode))

        def command(self, *_args) -> None:
            pass

        def terminate(self) -> None:
            self.terminated = True

    monkeypatch.setattr(real_mpv, "MPV", _FakeMpv)

    player = DubAudioPlayer()
    assert player._mpv is None
    assert created == []

    # Configuration and idle lifecycle methods must NOT eagerly spawn libmpv
    player.set_volume(88)
    player.set_mute(True)
    player.set_device("pulse/test")
    player.pause()
    player.resume()
    player.stop()
    assert player._mpv is None
    assert created == []

    # First real play() creates and configures the headless instance lazily
    player.play(42, Path("/tmp/dub_clip.mp3"), tempo=1.25, volume=92)
    assert len(created) == 1
    assert player._mpv is not None
    assert player._mpv.volume == 92
    assert player._mpv.mute is True
    assert player._mpv.audio_device == "pulse/test"
    assert player._mpv.speed == 1.25
    assert player._mpv.loadfile_calls == [("/tmp/dub_clip.mp3", "replace")]

    inst = player._mpv
    player.shutdown()
    assert player._mpv is None
    assert inst.terminated is True


def test_mainwindow_settings_dialog_cached_reuse_and_scoped_filter(qapp, tmp_path: Path, monkeypatch):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    paths = AppPaths(config_override=tmp_path / "cfg_settings_reuse.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    # MainWindow should not install an app-wide event filter while in normal windowed mode
    assert win._fullscreen_filter_installed is False

    init_count = 0
    orig_init = SettingsDialog.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_count
        init_count += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(SettingsDialog, "__init__", _counting_init)
    monkeypatch.setattr(SettingsDialog, "exec", lambda self: 0)

    with patch("livedub.ui.settings_dialog.run_in_thread"):
        win.open_settings(tab=1)
        dlg1 = win._settings_dlg
        assert dlg1 is not None
        assert init_count == 1
        assert dlg1.tabs.currentIndex() == 1

        # Dirty an unapplied widget as if user cancelled after making a temporary edit
        dlg1.spn_player_vol.setValue(min(130, cfg.player.volume + 10))
        assert dlg1._btn_apply.isEnabled() is True

        # Re-opening reuses the exact same dialog instance and restores clean state
        win.open_settings(tab=3)
        assert win._settings_dlg is dlg1
        assert init_count == 1
        assert dlg1.tabs.currentIndex() == 3
        assert dlg1.spn_player_vol.value() == cfg.player.volume
        assert dlg1._btn_apply.isEnabled() is False

        # Switching UI language forces a clean rebuild in the new language
        win.cfg.ui.language = "bn"
        win.open_settings(tab=0)
        assert win._settings_dlg is not dlg1
        assert init_count == 2

    win.close()


def test_eof_sets_play_resume_state_and_play_restarts_from_zero(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    cfg.player.autoplay_next = False
    paths = AppPaths(config_override=tmp_path / "cfg_eof.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    sample = tmp_path / "lesson.mp4"
    sample.write_bytes(b"\x00" * 16)
    win._current_source = str(sample)
    win._current_duration = 174.0
    win.control_bar.set_media_loaded(True)
    win.control_bar.set_duration(174.0)
    win.control_bar.set_paused(False)
    win.mpv._paused = False
    win.mpv._time_pos = 174.0
    win.mpv._eof_reached = True

    # 1. EOF reached -> video pauses cleanly and Play/Resume icon is shown (NOT Pause)
    win._on_eof()
    assert win.mpv.is_paused is True
    assert win.control_bar._paused is True

    # 2. Clicking Play / pressing Space at EOF seeks to 0.0 and resumes playback
    with patch.object(win.mpv, "seek") as mock_seek, patch.object(win.mpv, "play") as mock_play:
        win.action_toggle_play_pause()
        mock_seek.assert_called_once_with(0.0, relative=False, precision="exact")
        mock_play.assert_called_once()
        assert win.control_bar._paused is False

    # 3. With dubbing active, once dubbing finishes EOF (_on_dub_eof_completed), button also flips to Play
    win.sync._active = True
    win.sync._eof_pending = False
    win.control_bar.set_paused(False)
    win.mpv._paused = False
    win.mpv._eof_reached = True
    win._on_dub_eof_completed()
    assert win.control_bar._paused is True

    win.close()


def test_seek_relative_clamps_at_eof_and_zero_without_accumulating_or_buffering(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg_seek_eof.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    sample = tmp_path / "eof_clip.mp4"
    sample.write_bytes(b"\x00" * 16)
    win._current_source = str(sample)
    win._current_duration = 174.0
    win.control_bar.set_media_loaded(True)
    win.control_bar.set_duration(174.0)
    win.mpv._time_pos = 174.0
    win.mpv._eof_reached = True

    # Holding Right arrow at EOF must NOT accumulate (+905s), must NOT seek, must NOT trigger dub buffering
    with patch.object(win.mpv, "seek") as mock_seek, patch.object(win, "_notify_dub_seek") as mock_dub:
        for _ in range(25):
            win.seek_relative(5.0)
        mock_seek.assert_not_called()
        mock_dub.assert_not_called()
        assert win.video_widget.osd_badge.isVisible() is False

    # Pressing Left arrow at EOF cleanly steps backward from duration
    with patch.object(win.mpv, "seek") as mock_seek:
        win.seek_relative(-5.0)
        mock_seek.assert_called_once_with(169.0, relative=False, precision="exact")
        assert win.control_bar._pos == 169.0

    # Holding Right arrow from 165s across 174s clamps accumulated OSD delta to +9s (never +100s)
    win._reset_seek_state()
    win.mpv._eof_reached = False
    win.mpv._time_pos = 165.0
    win._last_seek_input_ts = 0.0
    with patch.object(win.mpv, "seek"):
        for _ in range(20):
            win.seek_relative(5.0)
    assert win._seek_osd_accum == 9.0
    assert win.video_widget.osd_label.text() == "+9s"
    assert win.video_widget._osd_detail_lbl.text() == "02:54"

    # At 0.0s, holding Left arrow must NOT accumulate or dispatch seeks
    win._reset_seek_state()
    win.video_widget.osd_badge.hide()
    win.mpv._time_pos = 0.0
    with patch.object(win.mpv, "seek") as mock_seek:
        for _ in range(10):
            win.seek_relative(-5.0)
        mock_seek.assert_not_called()
        assert win.video_widget.osd_badge.isVisible() is False

    win.close()


def test_professional_vector_osd_badge_has_svg_icon_and_no_emojis(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    paths = AppPaths(config_override=tmp_path / "cfg_osd.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    sample = tmp_path / "osd_clip.mp4"
    sample.write_bytes(b"\x00" * 16)
    win._current_source = str(sample)
    win._current_duration = 200.0
    win.mpv._time_pos = 50.0
    win._last_seek_input_ts = 0.0

    emojis = ("⏩", "⏪", "🔊", "🔇", "⚡", "↺")
    with patch.object(win.mpv, "seek"):
        win.seek_relative(5.0)
        assert win.video_widget.osd_badge.isHidden() is False
        assert not win.video_widget._osd_icon_lbl.pixmap().isNull()
        assert win.video_widget.osd_label.text() == "+5s"
        assert not any(e in win.video_widget.osd_label.text() for e in emojis)

        win.adjust_volume(5)
        assert not win.video_widget._osd_icon_lbl.pixmap().isNull()
        assert win.video_widget.osd_label.text().endswith("%")
        assert not any(e in win.video_widget.osd_label.text() for e in emojis)

        win.action_toggle_mute()
        assert win.video_widget.osd_label.text() == "Muted"
        assert not win.video_widget._osd_icon_lbl.pixmap().isNull()

        win.set_playback_speed(1.5)
        assert win.video_widget.osd_label.text() == "1.5×"
        assert not win.video_widget._osd_icon_lbl.pixmap().isNull()

        win.action_replay_sentence()
        assert win.video_widget.osd_label.text() == "Replay Sentence"
        assert not win.video_widget._osd_icon_lbl.pixmap().isNull()

    win.close()


def test_single_instance_ipc_handoff_replaces_video_and_normalizes_uris(qapp, tmp_path: Path):
    import uuid
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow
    from livedub.utils.single_instance import SingleInstanceManager, normalize_open_args

    # 1. Verify URI and relative path normalization across Linux/Windows/macOS formats
    rel_file = tmp_path / "folder" / "video 1.mp4"
    rel_file.parent.mkdir(parents=True, exist_ok=True)
    rel_file.write_bytes(b"0")
    normalized = normalize_open_args(
        [
            "folder/video 1.mp4",
            f"file://{tmp_path}/My%20Lesson.mp4",
            "https://www.youtube.com/watch?v=abc123",
        ],
        cwd=tmp_path,
    )
    assert normalized[0] == str(rel_file.resolve())
    assert normalized[1].endswith("My Lesson.mp4")
    assert normalized[2] == "https://www.youtube.com/watch?v=abc123"

    # 2. Verify live QLocalServer/QLocalSocket handoff replaces playing video in the SAME window
    srv_name = f"kovence-test-{uuid.uuid4().hex[:12]}"
    primary = SingleInstanceManager(srv_name)
    secondary = SingleInstanceManager(srv_name)
    assert primary.start_server() is True

    cfg = AppConfig()
    cfg.dub.enabled = False
    cfg.player.resume_position = False
    paths = AppPaths(config_override=tmp_path / "cfg_single_inst.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])

    v1 = tmp_path / "first.mp4"
    v2 = tmp_path / "second.mp4"
    v1.write_bytes(b"\x00" * 16)
    v2.write_bytes(b"\x00" * 16)

    received: list[list[str]] = []
    primary.message_received.connect(lambda items: (received.append(items), win.open_external_sources(items)))

    try:
        with patch.object(win.mpv, "load") as mock_load:
            win.open_sources([str(v1)])
            assert win._current_source == str(v1)
            assert win.playlist_panel.list_widget.count() == 1

            # Simulate second process launched from file manager with v2
            import threading

            send_ok: list[bool] = []

            def _send() -> None:
                send_ok.append(secondary.try_send_to_existing([str(v2)], timeout_ms=2000))

            t = threading.Thread(target=_send)
            t.start()
            for _ in range(80):
                qapp.processEvents()
                if not t.is_alive() and received:
                    break
                import time
                time.sleep(0.01)
            t.join(timeout=2.0)

            assert send_ok == [True]
            assert received == [[str(v2)]]
            # Previous video replaced cleanly in the SAME window & playlist
            assert win._current_source == str(v2)
            assert win.playlist_panel.list_widget.count() == 1
            assert mock_load.call_count == 2
    finally:
        primary.stop()
        secondary.stop()
        win.close()
        qapp.processEvents()


def test_windows_fullscreen_smooth_exit_border_hint_and_deferred_mouse_toggle(qapp, tmp_path: Path, monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow
    from livedub.utils.win_shell import set_windows_fullscreen_border_hint

    # 1. Verify Windows border hint sets WS_BORDER + DWMWA_COLOR_NONE on enter and restores default on exit
    style_state = {"val": 0x10000000}
    set_pos_calls: list[int] = []
    dwm_colors: list[int] = []

    class _GetLong:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, _idx):
            return style_state["val"]

    class _SetLong:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, _idx, val):
            prev = style_state["val"]
            style_state["val"] = int(val)
            return prev

    class _SetPos:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, _ins, _x, _y, _cx, _cy, flags):
            set_pos_calls.append(int(flags))
            return 1

    class _DwmSetAttr:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, attr, val_ptr, _size):
            assert attr == 34
            val = ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value
            dwm_colors.append(int(val))
            return 0

    fake_windll = SimpleNamespace(
        user32=SimpleNamespace(
            GetWindowLongPtrW=_GetLong(),
            SetWindowLongPtrW=_SetLong(),
            SetWindowPos=_SetPos(),
        ),
        dwmapi=SimpleNamespace(DwmSetWindowAttribute=_DwmSetAttr()),
    )

    # Non-Windows is a clean no-op
    monkeypatch.setattr("sys.platform", "linux")
    assert set_windows_fullscreen_border_hint(12345, True) is False

    # Windows enter + exit applies borderless DWM composition hint cleanly
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    assert set_windows_fullscreen_border_hint(12345, True) is True
    assert bool(style_state["val"] & 0x00800000) is True
    assert len(set_pos_calls) == 1
    assert dwm_colors[-1] == 0xFFFFFFFE

    assert set_windows_fullscreen_border_hint(12345, False) is True
    assert dwm_colors[-1] == 0xFFFFFFFF

    # 2. Verify mouse-triggered toggle defers cleanly on Windows and exits fullscreen in one atomic pass
    #    WITHOUT mutating native Win32 GWL_STYLE / SWP_FRAMECHANGED behind Qt6's back.
    monkeypatch.setattr("sys.platform", "linux")
    paths = AppPaths(config_override=tmp_path / "cfg_win_fs.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.show()
    assert win.video_widget.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent) is True

    monkeypatch.setattr("sys.platform", "win32")
    with patch("livedub.utils.win_shell.set_windows_fullscreen_border_hint") as mock_hint:
        win.action_toggle_fullscreen()
        assert win.isFullScreen() is True
        mock_hint.assert_not_called()

        # Simulate Windows mouse click while LeftButton is already released -> defers to next tick
        monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.MouseButton.NoButton))
        win._toggle_fullscreen_from_mouse()
        assert win._fullscreen_mouse_pending is True
        assert win.isFullScreen() is True  # did NOT shrink synchronously mid-mouse-event

        for _ in range(10):
            qapp.processEvents()
            if not win.isFullScreen():
                break

        assert win.isFullScreen() is False
        assert win.updatesEnabled() is True
        assert win.menuBar().isVisible() is True
        assert win.status_bar.isVisible() is True
        mock_hint.assert_not_called()

    win.close()


def test_multimonitor_intelligent_screen_resolution_and_clamping():
    from PySide6.QtCore import QPoint, QRect
    from livedub.config import WindowConfig
    from livedub.utils.window_placement import compute_restored_rect, resolve_target_screen

    class _FakeScreen:
        def __init__(self, name: str, serial: str, manufacturer: str, model: str, geom: QRect, avail: QRect | None = None):
            self._name = name
            self._serial = serial
            self._manufacturer = manufacturer
            self._model = model
            self._geom = geom
            self._avail = avail or geom

        def name(self) -> str:
            return self._name

        def serialNumber(self) -> str:
            return self._serial

        def manufacturer(self) -> str:
            return self._manufacturer

        def model(self) -> str:
            return self._model

        def geometry(self) -> QRect:
            return self._geom

        def availableGeometry(self) -> QRect:
            return self._avail

    s1 = _FakeScreen("\\\\.\\DISPLAY1", "SER-LAPTOP", "BOE", "Panel", QRect(0, 0, 1920, 1080), QRect(0, 0, 1920, 1040))
    s2 = _FakeScreen("\\\\.\\DISPLAY2", "SER-DELL-27", "Dell", "U2720Q", QRect(1920, 0, 2560, 1440), QRect(1920, 0, 2560, 1400))
    s_left = _FakeScreen("HDMI-1", "", "LG", "24MP", QRect(-1920, 0, 1920, 1080), QRect(-1920, 0, 1920, 1040))

    # 1. Hardware serial match survives Windows DISPLAY1 <-> DISPLAY2 renumbering!
    s2_renumbered = _FakeScreen("\\\\.\\DISPLAY1", "SER-DELL-27", "Dell", "U2720Q", QRect(1920, 0, 2560, 1440), QRect(1920, 0, 2560, 1400))
    s1_renumbered = _FakeScreen("\\\\.\\DISPLAY2", "SER-LAPTOP", "BOE", "Panel", QRect(0, 0, 1920, 1080), QRect(0, 0, 1920, 1040))
    wcfg = WindowConfig(
        remember_geometry=True,
        screen_name="\\\\.\\DISPLAY2",
        screen_serial="SER-DELL-27",
        screen_model="Dell U2720Q",
        screen_geometry=[1920, 0, 2560, 1440],
        window_rect=[2100, 120, 1280, 760],
    )
    chosen, matched = resolve_target_screen([s1_renumbered, s2_renumbered], wcfg, primary_screen=s1_renumbered)
    assert chosen is s2_renumbered
    assert matched is True
    rect = compute_restored_rect(chosen, wcfg.window_rect, wcfg.screen_geometry, matched_saved=True)
    assert rect == QRect(2100, 120, 1280, 760)

    # 2. Negative-coordinate left monitor matched by output name when serial is blank (Linux/macOS)
    wcfg_left = WindowConfig(
        remember_geometry=True,
        screen_name="HDMI-1",
        screen_serial="",
        screen_geometry=[-1920, 0, 1920, 1080],
        window_rect=[-1700, 80, 1200, 700],
    )
    chosen_l, matched_l = resolve_target_screen([s1, s_left], wcfg_left, primary_screen=s1)
    assert chosen_l is s_left
    assert matched_l is True
    rect_l = compute_restored_rect(chosen_l, wcfg_left.window_rect, wcfg_left.screen_geometry, matched_saved=True)
    assert rect_l == QRect(-1700, 80, 1200, 700)

    # 3. Monitor moved from right (+1920) to left (-2560): preserves relative offset inside monitor!
    s2_moved_left = _FakeScreen("DP-2", "SER-DELL-27", "Dell", "U2720Q", QRect(-2560, 0, 2560, 1440), QRect(-2560, 0, 2560, 1400))
    chosen_m, matched_m = resolve_target_screen([s1, s2_moved_left], wcfg, primary_screen=s1)
    assert chosen_m is s2_moved_left and matched_m is True
    rect_m = compute_restored_rect(chosen_m, wcfg.window_rect, wcfg.screen_geometry, matched_saved=True)
    assert s2_moved_left.availableGeometry().contains(rect_m)
    assert rect_m.width() == 1280 and rect_m.height() == 760

    # 4. Saved monitor disconnected -> intelligently opens centered on cursor's active monitor & clamps oversized window!
    wcfg_unplugged = WindowConfig(
        remember_geometry=True,
        screen_name="DP-99",
        screen_serial="UNPLUGGED-4K",
        screen_model="Samsung 4K",
        screen_geometry=[3840, 0, 3840, 2160],
        window_rect=[4000, 100, 2400, 1400],
    )
    chosen_fb, matched_fb = resolve_target_screen(
        [s1, s2], wcfg_unplugged, cursor_pos=QPoint(2200, 500), primary_screen=s1
    )
    assert chosen_fb is s2
    assert matched_fb is False
    rect_fb = compute_restored_rect(chosen_fb, wcfg_unplugged.window_rect, wcfg_unplugged.screen_geometry, matched_saved=False)
    assert s2.availableGeometry().contains(rect_fb)

    # Oversized 4K window clamped safely onto smaller 1920x1040 laptop monitor
    rect_small = compute_restored_rect(s1, wcfg_unplugged.window_rect, wcfg_unplugged.screen_geometry, matched_saved=False)
    assert rect_small.width() <= 1920 and rect_small.height() <= 1040
    assert s1.availableGeometry().contains(rect_small)


def test_mainwindow_remembers_monitor_across_close_even_in_fullscreen(qapp, tmp_path: Path):
    from livedub.config import load_config
    from livedub.ui.main_window import MainWindow

    cfg_path = tmp_path / "cfg_monitor_persist.json"
    paths = AppPaths(config_override=cfg_path)
    cfg = AppConfig()
    cfg.window.remember_geometry = True

    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    win.show()
    win.resize(1200, 720)
    win.action_toggle_fullscreen()
    assert win.isFullScreen() is True

    # Closing while still in fullscreen must STILL persist monitor + normal window_rect!
    win.close()

    reloaded = load_config(cfg_path)
    assert len(reloaded.window.window_rect) == 4
    assert reloaded.window.window_rect[2] >= 720
    assert reloaded.window.window_rect[3] >= 480
    assert len(reloaded.window.screen_geometry) == 4


def test_unified_kovence_orange_palette_has_no_clashing_blue_accents(qapp):
    from PySide6.QtGui import QPalette
    from livedub.ui.control_bar import ControlBar
    from livedub.ui.dub_status_chip import DubStatusChip
    from livedub.ui.loading_overlay import LoadingOverlay
    from livedub.ui.theme import DARK_QSS, LIGHT_QSS, _build_palette

    clashing_blues = ("#2563eb", "#3b82f6", "#60a5fa", "#1d4ed8", "#1e3a8a", "#dbeafe", "37, 99, 235", "59, 130, 246")
    for qss in (DARK_QSS, LIGHT_QSS):
        for blue in clashing_blues:
            assert blue not in qss.lower(), f"Found clashing blue {blue} in stylesheet"
        assert "#ea580c" in qss.lower()
        assert "QProgressBar::chunk" in qss

    # QPalette highlight matches brand orange in both modes
    assert _build_palette(True).color(QPalette.ColorRole.Highlight).name().lower() == "#ea580c"
    assert _build_palette(False).color(QPalette.ColorRole.Highlight).name().lower() == "#ea580c"

    # ControlBar Enable Dubbing button, DubStatusChip loading state, LoadingOverlay use brand orange
    bar = ControlBar()
    bar.set_dub_enabled(False)
    for blue in clashing_blues:
        assert blue not in bar.btn_dub_toggle.styleSheet().lower()
    assert "#f97316" in bar.btn_dub_toggle.styleSheet().lower() or "#ea580c" in bar.btn_dub_toggle.styleSheet().lower()

    chip = DubStatusChip()
    chip.set_state("loading")
    assert "#f97316" in chip.styleSheet().lower()

    ov = LoadingOverlay()
    assert "249, 115, 22" in ov.styleSheet()


def test_window_placement_handles_corrupt_rects_and_none_screen():
    from livedub.config import WindowConfig
    from livedub.utils.window_placement import compute_restored_rect

    # Must not crash when target_screen is None or config rects contain corrupt strings
    wcfg = WindowConfig(window_rect=["bad", 10, 800, 600], screen_geometry=["x", 0, 1920, 1080])  # type: ignore[list-item]
    rect = compute_restored_rect(None, wcfg.window_rect, wcfg.screen_geometry, matched_saved=True)
    assert rect.width() > 0 and rect.height() > 0


def test_playlist_shuffle_avoids_immediate_repeat_and_preserves_current_on_delete(qapp):
    from livedub.ui.playlist_panel import PlaylistPanel

    panel = PlaylistPanel()
    panel.add_items(["a.mp4", "b.mp4", "c.mp4"], play_first=True)
    assert panel._current_row == 0

    # Selecting "c.mp4" (row 2) and deleting leaves "a.mp4" as current row 0
    panel.list_widget.clearSelection()
    panel.list_widget.item(2).setSelected(True)
    panel.remove_selected()
    assert panel.list_widget.count() == 2
    assert panel._current_row == 0

    # Adding back third item and deleting row 0 shifts current row cleanly when row 1 is active
    panel.add_items(["c.mp4"], play_first=False)
    panel.set_current_source("b.mp4")
    assert panel._current_row == 1
    panel.list_widget.clearSelection()
    panel.list_widget.item(0).setSelected(True)
    panel.remove_selected()
    assert panel._current_row == 0  # "b.mp4" shifted from 1 -> 0

    # Shuffle with >1 items never picks current track twice in a row
    panel.set_shuffle_mode(True)
    for _ in range(10):
        prev = panel._current_row
        nxt_src = panel.next_source(auto_advance=True)
        assert nxt_src is not None
        assert panel._current_row != prev


def test_mainwindow_close_continues_teardown_on_save_error(qapp, tmp_path: Path, monkeypatch):
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "ro_cfg.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.show()

    monkeypatch.setattr("livedub.ui.main_window.save_config", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("read-only")))
    win.close()
    assert win.tts._closed is True


def test_checkbox_checked_renders_white_tick_and_combo_arrow(qapp):
    from PySide6.QtWidgets import QCheckBox, QComboBox
    from livedub.ui.theme import DARK_QSS, LIGHT_QSS, apply_theme

    for qss in (DARK_QSS, LIGHT_QSS):
        assert "checkbox_check_white.svg" in qss
        assert "QComboBox::down-arrow" in qss

    for mode in ("dark", "light"):
        apply_theme(qapp, mode, "en")
        chk = QCheckBox("Enabled option")
        chk.setChecked(True)
        chk.resize(180, 28)
        chk.show()
        qapp.processEvents()
        img = chk.grab().toImage()
        orange_px = 0
        white_tick_px = 0
        # Inspect indicator box area on the left side
        for y in range(img.height()):
            for x in range(min(26, img.width())):
                c = img.pixelColor(x, y)
                if c.red() > 210 and 70 <= c.green() <= 130 and c.blue() < 40:
                    orange_px += 1
                if c.red() > 235 and c.green() > 235 and c.blue() > 235:
                    white_tick_px += 1
        assert orange_px > 50
        assert white_tick_px >= 10
        chk.close()

        cb = QComboBox()
        cb.addItem("Test")
        assert "QComboBox::down-arrow" in qapp.styleSheet()
        cb.close()


def test_qt_message_filter_suppresses_wayland_and_opentype_spam_only():
    from livedub.__main__ import _apply_pre_qt_platform_fixes
    from livedub.app import _should_suppress_qt_message
    import os

    assert (
        _should_suppress_qt_message(
            "qt.qpa.wayland.textinput",
            "virtual void QtWaylandClient::QWaylandTextInputv3::disableSurface(wl_surface*) Trying to disable 0x2ee3da00 but 0x0 is focused",
        )
        is True
    )
    assert (
        _should_suppress_qt_message(
            "qt.text.font.db",
            'OpenType support missing for "Ubuntu Sans", script 12',
        )
        is True
    )
    # Real Qt warnings/errors must NOT be hidden
    assert _should_suppress_qt_message("qt.text.font.db", "Critical font database corruption") is False
    assert _should_suppress_qt_message("qt.qpa.wayland", "Fatal compositor protocol error") is False
    assert _should_suppress_qt_message("default", "Could not parse stylesheet of object") is False

    # Pre-Qt Linux platform fix sets Wayland textinput warning rule cleanly
    prev_rules = os.environ.get("QT_LOGGING_RULES")
    try:
        os.environ.pop("QT_LOGGING_RULES", None)
        if os.name != "nt":
            _apply_pre_qt_platform_fixes()
            if os.uname().sysname.lower() == "linux":
                assert "qt.qpa.wayland.textinput.warning=false" in os.environ.get("QT_LOGGING_RULES", "")
    finally:
        if prev_rules is None:
            os.environ.pop("QT_LOGGING_RULES", None)
        else:
            os.environ["QT_LOGGING_RULES"] = prev_rules


def test_settings_sync_tab_min_max_speed_controls_roundtrip(tmp_path):
    from unittest.mock import patch

    qapp = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    paths = MagicMock(spec=AppPaths)
    paths.default_screenshot_dir.return_value = tmp_path
    cache = MagicMock(spec=CacheManager)
    cache.cache_dir = tmp_path / "cache"
    cache.get_cache_size_bytes.return_value = 0
    model_mgr = MagicMock(spec=ModelManager)
    model_mgr.is_installed.return_value = False
    model_mgr.get_status.return_value = "not_installed"
    tts = MagicMock(spec=EdgeTTSProvider)
    dub_player = MagicMock(spec=DubAudioPlayer)

    with patch("livedub.ui.settings_dialog.run_in_thread"):
        dlg = SettingsDialog(
            cfg=cfg,
            paths=paths,
            cache=cache,
            model_manager=model_mgr,
            tts=tts,
            dub_player=dub_player,
            audio_devices=[],
        )

    assert dlg.spn_min_audio_speed.value() == pytest.approx(0.95)
    assert dlg.spn_max_audio_speed.value() == pytest.approx(1.40)
    assert dlg.spn_min_vid_speed.value() == pytest.approx(0.80)
    assert dlg.spn_max_vid_speed.value() == pytest.approx(1.50)
    assert dlg._btn_apply.isEnabled() is False

    applied: list[AppConfig] = []
    dlg.settings_applied.connect(applied.append)

    dlg.spn_min_audio_speed.setValue(0.90)
    dlg.spn_max_audio_speed.setValue(1.55)
    dlg.spn_min_vid_speed.setValue(0.75)
    dlg.spn_max_vid_speed.setValue(1.80)
    assert dlg._btn_apply.isEnabled() is True

    dlg._on_apply()
    assert len(applied) == 1
    assert applied[0].dub.min_audio_speed == pytest.approx(0.90)
    assert applied[0].dub.max_audio_speed == pytest.approx(1.55)
    assert applied[0].dub.min_video_speed == pytest.approx(0.75)
    assert applied[0].dub.max_video_speed == pytest.approx(1.80)
    assert dlg._btn_apply.isEnabled() is False
    dlg.close()


def test_mainwindow_fast_close_and_async_audio_devices_update(qapp, tmp_path: Path):
    import time
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg_path = tmp_path / "cfg_fast_close.json"
    paths = AppPaths(config_override=cfg_path)
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.show()

    # Fast close should complete well under 0.5s (vs old 2.0s EdgeTTS deadlock)
    t0 = time.monotonic()
    win.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.50
    assert win.tts._closed is True

    # SettingsDialog async audio-device update preserves clean baseline & dirty user edits
    cfg = AppConfig()
    dlg = SettingsDialog(
        cfg=cfg,
        paths=paths,
        cache=win.cache,
        model_manager=win.model_manager,
        tts=EdgeTTSProvider(concurrency=1),
        dub_player=DubAudioPlayer(),
        audio_devices=[],
    )
    try:
        assert dlg._btn_apply.isEnabled() is False
        dlg.update_audio_devices([{"name": "pulse/out1", "description": "Built-in Speaker"}])
        assert dlg.cmb_audio_dev.findData("pulse/out1") >= 0
        assert dlg._btn_apply.isEnabled() is False

        dlg.spn_player_vol.setValue(95)
        assert dlg._btn_apply.isEnabled() is True
        dlg.update_audio_devices([
            {"name": "pulse/out1", "description": "Built-in Speaker"},
            {"name": "alsa/hdmi", "description": "HDMI Out"},
        ])
        assert dlg.cmb_audio_dev.findData("alsa/hdmi") >= 0
        assert dlg._btn_apply.isEnabled() is True
    finally:
        dlg._tts.shutdown()
        dlg._dub_player.shutdown()
        dlg.close()


def test_settings_translate_fallback_controls_and_badge(qapp, tmp_path: Path):
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    paths = AppPaths(config_override=tmp_path / "cfg_tr_fallback.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    try:
        # Status badge reflects primary vs fallback vs Google cleanly
        win._on_translation_provider_changed("ai:ollama_cloud:gemma4:31b-cloud")
        assert "AI (gemma4:31b-cloud)" in win._translate_badge.text()

        win._on_translation_provider_changed("ai_fallback:groq:llama-3.3-70b-versatile")
        assert "Fallback (llama-3.3-70b-versatile)" in win._translate_badge.text()

        win._on_translation_provider_changed("google")
        assert "Google Translate" in win._translate_badge.text()

        with patch("livedub.ui.settings_dialog.run_in_thread"):
            dlg = SettingsDialog(
                cfg=cfg,
                paths=paths,
                cache=win.cache,
                model_manager=win.model_manager,
                tts=win.tts,
                dub_player=win.dub_player,
                audio_devices=[],
                initial_tab=6,
            )
        try:
            assert dlg.chk_ai_fallback_enabled.isChecked() is False
            assert dlg.ed_ai_fallback_model.isEnabled() is False
            assert dlg.spn_ai_recovery_s.value() == 45
            assert dlg._btn_apply.isEnabled() is False

            applied: list[AppConfig] = []
            dlg.settings_applied.connect(applied.append)

            dlg.chk_ai_fallback_enabled.setChecked(True)
            assert dlg.ed_ai_fallback_model.isEnabled() is True
            idx_groq = dlg.cmb_ai_fallback_preset.findData("groq")
            dlg.cmb_ai_fallback_preset.setCurrentIndex(idx_groq)
            dlg.ed_ai_fallback_api_key.setText("groq-fb-secret")
            dlg.spn_ai_recovery_s.setValue(60)
            assert dlg._btn_apply.isEnabled() is True

            dlg._on_apply()
            assert len(applied) == 1
            tcfg = applied[0].translate
            assert tcfg.ai_fallback_enabled is True
            assert tcfg.ai_fallback_provider == "groq"
            assert "groq.com" in tcfg.ai_fallback_base_url
            assert tcfg.ai_fallback_model == "llama-3.3-70b-versatile"
            assert tcfg.ai_fallback_api_key == "groq-fb-secret"
            assert tcfg.ai_recovery_check_seconds == 60
            assert dlg._btn_apply.isEnabled() is False
        finally:
            dlg.close()
    finally:
        win.close()


def test_seek_bar_multi_interval_coverage_and_pregen_dub(qapp, tmp_path: Path):
    from livedub.dub.timeline import DubSegment
    from livedub.ui.main_window import MainWindow

    cfg = AppConfig()
    cfg.dub.enabled = False
    paths = AppPaths(config_override=tmp_path / "cfg_green_bar.json")
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True, initial_files=[])
    try:
        win._current_duration = 120.0
        win.control_bar.set_duration(120.0)
        sb = win.control_bar.seek_bar
        sb.resize(400, 22)

        # 1. Pre-generated .dub.opus fast-path must show full [0, 120] green even when sync.is_active is False
        win._using_pregenerated_opus = True
        win._refresh_dub_coverage_bar()
        assert sb._dub_active is True
        assert sb._dub_ready_ranges == [(0.0, 120.0)]

        # 2. Live multi-interval tracking reflects translated-only AND disjoint ready intervals behind/ahead of playhead
        win._using_pregenerated_opus = False
        win.sync._active = True
        clip = tmp_path / "r.mp3"
        clip.write_bytes(b"mp3")
        s_ready = DubSegment(
            id=1, src_start=60.0, src_end=90.0, src_text="later", dst_text="পরে",
            clip_path=clip, clip_duration=2.0, status="ready",
        )
        s_trans = DubSegment(
            id=2, src_start=92.0, src_end=110.0, src_text="next", dst_text="পরবর্তী",
            status="translated",
        )
        win.pipeline._coverage.add_interval(0.0, 20.0)
        win.timeline.add_segments([s_ready, s_trans])
        win._refresh_dub_coverage_bar()

        assert sb._dub_active is True
        assert sb._dub_ready_ranges == [(0.0, 20.0), (60.0, 90.0)]
        assert sb._dub_translated_ranges == [(92.0, 110.0)]

        # Render SeekBar widget to confirm green pixels exist on the [60..90s] region ahead of playhead
        sb.set_position(25.0)
        pm = sb.grab()
        img = pm.toImage()
        # Around x = 62% of width (~75s inside ready [60..90s]), green channel must exceed red & blue cleanly
        mid_x = int(img.width() * 0.62)
        c = img.pixelColor(mid_x, img.height() // 2)
        assert c.green() > c.red() + 40 and c.green() > c.blue() + 20

        # 3. Stopping clears dub coverage indicator cleanly
        win.sync._active = False
        win._refresh_dub_coverage_bar()
        assert sb._dub_active is False
        assert sb._dub_ready_ranges == []
    finally:
        win.close()


def test_about_dialog_contains_kovence_developer_and_website_links(qapp):
    from unittest.mock import patch
    from livedub.ui.dialogs import build_about_html, show_about_dialog

    html = build_about_html()
    assert "Developed by" in html
    assert 'href="https://kovence.com"' in html
    assert "<b>Kovence</b>" in html
    assert 'href="https://kovence-player.kovence.com"' in html
    assert "https://kovence-player.kovence.com" in html

    with patch("livedub.ui.dialogs.QMessageBox.about") as mock_about:
        show_about_dialog(None)
        mock_about.assert_called_once()
        assert mock_about.call_args.args[2] == html


def test_mainwindow_disable_dub_preserves_captions_and_coverage(qapp, tmp_path: Path):
    from livedub.dub.timeline import DubSegment
    from livedub.ui.main_window import MainWindow

    vid = tmp_path / "lesson_toggle.mp4"
    vid.write_bytes(b"video")

    paths = AppPaths(config_override=tmp_path / "cfg_keep_state.json")
    cfg = AppConfig()
    cfg.dub.privacy_acknowledged = True
    cfg.dub.show_dub_captions = True
    cfg.dub.show_source_captions = True
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    try:
        win._current_source = str(vid)
        win._current_duration = 120.0
        win.control_bar.set_duration(120.0)
        win.mpv.get_audio_tracks = MagicMock(return_value=[{"id": 1, "type": "audio", "external": False}])
        win.mpv.set_audio_track = MagicMock()
        win.mpv.set_mute = MagicMock()
        win.mpv.set_volume = MagicMock()
        win.mpv._time_pos = 5.0

        seg = DubSegment(
            id=win.timeline.allocate_id(),
            src_start=1.0,
            src_end=10.0,
            src_text="Hello lecture.",
            dst_text="হ্যালো লেকচার।",
            status="ready",
            clip_key="k_keep",
            clip_duration=3.0,
        )
        win.timeline.add_segments([seg])
        win.pipeline._file_path = str(vid)
        win.pipeline._state_owner_key = win.pipeline._compute_owner_key("fp_keep", 0)
        win.pipeline._file_fingerprint = "fp_keep"
        win.pipeline._duration = 120.0
        win.pipeline._coverage.add_interval(0.0, 10.0)
        win.pipeline._translated_coverage.add_interval(10.0, 18.0)

        win.cfg.dub.enabled = True
        win.control_bar.set_dub_enabled(True)
        win.sync._active = True

        # Disable Dubbing mid-playback
        win.action_toggle_dub()
        assert win.cfg.dub.enabled is False
        assert win.pipeline.has_preserved_state_for(str(vid)) is True
        assert win.control_bar.seek_bar._dub_active is True
        assert win.control_bar.seek_bar._dub_ready_ranges == [(0.0, 10.0)]

        # Playing forward while dubbing is OFF must STILL show Whisper/dub captions
        win._on_time_pos(5.0)
        assert "হ্যালো লেকচার।" in win.video_widget.caption_label.text()
        assert "Hello lecture." in win.video_widget.caption_label.text()
    finally:
        win.close()


def test_caption_label_dark_background_stays_legible_over_white_video(qapp):
    from PySide6.QtGui import QColor, QImage
    from livedub.ui.video_widget import VideoWidget

    vw = VideoWidget()
    try:
        vw.resize(640, 360)
        vw.set_caption("White screen readable subtitle")

        # Render caption_label directly onto a pure white canvas (#ffffff) and sample its scrim pixel
        lbl = vw.caption_label
        assert not lbl.isHidden()
        qapp.processEvents()
        canvas = QImage(lbl.size(), QImage.Format.Format_ARGB32)
        canvas.fill(QColor(255, 255, 255))
        lbl.render(canvas)
        bg_px = canvas.pixelColor(6, 6)
        # Dark scrim (alpha ~180/255 over white) yields dark slate luminance (< 105) for sharp text contrast
        assert bg_px.red() < 105 and bg_px.green() < 105 and bg_px.blue() < 105
    finally:
        vw.close()


def test_windows_fullscreen_exit_clears_stuck_popup_topmost_and_restores_maximized(qapp, tmp_path: Path, monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import patch
    from livedub.ui.main_window import MainWindow
    from livedub.utils.win_shell import set_windows_fullscreen_border_hint

    # 1. Native Win32 helper cleans up stuck WS_POPUP | WS_BORDER + WS_EX_TOPMOST on exit
    style_state = {-16: 0x90800000, -20: 0x00000008}  # WS_VISIBLE | WS_POPUP | WS_BORDER, WS_EX_TOPMOST
    set_pos_calls: list[tuple[int | None, int]] = []
    dwm_colors: list[int] = []

    class _GetLong:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, idx):
            return style_state.get(int(idx), 0)

    class _SetLong:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, idx, val):
            prev = style_state.get(int(idx), 0)
            style_state[int(idx)] = int(val)
            return prev

    class _SetPos:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, ins, _x, _y, _cx, _cy, flags):
            ins_val = int(ins.value) if getattr(ins, "value", None) is not None else None
            set_pos_calls.append((ins_val, int(flags)))
            return 1

    class _DwmSetAttr:
        argtypes = None
        restype = None

        def __call__(self, _hwnd, _attr, val_ptr, _size):
            val = ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value
            dwm_colors.append(int(val))
            return 0

    fake_windll = SimpleNamespace(
        user32=SimpleNamespace(
            GetWindowLongPtrW=_GetLong(),
            SetWindowLongPtrW=_SetLong(),
            SetWindowPos=_SetPos(),
        ),
        dwmapi=SimpleNamespace(DwmSetWindowAttribute=_DwmSetAttr()),
    )
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    assert set_windows_fullscreen_border_hint(999, False, always_on_top=False) is True
    assert bool(style_state[-16] & 0x80000000) is False  # WS_POPUP stripped
    assert (style_state[-16] & 0x00CF0000) == 0x00CF0000  # WS_OVERLAPPEDWINDOW restored
    assert set_pos_calls[-1][0] is not None  # HWND_NOTOPMOST used
    assert bool(set_pos_calls[-1][1] & 0x0020) is True  # SWP_FRAMECHANGED
    assert dwm_colors[-1] == 0xFFFFFFFF

    # 2. MainWindow maximized -> fullscreen -> exit on Windows transitions through showNormal() before showMaximized()
    monkeypatch.setattr("sys.platform", "linux")
    paths = AppPaths(config_override=tmp_path / "cfg_win_max_fs.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    win.showMaximized()

    monkeypatch.setattr("sys.platform", "win32")
    call_seq: list[str] = []
    orig_normal = win.showNormal
    orig_max = win.showMaximized

    def _rec_normal():
        call_seq.append("showNormal")
        return orig_normal()

    def _rec_max():
        call_seq.append("showMaximized")
        return orig_max()

    with (
        patch("livedub.utils.win_shell.set_windows_fullscreen_border_hint") as mock_hint,
        patch.object(win, "showNormal", side_effect=_rec_normal),
        patch.object(win, "showMaximized", side_effect=_rec_max),
        patch("livedub.ui.main_window.bring_windows_window_to_front"),
    ):
        win.action_toggle_fullscreen()
        assert win.isFullScreen() is True
        assert win._in_fullscreen is True

        # Even if updatesEnabled is checked mid/post exit, it stays True and exits cleanly via showNormal -> showMaximized
        win._exit_fullscreen()
        assert win.isFullScreen() is False
        assert win._in_fullscreen is False
        assert win.isMaximized() is True
        assert win.updatesEnabled() is True
        assert call_seq == ["showNormal", "showMaximized"]
        mock_hint.assert_not_called()

        # Simulate desynced state where _in_fullscreen=True even if isFullScreen() reads False
        win.menuBar().hide()
        win._in_fullscreen = True
        with patch.object(win, "isFullScreen", return_value=False):
            win._exit_fullscreen()
        assert win._in_fullscreen is False
        assert win.menuBar().isVisible() is True

    win.close()


def test_fullscreen_exit_via_escape_and_f_after_autohide_and_hover_guard(qapp, tmp_path: Path, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QDialog
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "cfg_fs_keys.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    try:
        win.show()
        win.action_toggle_fullscreen()
        assert win.isFullScreen() is True

        # 1. Hovering or pending mouse click must NOT hide control_bar
        monkeypatch.setattr(win.control_bar, "underMouse", lambda: True)
        win._hide_controls_in_fullscreen()
        assert win.control_bar.isVisible() is True

        # 2. Hiding controls while focused on btn_fullscreen transfers focus safely to video_widget
        monkeypatch.setattr(win.control_bar, "underMouse", lambda: False)
        win.control_bar.btn_fullscreen.setFocus()
        win._hide_controls_in_fullscreen()
        assert win.control_bar.isVisible() is False

        # 3. Modal widget open blocks Escape/F from exiting fullscreen underneath
        modal = QDialog(win)
        monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: modal))
        ev_esc_modal = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win.video_widget, ev_esc_modal) is False
        assert win.isFullScreen() is True

        # 4. Closing modal lets Esc exit cleanly via eventFilter even from a child control
        monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: None))
        ev_esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win.video_widget, ev_esc) is True
        assert win.isFullScreen() is False
        assert win._in_fullscreen is False

        # 5. Entering fullscreen again and pressing configured F exits cleanly via eventFilter (without toggling back)
        win.action_toggle_fullscreen()
        assert win.isFullScreen() is True
        ev_f = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win.control_bar.btn_fullscreen, ev_f) is True
        assert win.isFullScreen() is False
        assert win._in_fullscreen is False
    finally:
        win.close()


def test_mainwindow_invalidates_corrupt_pregenerated_opus_for_healing(qapp, tmp_path: Path, monkeypatch):
    """Fast-path must unlink stale .dub.opus and invoke live healing when cache clips are corrupt."""
    from livedub.dub.audio_export import dub_audio_sidecar_path
    from livedub.dub.pipeline import DubPipeline
    from livedub.ui.main_window import MainWindow

    video = tmp_path / "lesson.mp4"
    video.write_bytes(b"video")
    opus = dub_audio_sidecar_path(str(video))
    sidecar = DubPipeline._dub_sidecar_path(str(video))
    assert opus is not None and sidecar is not None
    opus.write_bytes(b"OggS-stale-opus")
    sidecar.write_text(
        '{"version": 3, "target_language": "bn", "complete": true, "duration": 60.0, '
        '"segments": [{"src_start": 0.0, "src_end": 5.0, "src_text": "Hi", "dst_text": "হাই"}]}',
        encoding="utf-8",
    )

    paths = AppPaths(config_override=tmp_path / "cfg_heal.json")
    cfg = AppConfig()
    cfg.dub.enabled = True
    cfg.dub.target_language = "bn"
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    started: list[tuple[str, float, int]] = []
    try:
        win.cfg.dub.enabled = True
        win._current_source = str(video)
        win._current_duration = 60.0
        monkeypatch.setattr(win.mpv, "get_audio_tracks", lambda: [{"id": 1, "external": False}])
        monkeypatch.setattr(win.mpv, "get_current_audio_track_index", lambda: 0)
        monkeypatch.setattr(win.sync, "start_for_media", lambda src, d, p, t: started.append((src, d, t)))

        # 1. Intact cache keeps .dub.opus fast-path valid
        monkeypatch.setattr(win.pipeline, "has_corrupt_saved_clips", lambda *_a: False)
        assert win._valid_pregenerated_opus_path(str(video), 60.0, 0) == opus
        assert opus.exists()

        # 2. Corrupt/missing cache clips invalidate .dub.opus and route into live self-healing pipeline
        monkeypatch.setattr(win.pipeline, "has_corrupt_saved_clips", lambda *_a: True)
        win._start_dub_after_duration()
        assert not opus.exists()
        assert started == [(str(video), 60.0, 0)]
    finally:
        win.close()


def test_settings_dialog_live_api_test_buttons(qapp, tmp_path: Path, monkeypatch):
    """Settings -> Translation live Test buttons run real provider checks without silent Google fallback."""
    import time
    from livedub.dub.translate import AITranslatorProvider, LibreTranslateProvider

    cfg = AppConfig()
    paths = AppPaths(config_override=tmp_path / "cfg_api_test.json")
    cache = MagicMock(spec=CacheManager)
    cache.get_cache_size_bytes.return_value = 0
    cache.cache_dir = tmp_path / "cache"
    model_mgr = MagicMock(spec=ModelManager)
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
        initial_tab=6,
    )
    try:
        dlg.show()
        qapp.processEvents()

        # Without credentials, primary AI test button stays disabled
        dlg.ed_ai_key.setText("")
        assert dlg.btn_test_ai.isEnabled() is False

        # Fill custom endpoint credentials -> primary AI test button enables
        custom_idx = dlg.cmb_ai_preset.findData("custom")
        if custom_idx >= 0:
            dlg.cmb_ai_preset.setCurrentIndex(custom_idx)
        dlg.ed_ai_base_url.setText("https://litellm.example.com/v1")
        dlg.ed_ai_model.setText("deepseek-v4-flash:free")
        dlg.ed_ai_key.setText("sk-live-test")
        assert dlg.btn_test_ai.isEnabled() is True

        # 1. Primary AI live test succeeds -> displays sample output
        monkeypatch.setattr(
            AITranslatorProvider,
            "_try_endpoint",
            lambda *_a, **_kw: (["হ্যালো, পাঠে স্বাগতম।"], None, False),
        )
        dlg.btn_test_ai.click()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not dlg.lbl_test_ai_status.text().startswith("Connected"):
            qapp.processEvents()
            time.sleep(0.01)
        assert dlg.lbl_test_ai_status.text().startswith("Connected")
        assert "হ্যালো, পাঠে স্বাগতম।" in dlg.lbl_test_ai_status.text()
        assert dlg.btn_test_ai.isEnabled() is True

        # 2. Fallback AI live test fails -> surfaces real error instead of hiding behind Google Translate
        dlg.chk_ai_fallback_enabled.setChecked(True)
        fb_custom = dlg.cmb_ai_fallback_preset.findData("custom")
        if fb_custom >= 0:
            dlg.cmb_ai_fallback_preset.setCurrentIndex(fb_custom)
        dlg.ed_ai_fallback_base_url.setText("https://litellm.example.com/v1")
        dlg.ed_ai_fallback_model.setText("mimo-v2.6-flash:free")
        dlg.ed_ai_fallback_api_key.setText("sk-bad-key")
        assert dlg.btn_test_ai_fallback.isEnabled() is True

        monkeypatch.setattr(
            AITranslatorProvider,
            "_try_endpoint",
            lambda *_a, **_kw: ([], RuntimeError("HTTP 401: Unauthorized key"), False),
        )
        dlg.btn_test_ai_fallback.click()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not dlg.lbl_test_ai_fallback_status.text().startswith("Failed"):
            qapp.processEvents()
            time.sleep(0.01)
        assert dlg.lbl_test_ai_fallback_status.text().startswith("Failed")
        assert "401" in dlg.lbl_test_ai_fallback_status.text()

        # 3. LibreTranslate live test succeeds
        dlg.ed_lt_url.setText("https://lt.example.com")
        dlg.ed_lt_key.setText("lt-key")
        monkeypatch.setattr(
            LibreTranslateProvider,
            "translate",
            lambda *_a, **_kw: ["স্বাগতম।"],
        )
        dlg.btn_test_lt.click()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not dlg.lbl_test_lt_status.text().startswith("Connected"):
            qapp.processEvents()
            time.sleep(0.01)
        assert dlg.lbl_test_lt_status.text().startswith("Connected")
    finally:
        dlg.close()


def test_play_pause_button_stays_synced_when_dubbing_off(qapp, tmp_path: Path, monkeypatch):
    """When dubbing is OFF, control bar play/pause icon stays in pause (playing) state matching mpv."""
    from livedub.ui.main_window import MainWindow

    video = tmp_path / "lecture_nodub.mp4"
    video.write_bytes(b"video")

    paths = AppPaths(config_override=tmp_path / "cfg_playpause.json")
    cfg = AppConfig()
    cfg.dub.enabled = False
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    try:
        win.cfg.dub.enabled = False
        win._current_source = str(video)
        win._current_duration = 60.0
        win.control_bar.set_media_loaded(True)

        # 1. Pending-load play() updates mpv.is_paused and emits pause_changed(False)
        emitted: list[bool] = []
        win.mpv.pause_changed.connect(emitted.append)
        win.mpv._pending_load = (str(video), True, 0.0)
        win.mpv.play()
        qapp.processEvents()
        assert win.mpv.is_paused is False
        assert False in emitted
        assert win.control_bar._paused is False

        # 2. _on_file_loaded with dubbing OFF preserves unpaused play/pause button state
        win.mpv._pending_load = None
        win.mpv._paused = False
        win._dub_starting_for_file = False
        monkeypatch.setattr(win.mpv, "get_audio_tracks", lambda: [{"id": 1, "external": False}])
        monkeypatch.setattr(win.mpv, "get_current_audio_track_index", lambda: 0)
        win._on_file_loaded()
        assert win.control_bar._paused is False

        # 3. _on_time_pos self-heals stale paused button icon when video is actually playing
        win.control_bar.set_paused(True)
        assert win.control_bar._paused is True
        win._on_time_pos(2.5)
        assert win.control_bar._paused is False

        # 4. Disabling dubbing mid-playback keeps control_bar._paused == False
        win.cfg.dub.enabled = True
        win.control_bar.set_paused(True)
        win.mpv._paused = False
        win.action_toggle_dub()
        assert win.control_bar._paused is False
    finally:
        win.close()


def test_seekbar_three_stage_colors_asr_offwhite_translated_offgreen_ready_green(qapp, tmp_path: Path):
    """SeekBar renders Whisper ASR as off-white, translated as off-green, and audio-ready as full green."""
    from livedub.dub.timeline import DubSegment
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "cfg_3stage.json")
    cfg = AppConfig()
    cfg.ui.theme = "dark"
    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=True)
    try:
        sb = win.control_bar.seek_bar
        sb.set_dark_mode(True)
        sb.resize(500, 22)
        sb.set_duration(120.0)
        sb.set_position(0.0)
        win._current_duration = 120.0
        win.sync._active = True

        clip = tmp_path / "ready_clip.mp3"
        clip.write_bytes(b"mp3")
        s_ready = DubSegment(
            id=1, src_start=5.0, src_end=30.0, src_text="r", dst_text="রেডি",
            clip_path=clip, clip_duration=2.0, status="ready",
        )
        s_trans = DubSegment(
            id=2, src_start=32.0, src_end=60.0, src_text="t", dst_text="ট্রান্সলেটেড",
            status="translated",
        )
        s_asr = DubSegment(
            id=3, src_start=62.0, src_end=95.0, src_text="Whisper pending text.",
            dst_text=None, status="pending",
        )
        win.pipeline._coverage.add_interval(5.0, 30.0)
        win.pipeline._translated_coverage.add_interval(5.0, 60.0)
        win.pipeline._asr_coverage.add_interval(5.0, 95.0)
        win.timeline.add_segments([s_ready, s_trans, s_asr])
        win._refresh_dub_coverage_bar()

        assert sb._dub_active is True
        assert sb._dub_ready_ranges == [(5.0, 30.0)]
        assert sb._dub_translated_ranges == [(30.0, 60.0)]
        assert sb._dub_asr_ranges == [(60.0, 95.0)]

        img = sb.grab().toImage()
        cy = img.height() // 2
        c_ready = img.pixelColor(int(img.width() * 0.16), cy)   # ~19s inside ready [5..30]
        c_trans = img.pixelColor(int(img.width() * 0.38), cy)   # ~46s inside translated [32..60]
        c_asr = img.pixelColor(int(img.width() * 0.65), cy)     # ~78s inside ASR [62..95]
        c_empty = img.pixelColor(int(img.width() * 0.90), cy)   # ~108s unprocessed groove

        # Full green (ready): strong green dominance, brighter emerald than off-green
        assert c_ready.green() > c_ready.red() + 80
        assert c_ready.green() > c_trans.green() + 15
        # Off-green (translated): muted green, greener than off-white & groove
        assert c_trans.green() > c_trans.red() + 20
        assert c_trans.green() > c_empty.green() + 40
        # Off-white (Whisper ASR): neutral bright tone cleanly above dark groove
        assert c_asr.red() > c_empty.red() + 60
        assert c_asr.green() > c_empty.green() + 60
        assert c_asr.blue() > c_empty.blue() + 60
        assert abs(c_asr.red() - c_asr.green()) < 25
        assert abs(c_asr.green() - c_asr.blue()) < 25
    finally:
        win.close()


def test_settings_dialog_custom_thinking_off_json_presets_validation_and_live_test(
    qapp, tmp_path: Path, monkeypatch
):
    """Settings -> Translation provides thinking-off JSON presets + custom editor, validates JSON, and passes it to Test API."""
    from unittest.mock import patch
    from PySide6.QtWidgets import QMessageBox
    from livedub.dub.cache import CacheManager
    from livedub.dub.model_manager import ModelManager
    from livedub.dub.tts import EdgeTTSProvider
    from livedub.player.dub_audio_player import DubAudioPlayer
    from livedub.ui.settings_dialog import SettingsDialog

    paths = AppPaths(config_override=tmp_path / "config.json")
    cfg = AppConfig()
    cfg.translate.ai_base_url = "https://litellm.example.com/v1"
    cfg.translate.ai_model = "qwen3-32b"
    cfg.translate.ai_api_key = "sk-test"
    cache = CacheManager(paths.cache_dir)
    mm = ModelManager(paths.models_dir)
    tts = EdgeTTSProvider(concurrency=1)
    dub_player = DubAudioPlayer()
    dlg = SettingsDialog(cfg, paths, cache, mm, tts, dub_player, [], initial_tab=6)
    try:
        # 1. Selecting a preset populates the JSON editor and enables Apply
        assert dlg.cmb_ai_thinking_preset.currentData() == "auto"
        assert dlg.ed_ai_extra_body.toPlainText().strip() == ""
        idx_qwen = dlg.cmb_ai_thinking_preset.findData("enable_thinking_false")
        assert idx_qwen >= 0
        dlg.cmb_ai_thinking_preset.setCurrentIndex(idx_qwen)
        assert dlg.ed_ai_extra_body.toPlainText().strip() == '{"enable_thinking": false}'
        assert dlg._btn_apply.isEnabled() is True

        # 2. Typing custom JSON auto-switches preset combo to "custom"
        custom_json = '{"reasoning_effort": "minimal", "enable_thinking": false}'
        dlg.ed_ai_extra_body.setPlainText(custom_json)
        assert dlg.cmb_ai_thinking_preset.currentData() == "custom"
        assert "Invalid JSON" not in dlg.lbl_ai_extra_status.text()

        # 3. Invalid JSON shows inline error, blocks live Test API without sending request, and blocks Apply
        dlg.ed_ai_extra_body.setPlainText("{invalid json")
        assert "Invalid JSON" in dlg.lbl_ai_extra_status.text()
        with patch("livedub.ui.settings_dialog.run_in_thread") as mock_bg:
            dlg.btn_test_ai.click()
            mock_bg.assert_not_called()
        assert "Extra JSON error" in dlg.lbl_test_ai_status.text()

        warn_calls: list[str] = []
        monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda _p, title, text: warn_calls.append(f"{title}: {text}")))
        assert dlg._collect_ui_to_cfg() is False
        assert warn_calls and "Invalid Custom JSON" in warn_calls[0]

        # 4. Valid custom JSON passes straight into AITranslatorProvider during live Test API and saves to cfg
        dlg.ed_ai_extra_body.setPlainText(custom_json)
        dlg.chk_ai_fallback_enabled.setChecked(True)
        dlg.ed_ai_fallback_base_url.setText("https://fb.example.com/v1")
        dlg.ed_ai_fallback_model.setText("ollama-model")
        dlg.ed_ai_fallback_api_key.setText("sk-fb")
        dlg.ed_ai_fallback_extra_body.setPlainText('{"think": false}')

        captured_extra: list[str] = []

        def _fake_run_in_thread(fn, *args, on_finished=None, on_error=None, **kwargs):
            res = fn(*args, **kwargs)
            if on_finished is not None:
                on_finished(res)

        monkeypatch.setattr("livedub.ui.settings_dialog.run_in_thread", _fake_run_in_thread)

        class _CaptureAI:
            def __init__(self, **kw):
                captured_extra.append(kw.get("extra_body", ""))
                self._primary = object()

            def _format_system_prompt(self, src, dst):
                return "sys", "English", "Bengali"

            def _build_user_prompt(self, texts, src_n, dst_n, ctx):
                return "user"

            def _try_endpoint(self, *a, **kw):
                return ["হ্যালো"], None, False

            def close(self):
                pass

        monkeypatch.setattr("livedub.ui.settings_dialog.AITranslatorProvider", _CaptureAI)
        dlg.btn_test_ai.click()
        dlg.btn_test_ai_fallback.click()
        assert captured_extra == [custom_json, '{"think": false}']
        assert "Connected" in dlg.lbl_test_ai_status.text()
        assert "Connected" in dlg.lbl_test_ai_fallback_status.text()

        assert dlg._collect_ui_to_cfg() is True
        assert dlg._cfg.translate.ai_extra_body == custom_json
        assert dlg._cfg.translate.ai_fallback_extra_body == '{"think": false}'
    finally:
        dlg.close()
        dub_player.shutdown()
        tts.shutdown()
        cache.close()


def test_volume_slider_drags_from_anywhere_on_track(qapp, monkeypatch):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QEnterEvent, QMouseEvent
    from PySide6.QtWidgets import QToolTip

    from livedub.ui.control_bar import ControlBar, VolumeSlider

    tooltip_calls: list[str] = []
    monkeypatch.setattr(QToolTip, "showText", lambda *_a, **_kw: tooltip_calls.append("shown"))

    bar = ControlBar()
    assert isinstance(bar.vol_slider, VolumeSlider)
    emitted: list[int] = []
    bar.volume_changed.connect(emitted.append)
    bar.set_volume(130)  # knob at rightmost / last position
    assert bar.lbl_volume.text() == "130%"
    assert bar.lbl_volume.minimumWidth() >= 36
    assert bar.lbl_volume.maximumWidth() == bar.lbl_volume.minimumWidth()
    sld = bar.vol_slider
    sld.resize(96, 28)

    def _ev(kind: QEvent.Type, x: float, y: float, buttons: Qt.MouseButton) -> QMouseEvent:
        pt = QPointF(x, y)
        return QMouseEvent(kind, pt, pt, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)

    # Hover must never trigger a floating percentage toast
    sld.enterEvent(QEnterEvent(QPointF(40.0, 14.0), QPointF(40.0, 14.0), QPointF(40.0, 14.0)))
    sld.mouseMoveEvent(_ev(QEvent.Type.MouseMove, 40.0, 14.0, Qt.MouseButton.NoButton))
    assert tooltip_calls == []

    # Press far behind/left of the round knob (and above the groove) -> jumps & enters drag mode immediately
    sld.mousePressEvent(_ev(QEvent.Type.MouseButtonPress, 24.0, 2.0, Qt.MouseButton.LeftButton))
    assert sld._dragging is True
    assert sld.isSliderDown() is True
    v_press = sld.value()
    assert 20 <= v_press <= 35
    assert bar.lbl_volume.text() == f"{v_press}%"

    # Drag forward smoothly toward middle-right
    sld.mouseMoveEvent(_ev(QEvent.Type.MouseMove, 58.0, 14.0, Qt.MouseButton.LeftButton))
    v_mid = sld.value()
    assert v_mid > v_press
    assert bar.lbl_volume.text() == f"{v_mid}%"

    # Drag past right edge -> clamps cleanly to 130
    sld.mouseMoveEvent(_ev(QEvent.Type.MouseMove, 140.0, 14.0, Qt.MouseButton.LeftButton))
    assert sld.value() == 130
    assert bar.lbl_volume.text() == "130%"

    # Drag past left edge -> clamps cleanly to 0
    sld.mouseMoveEvent(_ev(QEvent.Type.MouseMove, -20.0, 14.0, Qt.MouseButton.LeftButton))
    assert sld.value() == 0
    assert bar.lbl_volume.text() == "0%"

    # Release at ~50%
    sld.mouseReleaseEvent(_ev(QEvent.Type.MouseButtonRelease, 48.0, 14.0, Qt.MouseButton.NoButton))
    assert sld._dragging is False
    assert sld.isSliderDown() is False
    assert 60 <= sld.value() <= 70
    assert bar.lbl_volume.text() == f"{sld.value()}%"
    assert emitted[-1] == sld.value()
    assert tooltip_calls == []

    # Muted state keeps numeric label intact and dims cleanly across themes
    bar.set_muted(True)
    assert bar.lbl_volume.text() == f"{sld.value()}%"
    bar.set_muted(False)

    # Verify custom paint runs cleanly in both dark and light modes
    bar.refresh_theme(True)
    assert not sld.grab().isNull()
    bar.refresh_theme(False)
    assert not sld.grab().isNull()
    bar.close()


def test_long_subtitle_paginates_to_max_two_lines_and_advances(qapp):
    from livedub.ui.video_widget import VideoWidget

    vw = VideoWidget(prefer_render_context=False)
    try:
        vw.resize(960, 540)
        vw.show()
        qapp.processEvents()
        long_bn = (
            "আপনারা যারা নিজের উইন্ডোজ মেশিনে ব্যবহার করবেন, এই ভার্চুয়ালবক্সের ভেতরে আরেকটা উইন্ডোজ মেশিন চালাতে পারবেন। "
            "যেমন, দেখুন, এটা আমার উইন্ডোজ ইলেভেন। "
            "এই উইন্ডোজ ইলেভেনে আমি ভার্চুয়ালবক্স ব্যবহার করছি, আর ভার্চুয়ালবক্সের ভেতরে কালি আর আরও অনেক অপারেটিং সিস্টেম ভার্চুয়াল মেশিন হিসেবে চালাচ্ছি। "
            "তাহলে কীভাবে ডাউনলোড করবেন? খুবই সহজ। "
            "এই ডাউনলোডস বারে গিয়ে ক্লিক করুন। তারপর আমরা দেখবো কোন অপারেটিং সিস্টেমটা দরকার। "
            "উইন্ডোজ হোস্ট চাইলে এখানে ক্লিক করুন। দেখতেই পাচ্ছেন, এটা ডাউনলোড হবে। "
            "আমি আগেই ডাউনলোড আর ইনস্টল করে রেখেছি। লিনাক্স আর এগুলোর জন্যও ব্যবহার করতে পারবেন। "
            "আর ডাউনলোডটা খুবই ছোট, সম্ভবত একশো এমবি।"
        )
        vw.set_caption(long_bn)
        layout_w = vw._caption_layout_width()
        assert len(vw._caption_dst_cues) >= 3
        for cue in vw._caption_dst_cues:
            assert vw._text_fits_lines(cue, layout_w, 2) is True
        first_txt = vw.caption_label.text()
        assert "আপনারা যারা" in first_txt
        assert "একশো এমবি" not in first_txt

        # Reconstructing joined cues preserves the full sentence content
        assert "একশো এমবি।" in " ".join(vw._caption_dst_cues)

        # Progress steps smoothly to the end cue
        vw.set_caption_progress(0.5)
        mid_txt = vw.caption_label.text()
        assert mid_txt != first_txt
        vw.set_caption_progress(1.0)
        end_txt = vw.caption_label.text()
        assert "একশো এমবি" in end_txt

        # Narrow resize automatically re-paginates within 2 lines
        vw.resize(480, 270)
        qapp.processEvents()
        narrow_w = vw._caption_layout_width()
        assert vw._text_fits_lines(vw.caption_label.text(), narrow_w, 2) is True

        # Dual captions keep total <= 2 lines (1 line dst + 1 line src)
        vw.resize(960, 540)
        qapp.processEvents()
        vw.set_caption(
            long_bn,
            "You can run another Windows machine inside VirtualBox and install Kali Linux or Ubuntu easily for testing.",
            progress=0.0,
        )
        dual_lines = vw.caption_label.text().split("\n")
        assert len(dual_lines) == 2
        w_dual = vw._caption_layout_width()
        assert vw._text_fits_lines(dual_lines[0], w_dual, 1) is True
        assert vw._text_fits_lines(dual_lines[1], w_dual, 1) is True
    finally:
        vw.shutdown()
        vw.close()


def test_caption_repositions_instantly_on_fullscreen_and_small_screen_resize(qapp):
    """Unchanged caption text must instantly follow bottom-center when resizing 960x540 <-> 1920x1080."""
    from livedub.ui.video_widget import VideoWidget

    vw = VideoWidget(prefer_render_context=False)
    try:
        vw.resize(960, 540)
        vw.show()
        qapp.processEvents()
        vw.set_caption("তবে একটা কথা উল্লেখ করা দরকার।")
        assert vw.caption_label.isVisible()

        small_geom = vw.caption_label.geometry()
        assert small_geom.bottom() + 1 == 540 - 22
        assert abs(small_geom.center().x() - 480) <= 2

        # Small -> Fullscreen (same text, cue unchanged)
        vw.resize(1920, 1080)
        qapp.processEvents()
        fs_geom = vw.caption_label.geometry()
        assert fs_geom.bottom() + 1 == 1080 - 22
        assert abs(fs_geom.center().x() - 960) <= 2

        # Fullscreen -> Small (must never stay below control bar / clipped past 540)
        vw.resize(960, 540)
        qapp.processEvents()
        back_geom = vw.caption_label.geometry()
        assert back_geom.bottom() + 1 == 540 - 22
        assert back_geom.bottom() < 540
        assert abs(back_geom.center().x() - 480) <= 2
    finally:
        vw.shutdown()
        vw.close()


def test_subtitle_mode_menu_controls_bangla_english_both_and_none(qapp, tmp_path, monkeypatch):
    """CC button menu toggles Bangla/target, English/source, Both, or None immediately mid-sentence."""
    from unittest.mock import MagicMock

    from PySide6.QtWidgets import QMenu

    from livedub.config import AppConfig
    from livedub.dub.timeline import DubSegment
    from livedub.paths import AppPaths
    from livedub.ui.control_bar import ControlBar
    from livedub.ui.main_window import MainWindow

    # 1. Clicking btn_subs emits subtitle_menu_requested without flipping active checked state on cancel
    bar = ControlBar()
    reqs: list[int] = []
    bar.subtitle_menu_requested.connect(lambda: reqs.append(1))
    bar.set_subtitles_active(True, tooltip="Subtitles: Bengali (V)")
    bar.btn_subs.click()
    assert reqs == [1]
    assert bar.btn_subs.isChecked() is True
    bar.close()

    # 2. MainWindow.set_subtitle_mode & _show_subtitle_mode_menu & V shortcut
    cfg = AppConfig()
    cfg.dub.target_language = "bn"
    cfg.dub.source_language = "en"
    cfg.dub.show_dub_captions = True
    cfg.dub.show_source_captions = False
    cfg.player.subtitle_visible = True
    paths = AppPaths(config_override=tmp_path / "config.json")

    saved_calls: list[int] = []
    monkeypatch.setattr("livedub.ui.main_window.save_config", lambda *_a, **_kw: saved_calls.append(1))

    win = MainWindow.__new__(MainWindow)
    win.cfg = cfg
    win.paths = paths
    win._last_subtitle_mode = "dub"
    win.pipeline = MagicMock()
    win.pipeline._detected_src_lang = "en"
    win.mpv = MagicMock()
    win.mpv.time_pos = 1.0
    win.mpv.get_subtitle_tracks.return_value = []
    win.video_widget = MagicMock()
    win.control_bar = ControlBar()
    win.act_sub_vis = MagicMock()
    win.sync = MagicMock()
    win.sync.is_active = True
    emitted: list[tuple[str, str]] = []
    seg = DubSegment(id=1, src_start=0.0, src_end=4.0, src_text="Hello world", dst_text="হ্যালো বিশ্ব", status="ready")
    win.sync._active_seg = seg
    win.sync.update_config.side_effect = lambda c: emitted.append(
        ((seg.dst_text or "") if c.dub.show_dub_captions else "", (seg.src_text or "") if c.dub.show_source_captions else "")
    )
    try:
        # Menu exposes None (Off), Bengali, English, Both (stub QMenu class so offscreen never blocks modally)
        captured_labels: list[str] = []

        class _FakeAction:
            def __init__(self, text: str) -> None:
                self._text = text
                self.checked = False
                self.checkable = False
                self.triggered = MagicMock()

            def text(self) -> str:
                return self._text

            def setCheckable(self, val: bool) -> None:
                self.checkable = bool(val)

            def setChecked(self, val: bool) -> None:
                self.checked = bool(val)

        class _FakeMenu:
            def __init__(self, _parent=None) -> None:
                self._acts: list[_FakeAction] = []

            def addAction(self, text: str) -> _FakeAction:
                a = _FakeAction(text)
                self._acts.append(a)
                return a

            def addSeparator(self) -> None:
                pass

            def exec(self, *_a, **_kw):
                captured_labels.extend(a.text() for a in self._acts)
                return None

            def deleteLater(self) -> None:
                pass

        monkeypatch.setattr("livedub.ui.main_window.QMenu", _FakeMenu)
        win._show_subtitle_mode_menu()
        assert any("None" in x for x in captured_labels)
        assert any("Bengali" in x for x in captured_labels)
        assert any("English" in x for x in captured_labels)
        assert any("Both" in x for x in captured_labels)

        # None turns OFF Bangla, English, AND embedded track immediately
        win.set_subtitle_mode("none")
        assert cfg.dub.show_dub_captions is False
        assert cfg.dub.show_source_captions is False
        assert cfg.player.subtitle_visible is False
        assert win.control_bar.btn_subs.isChecked() is False
        assert emitted[-1] == ("", "")
        win.video_widget.set_caption.assert_called_with("", "")
        win.mpv.set_subtitle_visibility.assert_called_with(False)

        # English shows ONLY source caption
        win.set_subtitle_mode("source")
        assert cfg.dub.show_dub_captions is False
        assert cfg.dub.show_source_captions is True
        assert win.control_bar.btn_subs.isChecked() is True
        assert emitted[-1] == ("", "Hello world")

        # Shortcut V toggles OFF and restores previous ("source") mode
        win.action_toggle_sub_visible()
        assert win._current_subtitle_mode() == "none"
        win.action_toggle_sub_visible()
        assert win._current_subtitle_mode() == "source"
        assert emitted[-1] == ("", "Hello world")

        # Both shows target + source; dub shows only target
        win.set_subtitle_mode("both")
        assert emitted[-1] == ("হ্যালো বিশ্ব", "Hello world")
        win.set_subtitle_mode("dub")
        assert emitted[-1] == ("হ্যালো বিশ্ব", "")
        assert len(saved_calls) >= 5
    finally:
        win.control_bar.close()


def test_seek_bar_light_mode_whisper_indicator_visible(qapp):
    from livedub.ui.seek_bar import SeekBar

    sb = SeekBar()
    sb.set_dark_mode(False)
    sb.resize(400, 22)
    sb.set_duration(100.0)
    sb.set_position(0.0)
    # 0..30s Ready (emerald), 30..60s Translated (soft green), 60..85s Whisper ASR-only (slate gray), 85..100s Empty groove
    sb.set_dub_coverage(
        True,
        ready_ranges=[(0.0, 30.0)],
        translated_ranges=[(30.0, 60.0)],
        asr_ranges=[(60.0, 85.0)],
    )
    img = sb.grab().toImage()
    mid_y = img.height() // 2
    c_ready = img.pixelColor(int(img.width() * 0.15), mid_y)
    c_trans = img.pixelColor(int(img.width() * 0.45), mid_y)
    c_asr = img.pixelColor(int(img.width() * 0.72), mid_y)
    c_empty = img.pixelColor(int(img.width() * 0.93), mid_y)

    # Whisper ASR-only indicator must be significantly darker than the empty light groove (NOT white!)
    assert c_asr.lightness() < c_empty.lightness() - 55
    assert c_ready.green() > c_ready.red() + 40
    assert c_trans.green() > c_trans.red() + 30
    assert c_trans.lightness() > c_ready.lightness()
    assert c_asr.lightness() < c_trans.lightness()


def test_fullscreen_ignores_async_enter_state_bounce_and_windows_keeps_qt_state_clean(
    qapp, tmp_path: Path, monkeypatch
):
    import time
    from unittest.mock import patch
    from PySide6.QtGui import QWindowStateChangeEvent
    from livedub.ui.main_window import MainWindow

    paths = AppPaths(config_override=tmp_path / "cfg_fs_bounce.json")
    win = MainWindow(cfg=AppConfig(), paths=paths, no_dub_cli=True)
    try:
        win.showMaximized()

        # 1. Async WM/compositor intermediate WindowStateChange during enter must NOT kick out of fullscreen
        win._in_fullscreen = True
        win._fullscreen_confirmed = False
        win._fullscreen_transitioning = False
        with patch.object(win, "isFullScreen", return_value=False):
            ev_async = QWindowStateChangeEvent(Qt.WindowState.WindowMaximized)
            win.changeEvent(ev_async)
            assert win._in_fullscreen is True

        # Once OS actually enters fullscreen, _fullscreen_confirmed turns True and real exit works after settle window
        with patch.object(win, "isFullScreen", return_value=True):
            ev_confirm = QWindowStateChangeEvent(Qt.WindowState.WindowMaximized)
            win.changeEvent(ev_confirm)
            assert win._fullscreen_confirmed is True
        win._fullscreen_entered_ts = time.monotonic() - 2.0
        with patch.object(win, "isFullScreen", return_value=False), patch.object(win, "_exit_fullscreen") as mock_exit:
            ev_real_exit = QWindowStateChangeEvent(Qt.WindowState.WindowFullScreen)
            win.changeEvent(ev_real_exit)
            mock_exit.assert_called_once()

        # 2. Minimizing while fullscreen must NOT exit fullscreen
        with patch.object(win, "isFullScreen", return_value=False), patch.object(win, "isMinimized", return_value=True), patch.object(win, "_exit_fullscreen") as mock_exit:
            win.changeEvent(QWindowStateChangeEvent(Qt.WindowState.WindowFullScreen))
            mock_exit.assert_not_called()

        # 3. On Windows, maximized->fullscreen clears WindowMaximized cleanly via pure Qt6 setWindowState,
        #    never touches Win32 GWL_STYLE, and exits via showNormal -> showMaximized
        win._in_fullscreen = False
        win._fullscreen_confirmed = False
        win.showMaximized()
        monkeypatch.setattr("sys.platform", "win32")
        events: list[str] = []
        orig_norm = win.showNormal
        orig_max = win.showMaximized
        orig_set_state = win.setWindowState

        def _rec_set_state(st):
            events.append(f"setWindowState:0x{int(st.value):x}")
            return orig_set_state(st)

        with (
            patch("livedub.utils.win_shell.set_windows_fullscreen_border_hint") as mock_hint,
            patch.object(win, "showNormal", side_effect=lambda: (events.append("showNormal"), orig_norm())),
            patch.object(win, "showMaximized", side_effect=lambda: (events.append("showMaximized"), orig_max())),
            patch.object(win, "setWindowState", side_effect=_rec_set_state),
            patch("livedub.ui.main_window.bring_windows_window_to_front"),
        ):
            win.action_toggle_fullscreen()
            assert win.isFullScreen() is True
            assert win.isMaximized() is False
            assert events == [f"setWindowState:0x{int(Qt.WindowState.WindowFullScreen.value):x}"]
            mock_hint.assert_not_called()

            # Spurious WindowStateChange drop right after entering fullscreen on Windows re-asserts once instead of exiting
            with patch.object(win, "isFullScreen", return_value=False), patch.object(win, "_exit_fullscreen") as mock_exit:
                win.changeEvent(QWindowStateChangeEvent(Qt.WindowState.WindowFullScreen))
                mock_exit.assert_not_called()
                assert win._fullscreen_reasserted is True

            # Verify one-shot re-assert runs and exits cleanly ONLY if OS still refuses fullscreen
            with patch.object(win, "showFullScreen"), patch.object(win, "isFullScreen", return_value=False):
                win._reassert_windows_fullscreen(win._fullscreen_epoch)
            assert win._in_fullscreen is False
            assert win.menuBar().isVisible() is True

            # Re-enter and exit normally (flush queued offscreen state events first)
            qapp.processEvents()
            events.clear()
            win.showMaximized()
            qapp.processEvents()
            win.action_toggle_fullscreen()
            events.clear()
            win._exit_fullscreen()
            assert events == ["showNormal", "showMaximized"]
            mock_hint.assert_not_called()

        # 4. Mouse double-click debounce blocks bounced duplicate toggles within 350ms while keyboard Esc/F stays instant
        qapp.processEvents()
        win._last_mouse_fs_toggle_ts = 0.0
        monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.MouseButton.NoButton))
        win._toggle_fullscreen_from_mouse()
        for _ in range(10):
            qapp.processEvents()
            if win.isFullScreen():
                break
        assert win.isFullScreen() is True

        # Bounced duplicate double-click immediately after enter is ignored
        win._toggle_fullscreen_from_mouse()
        assert win._fullscreen_mouse_pending is False
        for _ in range(5):
            qapp.processEvents()
        assert win.isFullScreen() is True

        # Explicit exit via keyboard/action still works instantly
        win._exit_fullscreen(reason="escape_shortcut")
        assert win.isFullScreen() is False
    finally:
        win.close()


