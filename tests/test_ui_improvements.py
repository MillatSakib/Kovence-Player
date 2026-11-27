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
