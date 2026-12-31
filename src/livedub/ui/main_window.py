"""Main application window tying together mpv, live dubbing, playlist, menus, and shortcuts."""

from __future__ import annotations

import base64
import bisect
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QGuiApplication, QKeyEvent, QKeySequence, QShortcut, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    AppConfig,
    RecentFilesStore,
    ResumeStore,
    save_config,
)
from ..constants import (
    APP_NAME,
    ASPECT_RATIOS,
    LANGUAGE_NAMES,
    MEDIA_EXTENSIONS,
    SPEED_PRESETS,
    SUBTITLE_EXTENSIONS,
    is_dub_sidecar_file,
    SUPPORTED_LANGUAGES,
)
from ..dub.audio_export import dub_audio_sidecar_path
from ..dub.cache import CacheManager
from ..dub.controller import SyncController
from ..dub.model_manager import ModelManager
from ..dub.pipeline import DubPipeline
from ..dub.timeline import DubTimeline
from ..dub.tts import EdgeTTSProvider, list_voices_cached, pick_default_voice
from ..i18n import set_language, tr
from ..logging_setup import set_log_level
from ..paths import AppPaths
from ..player.dub_audio_player import DubAudioPlayer
from ..player.ducking import DuckController
from ..player.mpv_backend import MpvBackend
from ..utils.threads import clear_active_workers, run_in_thread
from ..utils.window_placement import (
    capture_window_placement,
    compute_restored_rect,
    detect_window_screen,
    resolve_target_screen,
)
from ..utils.win_shell import (
    bring_windows_window_to_front,
    set_windows_window_app_properties,
)
from .control_bar import ControlBar
from .icons import clear_icon_caches, load_app_icon
from .playlist_panel import PlaylistPanel
from .seek_bar import format_time
from .theme import apply_theme, is_dark_theme
from .video_widget import VideoWidget

if TYPE_CHECKING:
    from ..dub.stream import PlaybackStream
    from ..utils.single_instance import SingleInstanceManager
    from .settings_dialog import SettingsDialog

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Primary desktop window for LiveDub Player."""

    _stream_resolved = Signal(int, str, object)

    def __init__(
        self,
        cfg: AppConfig,
        paths: AppPaths,
        no_dub_cli: bool = False,
        initial_files: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.paths = paths
        if no_dub_cli:
            self.cfg.dub.enabled = False

        set_language(self.cfg.ui.language)
        self.setWindowTitle(APP_NAME)
        app_icon = QApplication.windowIcon()
        if app_icon.isNull():
            app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self._win_props_hwnd: int = 0
        self._ensure_windows_taskbar_properties()
        self.setMinimumSize(720, 480)
        self.resize(1120, 680)

        self.resume_store = ResumeStore(paths.resume_file)
        self.recent_store = RecentFilesStore(paths.recent_file, max_items=cfg.player.recent_max)

        cache_dir = Path(cfg.cache.dir) if cfg.cache.dir else paths.cache_dir
        self.cache = CacheManager(cache_dir, max_gb=cfg.cache.max_gb)
        self.model_manager = ModelManager(paths.models_dir)
        self.tts = EdgeTTSProvider(concurrency=max(2, min(3, int(cfg.tts.concurrency or 3))))
        self.timeline = DubTimeline(self)

        # Central UI layout
        central = QWidget(self)
        self.setCentralWidget(central)
        main_v = QVBoxLayout(central)
        main_v.setContentsMargins(0, 0, 0, 0)
        main_v.setSpacing(0)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, central)
        wants_render_ctx = (cfg.player.vo or "").strip() in ("", "libmpv")
        self.video_widget = VideoWidget(self.splitter, prefer_render_context=wants_render_ctx)
        self.playlist_panel = PlaylistPanel(self.splitter)
        self.playlist_panel.set_repeat_mode(cfg.player.repeat)
        self.playlist_panel.set_shuffle_mode(cfg.player.shuffle)
        self.playlist_panel.setVisible(cfg.window.playlist_visible)

        self.splitter.addWidget(self.video_widget)
        self.splitter.addWidget(self.playlist_panel)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)

        self.control_bar = ControlBar(central)
        self.control_bar.set_volume(cfg.player.volume)
        self.control_bar.set_dub_enabled(cfg.dub.enabled)
        self._last_subtitle_mode: str = "dub"
        self.control_bar.set_subtitles_active(
            cfg.dub.show_dub_captions or cfg.dub.show_source_captions or cfg.player.subtitle_visible
        )
        self.control_bar.set_playlist_visible(cfg.window.playlist_visible)
        self.control_bar.dub_chip.configure_meta(
            cfg.dub.target_language, cfg.tts.voice, cfg.dub.buffer_seconds, cfg.dub.overflow_strategy
        )

        main_v.addWidget(self.splitter, 1)
        main_v.addWidget(self.control_bar)

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        # Permanent badges: translation provider + TTS engine (right-aligned in status bar)
        self._translate_badge = QLabel("Translation: —")
        self.status_bar.addPermanentWidget(self._translate_badge)

        self._tts_badge = QLabel("TTS: —")
        self.status_bar.addPermanentWidget(self._tts_badge)
        self._apply_badge_style(self._translate_badge, "neutral")
        self._apply_badge_style(self._tts_badge, "neutral")

        # Initialize mpv backends
        self.mpv = MpvBackend(
            wid=self.video_widget.get_wid(),
            hwdec=cfg.player.hwdec,
            vo=cfg.player.vo,
            volume=cfg.player.volume,
            use_render_context=self.video_widget.uses_render_context,
            parent=self,
        )
        self.video_widget.bind_mpv(self.mpv)
        self.dub_player = DubAudioPlayer(self, cache=self.cache)
        self.mpv.set_audio_device(cfg.player.audio_device)
        self.dub_player.set_device(cfg.player.audio_device)
        self.mpv.set_subtitle_visibility(cfg.player.subtitle_visible)
        self.mpv.set_subtitle_scale(cfg.player.subtitle_size)

        self.duck = DuckController(self.mpv, self)
        self.pipeline = DubPipeline(
            cfg=self.cfg,
            cache=self.cache,
            tts=self.tts,
            timeline=self.timeline,
            models_dir=self.paths.models_dir,
            parent=self,
        )
        self.sync = SyncController(
            cfg=self.cfg,
            mpv=self.mpv,
            dub_player=self.dub_player,
            duck=self.duck,
            timeline=self.timeline,
            pipeline=self.pipeline,
            parent=self,
        )

        self._current_source: str = ""
        self._current_duration: float = 0.0
        self._rotation_deg: int = 0
        self._zoom_fill: bool = False
        self._dub_starting_for_file: bool = False
        self._pre_dub_seek_pos: float | None = None
        self._load_generation: int = 0
        self._resolving_stream: bool = False
        self._stream_probe_retries: int = 0
        self._pregenerated_captions: list[tuple[float, float, str, str]] = []
        self._pregen_starts: list[float] = []
        self._using_pregenerated_opus: bool = False
        self._shortcuts_list: list[QShortcut] = []
        self._settings_dlg: SettingsDialog | None = None
        self._instance_mgr: SingleInstanceManager | None = None
        self._last_title: str = APP_NAME
        self._last_tracks_sig: tuple | None = None
        self._closing: bool = False
        self._fullscreen_filter_installed: bool = False
        self._fullscreen_mouse_pending: bool = False
        self._in_fullscreen: bool = False
        self._fullscreen_confirmed: bool = False
        self._fullscreen_transitioning: bool = False
        self._fullscreen_entered_ts: float = 0.0
        self._fullscreen_reasserted: bool = False
        self._fullscreen_epoch: int = 0
        self._last_mouse_fs_toggle_ts: float = 0.0
        self._fullscreen_key_seq: QKeySequence = QKeySequence()
        self._did_initial_show: bool = False
        self._pending_restore_screen = None
        self._pending_restore_rect = None
        self._pending_restore_maximized: bool = False
        self._pending_restore_from_saved: bool = False

        # Virtual target playhead & coalesced scrubbing timers
        self._pending_seek_target: float | None = None
        self._last_seek_input_ts: float = 0.0
        self._last_seek_dispatch_ts: float = 0.0
        self._seek_scrubbing: bool = False
        self._seek_osd_accum: float = 0.0
        self._last_osd_sign: int = 0
        self._seek_preview_timer = QTimer(self)
        self._seek_preview_timer.setSingleShot(True)
        self._seek_preview_timer.setInterval(90)
        self._seek_preview_timer.timeout.connect(self._flush_seek_preview)
        self._seek_settle_timer = QTimer(self)
        self._seek_settle_timer.setSingleShot(True)
        self._seek_settle_timer.setInterval(130)
        self._seek_settle_timer.timeout.connect(self._settle_pending_seek)

        # Fullscreen auto-hide timer
        self._autohide_timer = QTimer(self)
        self._autohide_timer.setSingleShot(True)
        self._autohide_timer.timeout.connect(self._hide_controls_in_fullscreen)

        # Release idle ML model weights after dubbing stays off for 45s
        self._ml_idle_timer = QTimer(self)
        self._ml_idle_timer.setSingleShot(True)
        self._ml_idle_timer.setInterval(45_000)
        self._ml_idle_timer.timeout.connect(self._unload_idle_ml_weights)

        # Defer Whisper model background preload until after first window paint so startup is instant
        self._preload_whisper_timer = QTimer(self)
        self._preload_whisper_timer.setSingleShot(True)
        self._preload_whisper_timer.setInterval(600)
        self._preload_whisper_timer.timeout.connect(self._preload_whisper_async)

        self._build_menus()
        self._connect_signals()
        self._bind_shortcuts()
        self._restore_geometry()
        self._refresh_theme_widgets()

        # Pre-load Whisper model in background shortly after window paint if dubbing is enabled (§6.2.3)
        if self.cfg.dub.enabled and self.model_manager.is_installed(self.cfg.model.id, self.cfg.model.dir):
            self._preload_whisper_timer.start()

        if initial_files:
            self.open_sources(initial_files)

    def set_single_instance_manager(self, mgr: SingleInstanceManager | None) -> None:
        """Register the IPC server so closeEvent releases it immediately upon closing."""
        self._instance_mgr = mgr

    def _preload_whisper_async(self) -> None:
        if self._closing or not self.cfg.dub.enabled:
            return
        if not self.model_manager.is_installed(self.cfg.model.id, self.cfg.model.dir):
            return
        mdir = self.model_manager.get_model_dir(self.cfg.model.id, self.cfg.model.dir)
        dev = self.cfg.asr.device
        ct = self.cfg.asr.compute_type
        threads = self.cfg.asr.cpu_threads

        def _load_if_open() -> None:
            if self._closing or not self.cfg.dub.enabled:
                return
            from ..dub.asr import ASREngine

            ASREngine.instance().ensure_loaded(mdir, dev, ct, threads)

        run_in_thread(_load_if_open)

    # ------------------------------------------------------------------ Menus
    def _build_menus(self) -> None:
        mb = self.menuBar()
        mb.clear()

        # File
        m_file = mb.addMenu(tr("menu.file"))
        m_file.addAction(tr("menu.open_file"), self.action_open_files)
        m_file.addAction(tr("menu.open_folder"), self.action_open_folder)
        m_file.addAction(tr("menu.open_url"), self.action_open_url)
        self.m_recent = m_file.addMenu(tr("menu.recent_files"))
        self._rebuild_recent_menu()
        m_file.addSeparator()
        m_file.addAction(tr("menu.quit"), self.close)

        # Playback
        m_play = mb.addMenu(tr("menu.playback"))
        m_play.addAction(tr("menu.play_pause"), self.action_toggle_play_pause)
        m_play.addAction(tr("menu.stop"), self.action_stop)
        m_play.addAction(tr("menu.prev"), self.action_prev)
        m_play.addAction(tr("menu.next"), self.action_next)
        m_play.addSeparator()
        m_spd = m_play.addMenu(tr("menu.speed"))
        for spd in SPEED_PRESETS:
            m_spd.addAction(f"{spd:.2g}×", lambda _=False, s=spd: self.set_playback_speed(s))
        m_spd.addAction(tr("menu.speed_reset"), lambda: self.set_playback_speed(1.0))
        m_play.addAction(tr("menu.frame_fwd"), lambda: self.mpv.frame_step(True))
        m_play.addAction(tr("menu.frame_back"), lambda: self.mpv.frame_step(False))
        m_play.addAction(tr("menu.chapter_prev"), lambda: self.mpv.chapter_step(-1))
        m_play.addAction(tr("menu.chapter_next"), lambda: self.mpv.chapter_step(1))
        m_play.addAction(tr("menu.ab_loop"), self.action_ab_loop)

        # Audio
        m_audio = mb.addMenu(tr("menu.audio"))
        self.m_audio_tracks = m_audio.addMenu(tr("menu.audio_track"))
        m_audio.addAction(tr("menu.audio_delay_up"), lambda: self.adjust_audio_delay(0.1))
        m_audio.addAction(tr("menu.audio_delay_down"), lambda: self.adjust_audio_delay(-0.1))
        m_audio.addAction(tr("menu.mute"), self.action_toggle_mute)

        # Video
        m_vid = mb.addMenu(tr("menu.video"))
        m_ar = m_vid.addMenu(tr("menu.aspect_ratio"))
        for label, val in ASPECT_RATIOS:
            m_ar.addAction(label, lambda _=False, v=val: self.mpv.set_aspect_ratio(v))
        m_vid.addAction(tr("menu.rotate"), self.action_rotate_video)
        m_vid.addAction(tr("menu.zoom_fit"), lambda: self.mpv.set_zoom_fill(False))
        m_vid.addAction(tr("menu.zoom_fill"), lambda: self.mpv.set_zoom_fill(True))
        m_vid.addSeparator()
        m_vid.addAction(tr("menu.fullscreen"), self.action_toggle_fullscreen)
        self.act_ontop = m_vid.addAction(tr("menu.always_on_top"), self.action_toggle_ontop)
        self.act_ontop.setCheckable(True)
        self.act_ontop.setChecked(self.cfg.window.always_on_top)
        m_vid.addAction(tr("menu.screenshot"), self.action_screenshot)

        # Subtitles
        m_sub = mb.addMenu(tr("menu.subtitles"))
        self.m_sub_tracks = m_sub.addMenu(tr("menu.sub_track"))
        m_sub.addAction(tr("menu.sub_load"), self.action_load_subtitle)
        self.act_sub_vis = m_sub.addAction(tr("menu.sub_visible"), self.action_toggle_sub_visible)
        self.act_sub_vis.setCheckable(True)
        self.act_sub_vis.setChecked(
            self.cfg.dub.show_dub_captions
            or self.cfg.dub.show_source_captions
            or self.cfg.player.subtitle_visible
        )
        m_sub.addAction(tr("menu.sub_delay_up"), lambda: self.adjust_sub_delay(0.1))
        m_sub.addAction(tr("menu.sub_delay_down"), lambda: self.adjust_sub_delay(-0.1))

        # Dubbing
        m_dub = mb.addMenu(tr("menu.dubbing"))
        self.act_dub_toggle = m_dub.addAction(tr("menu.dub_toggle"), self.action_toggle_dub)
        self.act_dub_toggle.setCheckable(True)
        self.act_dub_toggle.setChecked(self.cfg.dub.enabled)
        self.m_dub_target = m_dub.addMenu(tr("menu.dub_target_lang"))
        for code, name, _ in SUPPORTED_LANGUAGES:
            a = self.m_dub_target.addAction(name, lambda _=False, c=code: self.set_dub_target_language(c))
            a.setCheckable(True)
            a.setChecked(code == self.cfg.dub.target_language)
        self.m_dub_src = m_dub.addMenu(tr("menu.dub_source_lang"))
        a_auto = self.m_dub_src.addAction("Auto-detect", lambda: self.set_dub_source_language("auto"))
        a_auto.setCheckable(True)
        a_auto.setChecked(self.cfg.dub.source_language == "auto")
        for code, name, _ in SUPPORTED_LANGUAGES[:15]:
            a = self.m_dub_src.addAction(name, lambda _=False, c=code: self.set_dub_source_language(c))
            a.setCheckable(True)
            a.setChecked(code == self.cfg.dub.source_language)
        m_dub.addSeparator()
        m_dub.addAction(tr("menu.dub_offset_up"), lambda: self.adjust_dub_offset(100))
        m_dub.addAction(tr("menu.dub_offset_down"), lambda: self.adjust_dub_offset(-100))
        m_dub.addAction(tr("menu.dub_settings"), lambda: self.open_settings(tab=2))

        # View
        m_view = mb.addMenu(tr("menu.view"))
        m_view.addAction(tr("menu.playlist"), self.action_toggle_playlist)

        # Tools
        m_tools = mb.addMenu(tr("menu.tools"))
        m_tools.addAction(tr("menu.model_manager"), lambda: self.open_model_manager())
        m_tools.addAction(tr("menu.settings"), lambda: self.open_settings(tab=0))
        m_tools.addAction(tr("menu.media_info"), self.action_media_info)
        m_tools.addAction(tr("menu.diagnostics"), self.action_diagnostics)

        # Help
        m_help = mb.addMenu(tr("menu.help"))
        m_help.addAction(tr("menu.open_logs"), self._action_open_logs)
        m_help.addAction(tr("menu.about"), self._action_about)

    def _action_open_logs(self) -> None:
        from .model_manager_dialog import _open_folder_in_os

        _open_folder_in_os(self.paths.logs_dir)

    def _action_about(self) -> None:
        from .dialogs import show_about_dialog

        show_about_dialog(self)

    def _rebuild_recent_menu(self) -> None:
        self.m_recent.clear()
        items = self.recent_store.items()
        if not items:
            a = self.m_recent.addAction("(Empty)")
            a.setEnabled(False)
        else:
            for item in items:
                label = Path(item).name if "://" not in item else item
                self.m_recent.addAction(label, lambda _=False, p=item: self.open_sources([p]))
            self.m_recent.addSeparator()
            self.m_recent.addAction(tr("menu.clear_recent"), self._clear_recent)

    def _clear_recent(self) -> None:
        self.recent_store.clear()
        self._rebuild_recent_menu()

    # ------------------------------------------------------------------ Signals
    def _connect_signals(self) -> None:
        # mpv -> UI & sync
        self.mpv.time_pos_changed.connect(self._on_time_pos)
        self.mpv.duration_changed.connect(self._on_duration)
        self.mpv.pause_changed.connect(self._on_pause_changed)
        self.mpv.eof_reached.connect(self._on_eof)
        self.mpv.file_loaded.connect(self._on_file_loaded)
        self.mpv.tracks_changed.connect(self._rebuild_track_menus)
        self.mpv.error_occurred.connect(self._on_mpv_error)
        self._stream_resolved.connect(self._on_stream_resolved)

        # Video widget
        self.video_widget.double_clicked.connect(self._toggle_fullscreen_from_mouse)
        self.video_widget.wheel_delta.connect(lambda d: self.adjust_volume(d * 5))
        self.video_widget.files_dropped.connect(self.open_sources)
        self.video_widget.context_menu_requested.connect(self._show_video_context_menu)
        self.video_widget.mouse_moved.connect(self._on_video_mouse_move)
        self.video_widget.loading_overlay.play_without_dub_clicked.connect(self._play_without_dub)

        # Control bar
        self.control_bar.play_pause_clicked.connect(self.action_toggle_play_pause)
        self.control_bar.stop_clicked.connect(self.action_stop)
        self.control_bar.prev_clicked.connect(self.action_prev)
        self.control_bar.next_clicked.connect(self.action_next)
        self.control_bar.seek_requested.connect(self.seek_to)
        self.control_bar.volume_changed.connect(self.set_volume)
        self.control_bar.mute_toggled.connect(self.action_toggle_mute)
        self.control_bar.speed_selected.connect(self.set_playback_speed)
        self.control_bar.subtitle_menu_requested.connect(self._show_subtitle_mode_menu)
        self.control_bar.playlist_clicked.connect(self.action_toggle_playlist)
        self.control_bar.fullscreen_clicked.connect(self._toggle_fullscreen_from_mouse)

        # Dub chip and toggle button
        self.control_bar.dub_toggle_clicked.connect(self.action_toggle_dub)
        chip = self.control_bar.dub_chip
        chip.toggle_requested.connect(self.action_toggle_dub)
        chip.quick_target_lang_changed.connect(self.set_dub_target_language)
        chip.quick_buffer_changed.connect(self.set_dub_buffer)
        chip.quick_strategy_changed.connect(self.set_dub_strategy)
        chip.open_dub_settings_requested.connect(lambda: self.open_settings(tab=2))
        chip.open_diagnostics_requested.connect(self.action_diagnostics)

        # Playlist
        self.playlist_panel.item_activated.connect(self._load_media)
        self.playlist_panel.repeat_changed.connect(self._on_repeat_changed)
        self.playlist_panel.shuffle_changed.connect(self._on_shuffle_changed)

        # Sync & pipeline
        self.sync.state_changed.connect(self._on_dub_state_changed)
        self.sync.caption_changed.connect(self.video_widget.set_caption)
        self.sync.caption_progress_changed.connect(self.video_widget.set_caption_progress)
        self.sync.status_detail.connect(self.control_bar.dub_chip.update_detail)
        self.sync.toast_requested.connect(lambda key: self.video_widget.show_toast(tr(key)))
        self.sync.buffering_changed.connect(self._on_buffering_changed)
        self.sync.status_message.connect(self.status_bar.showMessage)
        self.sync.eof_completed.connect(self._on_dub_eof_completed)

        self.pipeline.stage_changed.connect(self._on_pipeline_stage)
        self.pipeline.dub_script_saved.connect(
            lambda p: self.status_bar.showMessage(f"Full dub script saved: {Path(p).name}", 6000)
        )
        self.pipeline.dub_audio_saved.connect(
            lambda p: self.status_bar.showMessage(f"Compressed dub audio saved: {Path(p).name}", 8000)
        )
        self.pipeline.same_language_detected.connect(self._on_same_language_detected)
        self.pipeline.tts_engine_changed.connect(self._on_tts_engine_changed)
        self.pipeline.translation_provider_changed.connect(self._on_translation_provider_changed)
        self.pipeline.offline_tts_warning.connect(self._on_offline_tts_warning)
        self._dub_coverage_timer = QTimer(self)
        self._dub_coverage_timer.setSingleShot(True)
        self._dub_coverage_timer.setInterval(80)
        self._dub_coverage_timer.timeout.connect(self._refresh_dub_coverage_bar)
        self.pipeline.coverage_changed.connect(self._schedule_dub_coverage_refresh)
        self.timeline.timeline_updated.connect(self._schedule_dub_coverage_refresh)
        self.timeline.ready_until_changed.connect(self._on_ready_until_changed)

    def _bind_shortcuts(self) -> None:
        for sc in self._shortcuts_list:
            sc.setParent(None)
            sc.deleteLater()
        self._shortcuts_list.clear()

        actions_map = {
            "play_pause": self.action_toggle_play_pause,
            "play_pause_alt": self.action_toggle_play_pause,
            "open_file": self.action_open_files,
            "open_url": self.action_open_url,
            "seek_back_short": lambda: self.seek_relative(-self.cfg.player.seek_short),
            "seek_fwd_short": lambda: self.seek_relative(self.cfg.player.seek_short),
            "seek_back_tiny": lambda: self.seek_relative(-1),
            "seek_fwd_tiny": lambda: self.seek_relative(1),
            "seek_back_long": lambda: self.seek_relative(-self.cfg.player.seek_long),
            "seek_fwd_long": lambda: self.seek_relative(self.cfg.player.seek_long),
            "volume_up": lambda: self.adjust_volume(5),
            "volume_down": lambda: self.adjust_volume(-5),
            "mute": self.action_toggle_mute,
            "fullscreen": self.action_toggle_fullscreen,
            "toggle_playlist": self.action_toggle_playlist,
            "always_on_top": self.action_toggle_ontop,
            "next_track": self.action_next,
            "prev_track": self.action_prev,
            "speed_down": lambda: self.set_playback_speed(self.mpv.speed - 0.25),
            "speed_up": lambda: self.set_playback_speed(self.mpv.speed + 0.25),
            "speed_reset": lambda: self.set_playback_speed(1.0),
            "frame_back": lambda: self.mpv.frame_step(False),
            "frame_fwd": lambda: self.mpv.frame_step(True),
            "screenshot": self.action_screenshot,
            "ab_loop": self.action_ab_loop,
            "media_info": self.action_media_info,
            "sub_track": self.action_cycle_sub_track,
            "sub_visible": self.action_toggle_sub_visible,
            "audio_track": self.action_cycle_audio_track,
            "sub_delay_down": lambda: self.adjust_sub_delay(-0.1),
            "sub_delay_up": lambda: self.adjust_sub_delay(0.1),
            "audio_delay_down": lambda: self.adjust_audio_delay(-0.1),
            "audio_delay_up": lambda: self.adjust_audio_delay(0.1),
            "toggle_dub": self.action_toggle_dub,
            "replay_sentence": self.action_replay_sentence,
            "dub_offset_down": lambda: self.adjust_dub_offset(-100),
            "dub_offset_up": lambda: self.adjust_dub_offset(100),
            "dub_settings": lambda: self.open_settings(tab=2),
            "settings": lambda: self.open_settings(tab=0),
            "quit": self.close,
        }
        for key, fn in actions_map.items():
            seq = self.cfg.shortcuts.get(key, "")
            if seq:
                sc = QShortcut(QKeySequence(seq), self)
                sc.activated.connect(fn)
                self._shortcuts_list.append(sc)

        fs_seq_str = (self.cfg.shortcuts.get("fullscreen", "") or "").strip()
        self._fullscreen_key_seq = QKeySequence(fs_seq_str) if fs_seq_str else QKeySequence()

        # Esc always exits fullscreen across child/native widgets unless a modal/popup is open
        esc = QShortcut(QKeySequence("Escape"), self)
        esc.setContext(Qt.ShortcutContext.ApplicationShortcut)
        esc.activated.connect(self._exit_fullscreen_from_shortcut)
        self._shortcuts_list.append(esc)

    def _exit_fullscreen_from_shortcut(self) -> None:
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            return
        if self.isFullScreen() or self._in_fullscreen:
            self._exit_fullscreen(reason="escape_shortcut")

    # ------------------------------------------------------------------ Media loading
    @staticmethod
    def _scan_media_dir(root: Path) -> list[str]:
        """Fast recursive directory scan via os.scandir avoiding per-file stat overhead."""
        found: list[str] = []
        exts = MEDIA_EXTENSIONS
        stack = [os.fspath(root)]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    entries = sorted(it, key=lambda e: e.name.lower())
                    subdirs: list[str] = []
                    for ent in entries:
                        try:
                            if ent.is_dir(follow_symlinks=False):
                                subdirs.append(ent.path)
                            elif (
                                ent.is_file()
                                and os.path.splitext(ent.name)[1].lower() in exts
                                and not is_dub_sidecar_file(ent.name)
                            ):
                                found.append(ent.path)
                        except OSError:
                            continue
                    # Push in reverse so earlier alphabetical folders pop first cleanly
                    for sub in reversed(subdirs):
                        stack.append(sub)
            except OSError:
                continue
        return found

    def open_sources(self, sources: list[str], *, replace: bool = False) -> None:
        expanded: list[str] = []
        for src in sources:
            src_s = (src or "").strip()
            if not src_s:
                continue
            if "://" not in src_s and not src_s.startswith("\\\\"):
                try:
                    p = Path(src_s)
                    if p.is_dir():
                        expanded.extend(self._scan_media_dir(p))
                        continue
                except OSError:
                    pass
            expanded.append(src_s)
        non_sidecars = [s for s in expanded if not is_dub_sidecar_file(s)]
        if non_sidecars:
            expanded = non_sidecars
        if not expanded:
            return
        if replace:
            self.playlist_panel.set_items(expanded)
            self.playlist_panel.play_row(0)
        else:
            self.playlist_panel.add_items(expanded, play_first=True)

    def bring_to_front(self) -> None:
        """Restore and focus the existing window across Linux, Windows, and macOS."""
        if self.isMinimized():
            self.setWindowState(
                (self.windowState() & ~Qt.WindowState.WindowMinimized)
                | Qt.WindowState.WindowActive
            )
            if not self.isFullScreen():
                self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()
        if sys.platform.startswith("win"):
            try:
                bring_windows_window_to_front(int(self.winId()))
            except Exception:
                pass

    def open_external_sources(self, sources: list[str]) -> None:
        """Handle files opened externally (OS file manager / Finder / single-instance IPC)."""
        if sources:
            self.open_sources(sources, replace=True)
        self.bring_to_front()

    def _reset_seek_state(self) -> None:
        self._seek_preview_timer.stop()
        self._seek_settle_timer.stop()
        self._seek_scrubbing = False
        self._pending_seek_target = None
        self._seek_osd_accum = 0.0
        self._last_osd_sign = 0

    def _load_media(self, source: str) -> None:
        if self._current_source and self.cfg.player.resume_position:
            self.resume_store.set(self._current_source, self.mpv.time_pos)

        self._reset_seek_state()
        self._load_generation += 1
        token = self._load_generation
        self._resolving_stream = False
        self._stream_probe_retries = 0

        self.sync.stop()
        self._pre_dub_seek_pos = None
        self._current_source = source
        self._current_duration = 0.0
        self._pregenerated_captions.clear()
        self._pregen_starts.clear()
        self._using_pregenerated_opus = False
        self._last_tracks_sig = None
        self._refresh_dub_coverage_bar()
        self.video_widget.set_caption("", "")
        self.video_widget.set_idle(False)
        self.playlist_panel.set_current_source(source)
        self.recent_store.add(source)
        self._rebuild_recent_menu()

        needs_extract = False
        if "://" in source:
            from ..dub.stream import StreamManager

            needs_extract = StreamManager.needs_extraction(source)

        if needs_extract:
            self._resolving_stream = True
            self._dub_starting_for_file = False
            self.mpv.stop()
            self.control_bar.set_media_loaded(False)
            self.control_bar.set_position(0.0)
            self.control_bar.set_duration(0.0)
            self.video_widget.loading_overlay.show_stage("Resolving stream URL…")
            self._set_title_if_changed(f"Resolving stream… — {APP_NAME}")
            self.status_bar.showMessage(f"Resolving stream: {source}")
            run_in_thread(self._resolve_stream_worker, token, source)
            return

        self._begin_mpv_load(source, None)

    def _resolve_stream_worker(self, token: int, source: str) -> None:
        try:
            from ..dub.stream import StreamManager

            resolved = StreamManager.resolve_playback_source(source)
            payload: object = resolved
        except Exception as exc:
            payload = exc
        try:
            self._stream_resolved.emit(token, source, payload)
        except RuntimeError:
            pass

    def _on_stream_resolved(self, token: int, source: str, payload: object) -> None:
        if token != self._load_generation or self._current_source != source:
            return
        self._resolving_stream = False
        if isinstance(payload, Exception):
            logger.error("Failed to resolve stream %s: %s", source, payload)
            self._dub_starting_for_file = False
            self._current_source = ""
            self.control_bar.set_media_loaded(False)
            self.control_bar.set_position(0.0)
            self.control_bar.set_duration(0.0)
            self.video_widget.loading_overlay.hide_overlay()
            self.video_widget.set_idle(True)
            self._set_title_if_changed(APP_NAME)
            self.status_bar.showMessage(f"Stream error: {payload}", 10000)
            self.video_widget.show_toast(f"Failed to open stream: {payload}", 6000)
            return
        from ..dub.stream import PlaybackStream

        if isinstance(payload, PlaybackStream):
            self._begin_mpv_load(source, payload)

    def _begin_mpv_load(self, source: str, stream: PlaybackStream | None = None) -> None:
        video_url = stream.video_url if stream is not None else source
        audio_url = stream.audio_url if stream is not None else None
        stream_title = stream.title if stream is not None else ""
        http_headers = stream.http_headers if stream is not None else None
        self._current_duration = float((stream.duration if stream is not None else 0.0) or 0.0)
        self.control_bar.set_media_loaded(True)
        if self._current_duration > 0:
            self.control_bar.set_duration(self._current_duration)
        start_pos = self.resume_store.get(source) if self.cfg.player.resume_position else 0.0
        dub_on = self.cfg.dub.enabled and self.model_manager.is_installed(self.cfg.model.id, self.cfg.model.dir)
        self._dub_starting_for_file = dub_on

        if dub_on:
            self.video_widget.loading_overlay.show_stage("dub.stage.model")
            self.control_bar.set_paused(True)
            self.mpv.set_mute(True)
            self.mpv.set_volume(0.0)
            self.mpv.load(
                video_url,
                start_paused=True,
                start_pos=start_pos,
                audio_url=audio_url,
                title=stream_title or None,
                http_headers=http_headers or None,
            )
        else:
            self.video_widget.loading_overlay.hide_overlay()
            self.control_bar.set_paused(False)
            self.mpv.load(
                video_url,
                start_paused=False,
                start_pos=start_pos,
                audio_url=audio_url,
                title=stream_title or None,
                http_headers=http_headers or None,
            )

        title = stream_title or (Path(source).name if "://" not in source else source)
        self._set_title_if_changed(f"{title} — {APP_NAME}")

    def _on_mpv_error(self, message: str) -> None:
        logger.error("mpv playback error for %s: %s", self._current_source, message)
        if self._dub_starting_for_file:
            self._dub_starting_for_file = False
            self.sync.stop()
        if self.mpv.duration <= 0:
            self._current_source = ""
            self.control_bar.set_media_loaded(False)
            self.control_bar.set_position(0.0)
            self.control_bar.set_duration(0.0)
            self.video_widget.set_idle(True)
        self.video_widget.loading_overlay.hide_overlay()
        self.status_bar.showMessage(f"Playback error: {message}", 10000)
        self.video_widget.show_toast(f"Playback failed: {message}", 6000)

    def _set_title_if_changed(self, title: str) -> None:
        if title != self._last_title:
            self._last_title = title
            self.setWindowTitle(title)

    def _on_file_loaded(self) -> None:
        self._rebuild_track_menus()
        if self.mpv.media_title:
            self._set_title_if_changed(f"{self.mpv.media_title} — {APP_NAME}")

        if self._current_source and not self._dub_starting_for_file:
            if self.pipeline.restore_saved_state_preview(
                self._current_source,
                self._current_duration or self.mpv.duration or 0.0,
                self.mpv.get_current_audio_track_index(),
                self.mpv.time_pos,
            ):
                self._refresh_dub_coverage_bar()
                self._update_preserved_caption(self.mpv.time_pos)

        if not self._dub_starting_for_file:
            self.control_bar.set_paused(self.mpv.is_paused)
            return
        self._dub_starting_for_file = False

        atracks = self.mpv.get_audio_tracks()
        if not atracks:
            if "://" in (self._current_source or "") and self._stream_probe_retries < 6:
                self._stream_probe_retries += 1
                self._dub_starting_for_file = True
                tok = self._load_generation
                QTimer.singleShot(
                    350,
                    self,
                    lambda t=tok: None if (self._closing or t != self._load_generation) else self._on_file_loaded(),
                )
                return
            self._stream_probe_retries = 0
            self.video_widget.loading_overlay.hide_overlay()
            self.video_widget.show_toast(tr("dub.no_audio_track"))
            self.mpv.play()
            self.control_bar.set_paused(False)
            return
        self._stream_probe_retries = 0

        dur = self.mpv.duration or self._current_duration
        if dur <= 0:
            # Wait briefly for duration property
            tok = self._load_generation
            QTimer.singleShot(
                250,
                self,
                lambda t=tok: None if (self._closing or t != self._load_generation) else self._start_dub_after_duration(),
            )
            return
        self._start_dub_after_duration()

    def _valid_pregenerated_opus_path(
        self,
        source_path: str,
        duration: float,
        track_idx: int,
    ) -> Path | None:
        """Return validated `.dub.opus` path, unlinking it for self-healing if clips are corrupt."""
        opus_path = dub_audio_sidecar_path(source_path)
        if opus_path is None or not opus_path.exists() or opus_path.stat().st_size <= 0:
            return None
        sidecar_path = DubPipeline._dub_sidecar_path(source_path)
        sidecar_valid = (
            sidecar_path is None
            or not sidecar_path.exists()
            or DubPipeline._load_dub_sidecar(
                sidecar_path,
                self.cfg.dub.target_language,
                duration=duration,
                require_complete=True,
            ) is not None
        )
        if not sidecar_valid:
            return None
        chk_corrupt = getattr(getattr(self, "pipeline", None), "has_corrupt_saved_clips", None)
        if callable(chk_corrupt) and chk_corrupt(source_path, duration, track_idx):
            logger.info(
                "Saved dub cache has missing/truncated clips for %s; invalidating .dub.opus to self-heal.",
                source_path,
            )
            try:
                opus_path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        return opus_path

    def _start_dub_after_duration(self) -> None:
        if not self.cfg.dub.enabled or not self._current_source:
            return
        dur = self.mpv.duration or self._current_duration or 3600.0
        pos = self.mpv.time_pos
        if self._pre_dub_seek_pos is not None:
            pos = max(0.0, min(dur, self._pre_dub_seek_pos))
            self._pre_dub_seek_pos = None
            if abs(self.mpv.time_pos - pos) > 0.5:
                self.mpv.seek(pos, relative=False, precision="exact")
        if dur > 3.0 and pos >= dur - 2.5:
            pos = 0.0
            self.mpv.seek(0.0, relative=False)

        track_idx = self.mpv.get_current_audio_track_index()
        # Fast-path: if compressed .dub.opus exists, matches a COMPLETE .dub script, and clips are intact
        opus_path = self._valid_pregenerated_opus_path(self._current_source, dur, track_idx)
        if opus_path is not None:
            self._unload_idle_ml_weights()
            self._using_pregenerated_opus = True
            atracks = self.mpv.get_audio_tracks()
            ext_track = next((t for t in atracks if t.get("external")), None)
            if ext_track is not None:
                self.mpv.set_audio_track(ext_track["id"])
            else:
                self.mpv.add_external_audio(str(opus_path))
            self.mpv.set_mute(self.control_bar._muted)
            self.mpv.set_volume(self.cfg.player.volume)
            self._load_pregenerated_captions(self._current_source)
            self.video_widget.loading_overlay.hide_overlay()
            self.control_bar.dub_chip.set_state("ready")
            self.control_bar.set_dub_enabled(True)
            self._refresh_dub_coverage_bar()
            self.status_bar.showMessage(f"Playing saved dub audio: {opus_path.name}")
            self.mpv.play()
            self.control_bar.set_paused(False)
            return

        self._ml_idle_timer.stop()
        self.sync.start_for_media(self._current_source, dur, pos, track_idx)

    def _load_pregenerated_captions(self, video_path: str) -> None:
        sidecar = DubPipeline._dub_sidecar_path(video_path)
        segs = DubPipeline._load_dub_sidecar(sidecar, self.cfg.dub.target_language)
        if not segs:
            return
        self._pregenerated_captions = sorted(
            (
                (
                    float(s["src_start"]),
                    float(s["src_end"]),
                    str(s.get("dst_text", "")),
                    str(s.get("src_text", "")),
                )
                for s in segs
            ),
            key=lambda x: x[0],
        )
        self._pregen_starts = [item[0] for item in self._pregenerated_captions]

    # ------------------------------------------------------------------ Actions
    def action_open_files(self) -> None:
        exts = " ".join(f"*{e}" for e in MEDIA_EXTENSIONS)
        all_pat = "*.*" if sys.platform.startswith("win") else "*"
        files, _ = QFileDialog.getOpenFileNames(
            self, "Open Media", "", f"Media Files ({exts});;All Files ({all_pat})"
        )
        if files:
            self.open_sources(files)

    def action_open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Folder")
        if folder:
            self.open_sources([folder])

    def _unload_idle_ml_weights(self, *, non_blocking: bool = False) -> None:
        """Unload Whisper/Mithi weights when dubbing is idle, disabled, or using `.dub.opus`."""
        if self.sync.is_active:
            return
        asr_mod = sys.modules.get("livedub.dub.asr")
        if asr_mod is not None:
            asr_cls = getattr(asr_mod, "ASREngine", None)
            inst = getattr(asr_cls, "_instance", None) if asr_cls is not None else None
            if inst is not None:
                try:
                    inst.unload(non_blocking=non_blocking)
                except Exception:
                    pass
        tts_mod = sys.modules.get("livedub.dub.tts")
        if tts_mod is not None:
            mithi_cls = getattr(tts_mod, "MithiProvider", None)
            if mithi_cls is not None and getattr(mithi_cls, "_model", None) is not None:
                try:
                    mithi_cls.unload(non_blocking=non_blocking)
                except Exception:
                    pass

    def action_open_url(self) -> None:
        from .dialogs import OpenUrlDialog

        dlg = OpenUrlDialog(self)
        try:
            if dlg.exec() and dlg.url():
                self.open_sources([dlg.url()])
        finally:
            dlg.deleteLater()

    def action_stop(self) -> None:
        self._reset_seek_state()
        self._load_generation += 1
        self._resolving_stream = False
        self._dub_starting_for_file = False
        self._stream_probe_retries = 0
        if self._current_source and self.cfg.player.resume_position:
            self.resume_store.set(self._current_source, self.mpv.time_pos)
        self.sync.stop()
        self._pre_dub_seek_pos = None
        self.video_widget.loading_overlay.hide_overlay()
        self.mpv.stop()
        self._current_source = ""
        self._using_pregenerated_opus = False
        self._pregenerated_captions.clear()
        self._refresh_dub_coverage_bar()
        self._pregen_starts.clear()
        self._last_tracks_sig = None
        self.control_bar.set_media_loaded(False)
        self.control_bar.set_position(0.0)
        self.control_bar.set_duration(0.0)
        self.video_widget.set_idle(True)
        self._set_title_if_changed(APP_NAME)

    def action_next(self) -> None:
        nxt = self.playlist_panel.next_source(auto_advance=False)
        if nxt:
            self._load_media(nxt)

    def action_prev(self) -> None:
        prv = self.playlist_panel.prev_source()
        if prv:
            self._load_media(prv)

    def _notify_dub_seek(self, target: float) -> None:
        if self.sync.is_active:
            inside = self.sync.handle_seek(
                target,
                self._current_source,
                self._current_duration or self.mpv.duration or 3600.0,
                self.mpv.get_current_audio_track_index(),
            )
            if inside:
                self.video_widget.loading_overlay.hide_overlay()
            else:
                self.video_widget.loading_overlay.show_stage("dub.stage.extract")
        elif self._dub_starting_for_file:
            self._pre_dub_seek_pos = max(0.0, float(target))

    def seek_to(self, seconds: float) -> None:
        self._reset_seek_state()
        dur = self._current_duration or self.mpv.duration
        target = max(0.0, min(dur, seconds) if dur > 0 else seconds)
        if self.mpv.is_eof and dur > 0 and target >= dur - 0.05:
            return
        self.mpv.seek(target, relative=False, precision="exact")
        self._last_seek_dispatch_ts = time.monotonic()
        self.control_bar.set_position(target)
        self._notify_dub_seek(target)

    def seek_relative(self, delta: float) -> None:
        if not self._current_source or self._resolving_stream:
            return
        delta = float(delta)
        if delta == 0.0:
            return

        now = time.monotonic()
        dt = now - self._last_seek_input_ts

        dur = self._current_duration or self.mpv.duration
        if self._pending_seek_target is not None and (
            self._seek_scrubbing
            or self._seek_settle_timer.isActive()
            or self.mpv.is_seek_in_flight
            or dt < 0.75
        ):
            base = self._pending_seek_target
        elif self.mpv.is_eof and dur > 0:
            base = dur
        else:
            base = self.mpv.time_pos

        target = max(0.0, base + delta)
        if dur > 0:
            target = min(dur, target)
        actual_delta = target - base

        # Never advance/accumulate past EOF (or below 00:00), and avoid false dub buffering at EOF
        if (delta > 0 and self.mpv.is_eof) or abs(actual_delta) < 0.05:
            if self._seek_scrubbing and abs(self._seek_osd_accum) >= 0.5:
                self._seek_settle_timer.start()
            return

        self._last_seek_input_ts = now
        self._pending_seek_target = target
        self.control_bar.set_position(target)

        direction = 1 if actual_delta > 0 else -1
        if dt >= 0.45 or direction != self._last_osd_sign:
            self._seek_osd_accum = actual_delta
        else:
            self._seek_osd_accum += actual_delta
        self._last_osd_sign = direction

        icon_name = "seek_forward" if direction > 0 else "seek_backward"
        if dt >= 0.15 and not self._seek_scrubbing and not self.mpv.is_seek_in_flight:
            if abs(self._seek_osd_accum) > abs(actual_delta) + 0.1:
                sign = "+" if self._seek_osd_accum > 0 else ""
                self.video_widget.show_osd(
                    f"{sign}{self._seek_osd_accum:.0f}s",
                    800,
                    icon_name=icon_name,
                    detail=format_time(target),
                    icon_color="#fb923c",
                )
            else:
                sign = "+" if actual_delta > 0 else ""
                self.video_widget.show_osd(
                    f"{sign}{actual_delta:.0f}s",
                    800,
                    icon_name=icon_name,
                    icon_color="#fb923c",
                )

            self._seek_preview_timer.stop()
            self._seek_settle_timer.stop()
            self.mpv.seek(target, relative=False, precision="exact")
            self._last_seek_dispatch_ts = now
            self._notify_dub_seek(target)
            return

        # Held key / rapid scrubbing: throttle keyframe previews and settle on exact seek
        self._seek_scrubbing = True
        sign = "+" if self._seek_osd_accum > 0 else ""
        self.video_widget.show_osd(
            f"{sign}{self._seek_osd_accum:.0f}s",
            800,
            icon_name=icon_name,
            detail=format_time(target),
            icon_color="#fb923c",
        )
        if not self.mpv.is_seek_in_flight and (now - self._last_seek_dispatch_ts) >= 0.085:
            self._seek_preview_timer.stop()
            self.mpv.seek(target, relative=False, precision="keyframes")
            self._last_seek_dispatch_ts = now
        elif not self._seek_preview_timer.isActive():
            self._seek_preview_timer.start()

        self._seek_settle_timer.start()

    def _flush_seek_preview(self) -> None:
        if not self._seek_scrubbing or self._pending_seek_target is None:
            return
        if self.mpv.is_seek_in_flight:
            self._seek_preview_timer.start()
            return
        self.mpv.seek(self._pending_seek_target, relative=False, precision="keyframes")
        self._last_seek_dispatch_ts = time.monotonic()

    def _settle_pending_seek(self) -> None:
        self._seek_preview_timer.stop()
        target = self._pending_seek_target
        was_scrubbing = self._seek_scrubbing
        self._seek_scrubbing = False
        if target is None or not self._current_source:
            self._pending_seek_target = None
            return
        if was_scrubbing or self.mpv.is_seek_in_flight:
            self.mpv.seek(target, relative=False, precision="exact")
            self._last_seek_dispatch_ts = time.monotonic()
            self._notify_dub_seek(target)

    def set_volume(self, vol: int) -> None:
        vol = max(0, min(130, int(vol)))
        self.cfg.player.volume = vol
        self.control_bar.set_volume(vol)
        self.sync.set_user_volume(vol)

    def adjust_volume(self, delta: int) -> None:
        self.set_volume(self.cfg.player.volume + delta)
        vol = self.cfg.player.volume
        icon_name = "volume_muted" if vol <= 0 else ("volume_low" if vol <= 50 else "volume_high")
        self.video_widget.show_osd(f"{vol}%", 800, icon_name=icon_name)

    def action_toggle_mute(self) -> None:
        muted = not self.control_bar._muted
        self.control_bar.set_muted(muted)
        self.sync.set_user_mute(muted)
        if muted:
            self.video_widget.show_osd("Muted", 800, icon_name="volume_muted", icon_color="#f87171")
        else:
            vol = self.cfg.player.volume
            icon_name = "volume_muted" if vol <= 0 else ("volume_low" if vol <= 50 else "volume_high")
            self.video_widget.show_osd(f"{vol}%", 800, icon_name=icon_name)

    def set_playback_speed(self, speed: float) -> None:
        spd = round(max(0.25, min(4.0, speed)), 2)
        self.mpv.set_speed(spd)
        self.control_bar.set_speed(spd)
        self.sync.handle_user_speed_change(spd)
        self.video_widget.show_osd(f"{spd:.2g}×", 800, icon_name="speed", icon_color="#fb923c")

    def action_replay_sentence(self) -> None:
        pos = self.mpv.time_pos
        target_pos: float | None = None
        if self.sync.is_active:
            if self.sync._active_seg is not None:
                target_pos = self.sync._active_seg.src_start
            else:
                active_seg = self.timeline.get_segment_at(pos)
                if active_seg is not None:
                    target_pos = active_seg.src_start
                else:
                    span = self.timeline.get_active_speech_span(pos, pad=0.3)
                    if span is not None:
                        target_pos = span.src_start
                    else:
                        all_segs = self.timeline.get_all()
                        for s in reversed(all_segs):
                            if s.src_start <= pos <= s.src_end + 0.5:
                                target_pos = s.src_start
                                break
                            if s.src_end <= pos:
                                target_pos = s.src_start
                                break
        if target_pos is not None:
            self.seek_to(target_pos)
        else:
            self.seek_relative(-5.0)
        self.video_widget.show_osd("Replay Sentence", 800, icon_name="replay", icon_color="#fb923c")

    def action_ab_loop(self) -> None:
        self.video_widget.show_toast(self.mpv.cycle_ab_loop(), 2000)

    def action_rotate_video(self) -> None:
        self._rotation_deg = (self._rotation_deg + 90) % 360
        self.mpv.set_rotation(self._rotation_deg)

    def action_screenshot(self) -> None:
        shot_dir = Path(self.cfg.player.screenshot_dir) if self.cfg.player.screenshot_dir else self.paths.default_screenshot_dir()
        res = self.mpv.take_screenshot(shot_dir)
        if res:
            self.video_widget.show_toast(f"Screenshot saved to {shot_dir}", 2000)
        else:
            self.video_widget.show_toast(f"Failed to save screenshot to {shot_dir}", 2500)

    def action_load_subtitle(self) -> None:
        exts = " ".join(f"*{e}" for e in SUBTITLE_EXTENSIONS)
        all_pat = "*.*" if sys.platform.startswith("win") else "*"
        path, _ = QFileDialog.getOpenFileName(self, "Load Subtitle", "", f"Subtitles ({exts});;All ({all_pat})")
        if path:
            self.mpv.add_external_subtitle(path)

    def _subtitle_mode_labels(self) -> tuple[str, str]:
        tgt_base = (self.cfg.dub.target_language or "bn").split("-")[0].strip().lower()
        tgt_name = LANGUAGE_NAMES.get(tgt_base, tgt_base.upper() or "Dub")
        det_src = getattr(self.pipeline, "_detected_src_lang", None) or self.cfg.dub.source_language
        src_base = (det_src or "en").split("-")[0].strip().lower()
        if src_base == "auto" or not src_base:
            src_name = "English"
        else:
            src_name = LANGUAGE_NAMES.get(src_base, src_base.upper())
        return tgt_name, src_name

    def _current_subtitle_mode(self) -> str:
        dub_on = bool(self.cfg.dub.show_dub_captions)
        src_on = bool(self.cfg.dub.show_source_captions)
        emb_on = bool(self.cfg.player.subtitle_visible)
        if dub_on and src_on:
            return "both"
        if dub_on:
            return "dub"
        if src_on:
            return "source"
        if emb_on:
            return "embedded"
        return "none"

    def _sync_subtitle_ui(self) -> None:
        mode = self._current_subtitle_mode()
        any_on = mode != "none"
        tgt_name, src_name = self._subtitle_mode_labels()
        mode_text = {
            "none": "Off",
            "dub": tgt_name,
            "source": src_name,
            "both": f"{tgt_name} + {src_name}",
            "embedded": "Video Track",
        }.get(mode, "Off")
        if hasattr(self, "act_sub_vis"):
            self.act_sub_vis.setChecked(any_on)
        self.control_bar.set_subtitles_active(any_on, tooltip=f"Subtitles: {mode_text} (V)")

    def set_subtitle_mode(self, mode: str) -> None:
        mode_n = (mode or "none").strip().lower()
        if mode_n == "dub":
            self.cfg.dub.show_dub_captions = True
            self.cfg.dub.show_source_captions = False
            self.cfg.player.subtitle_visible = False
        elif mode_n == "source":
            self.cfg.dub.show_dub_captions = False
            self.cfg.dub.show_source_captions = True
            self.cfg.player.subtitle_visible = False
        elif mode_n == "both":
            self.cfg.dub.show_dub_captions = True
            self.cfg.dub.show_source_captions = True
            self.cfg.player.subtitle_visible = False
        elif mode_n == "embedded":
            self.cfg.dub.show_dub_captions = False
            self.cfg.dub.show_source_captions = False
            self.cfg.player.subtitle_visible = True
        else:
            mode_n = "none"
            self.cfg.dub.show_dub_captions = False
            self.cfg.dub.show_source_captions = False
            self.cfg.player.subtitle_visible = False

        if mode_n != "none":
            self._last_subtitle_mode = mode_n

        self.mpv.set_subtitle_visibility(self.cfg.player.subtitle_visible)
        self.sync.update_config(self.cfg)
        if mode_n in ("none", "embedded"):
            self.video_widget.set_caption("", "")
        elif not self.sync.is_active:
            self._update_preserved_caption(self.mpv.time_pos)
        self._sync_subtitle_ui()
        save_config(self.cfg, self.paths.config_file)

        tgt_name, src_name = self._subtitle_mode_labels()
        toast_map = {
            "none": "Subtitles: Off",
            "dub": f"Subtitles: {tgt_name}",
            "source": f"Subtitles: {src_name}",
            "both": f"Subtitles: {tgt_name} + {src_name}",
            "embedded": "Subtitles: Video Track",
        }
        self.video_widget.show_toast(toast_map[mode_n], 1200)

    def _show_subtitle_mode_menu(self) -> None:
        tgt_name, src_name = self._subtitle_mode_labels()
        cur_mode = self._current_subtitle_mode()
        menu = QMenu(self.control_bar)
        choices = [
            ("none", "None (Off)"),
            ("dub", tgt_name),
            ("source", src_name),
            ("both", f"Both ({tgt_name} + {src_name})"),
        ]
        for key, label in choices:
            act = menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(cur_mode == key)
            act.triggered.connect(lambda _=False, m=key: self.set_subtitle_mode(m))
        tracks = self.mpv.get_subtitle_tracks() if hasattr(self.mpv, "get_subtitle_tracks") else []
        if tracks or cur_mode == "embedded":
            menu.addSeparator()
            act_emb = menu.addAction("Video Subtitle Track")
            act_emb.setCheckable(True)
            act_emb.setChecked(cur_mode == "embedded")
            act_emb.triggered.connect(lambda _=False: self.set_subtitle_mode("embedded"))
        try:
            menu.exec(self.control_bar.btn_subs.mapToGlobal(self.control_bar.btn_subs.rect().topLeft()))
        finally:
            menu.deleteLater()

    def action_toggle_sub_visible(self) -> None:
        if self._current_subtitle_mode() != "none":
            self._last_subtitle_mode = self._current_subtitle_mode()
            self.set_subtitle_mode("none")
        else:
            restore = self._last_subtitle_mode if self._last_subtitle_mode != "none" else "dub"
            self.set_subtitle_mode(restore)

    def adjust_sub_delay(self, delta_s: float) -> None:
        new_d = self.mpv.get_subtitle_delay() + delta_s
        self.mpv.set_subtitle_delay(new_d)
        self.video_widget.show_toast(f"Subtitle delay: {new_d * 1000:+.0f} ms", 1200)

    def adjust_audio_delay(self, delta_s: float) -> None:
        new_d = self.mpv.get_audio_delay() + delta_s
        self.mpv.set_audio_delay(new_d)
        self.video_widget.show_toast(f"Audio delay: {new_d * 1000:+.0f} ms", 1200)

    def adjust_dub_offset(self, delta_ms: int) -> None:
        self.cfg.dub.audio_offset_ms = max(-2000, min(2000, self.cfg.dub.audio_offset_ms + delta_ms))
        self.video_widget.show_toast(f"Dub offset: {self.cfg.dub.audio_offset_ms:+d} ms", 1200)

    def action_cycle_audio_track(self) -> None:
        tracks = self.mpv.get_audio_tracks()
        if not tracks:
            return
        cur_idx = self.mpv.get_current_audio_track_index()
        nxt = tracks[(cur_idx + 1) % len(tracks)]
        self.select_audio_track(nxt["id"])

    def select_audio_track(self, track_id: int) -> None:
        self.mpv.set_audio_track(track_id)
        if self.sync.is_active and self._current_source:
            self.sync.reanchor(
                self._current_source,
                self._current_duration or 3600.0,
                self.mpv.get_current_audio_track_index(),
            )

    def action_cycle_sub_track(self) -> None:
        tracks = self.mpv.get_subtitle_tracks()
        if not tracks:
            return
        cur_idx = -1
        for i, t in enumerate(tracks):
            if t.get("selected"):
                cur_idx = i
                break
        nxt = tracks[(cur_idx + 1) % len(tracks)]
        self.mpv.set_subtitle_track(nxt["id"])

    # ------------------------------------------------------------------ Dubbing control
    def action_toggle_dub(self) -> None:
        if not self.cfg.dub.enabled:
            if not self.model_manager.is_installed(self.cfg.model.id, self.cfg.model.dir):
                self.open_model_manager(banner_msg=tr("dub.need_model"))
                self.act_dub_toggle.setChecked(False)
                self.control_bar.set_dub_enabled(False)
                return
            from .dialogs import show_privacy_note_if_needed

            if not show_privacy_note_if_needed(self.cfg, self):
                self.act_dub_toggle.setChecked(False)
                self.control_bar.set_dub_enabled(False)
                return
            self.cfg.dub.enabled = True
            self._ml_idle_timer.stop()
            self.act_dub_toggle.setChecked(True)
            self.control_bar.set_dub_enabled(True)
            if self._current_source:
                if self._resolving_stream:
                    self._dub_starting_for_file = True
                    self.video_widget.loading_overlay.show_stage("dub.stage.model")
                    self.video_widget.show_toast("Dubbing enabled — starting once stream loads", 2000)
                    return
                atracks = self.mpv.get_audio_tracks()
                if not atracks:
                    self.video_widget.show_toast(tr("dub.no_audio_track"))
                else:
                    dur = self._current_duration or self.mpv.duration or 3600.0
                    track_idx = self.mpv.get_current_audio_track_index()
                    opus_path = self._valid_pregenerated_opus_path(self._current_source, dur, track_idx)
                    if opus_path is not None:
                        self._unload_idle_ml_weights()
                        self._using_pregenerated_opus = True
                        ext_track = next((t for t in atracks if t.get("external")), None)
                        if ext_track is not None:
                            self.mpv.set_audio_track(ext_track["id"])
                        else:
                            self.mpv.add_external_audio(str(opus_path))
                        self.mpv.set_mute(self.control_bar._muted)
                        self.mpv.set_volume(self.cfg.player.volume)
                        self._load_pregenerated_captions(self._current_source)
                        self.video_widget.loading_overlay.hide_overlay()
                        self.control_bar.dub_chip.set_state("ready")
                        self._refresh_dub_coverage_bar()
                        self.status_bar.showMessage(f"Playing saved dub audio: {opus_path.name}")
                        self.video_widget.show_toast("Dubbing enabled", 1500)
                    else:
                        self.video_widget.loading_overlay.show_stage("dub.stage.model")
                        self.mpv.pause()
                        self.sync.start_for_media(
                            self._current_source,
                            dur,
                            self.mpv.time_pos,
                            track_idx,
                        )
                        self.video_widget.show_toast("Dubbing enabled", 1500)
        else:
            was_internal_pause = self.sync.is_active and self.sync.is_internal_pause()
            self.cfg.dub.enabled = False
            self.act_dub_toggle.setChecked(False)
            self.control_bar.set_dub_enabled(False)
            self.control_bar.dub_chip.set_state("off")
            self._using_pregenerated_opus = False
            self.sync.stop()
            self._pre_dub_seek_pos = None
            self._refresh_dub_coverage_bar()
            self._update_preserved_caption(self.mpv.time_pos)
            self.video_widget.loading_overlay.hide_overlay()
            # Restore original internal audio track in mpv so user can hear the original main stream audio
            atracks = self.mpv.get_audio_tracks()
            orig_track = next((t for t in atracks if not t.get("external")), None)
            if orig_track is not None:
                self.mpv.set_audio_track(orig_track["id"])
            elif atracks:
                self.mpv.set_audio_track(atracks[0]["id"])
            self.mpv.set_mute(self.control_bar._muted)
            self.mpv.set_volume(self.cfg.player.volume)
            if was_internal_pause:
                self.mpv.play()
            self.control_bar.set_paused(self.mpv.is_paused)
            self._ml_idle_timer.start()
            self.video_widget.show_toast("Dubbing disabled — state & subtitles preserved", 1800)
            self.status_bar.showMessage("Dubbing disabled — playing original audio (state preserved)", 3000)

    def _play_without_dub(self) -> None:
        self.cfg.dub.enabled = False
        self.act_dub_toggle.setChecked(False)
        self.control_bar.set_dub_enabled(False)
        self.control_bar.dub_chip.set_state("off")
        self._using_pregenerated_opus = False
        self.sync.stop()
        self._ml_idle_timer.start()
        self._pre_dub_seek_pos = None
        self._refresh_dub_coverage_bar()
        self.video_widget.loading_overlay.hide_overlay()
        self.control_bar.set_paused(self.mpv.is_paused)
        atracks = self.mpv.get_audio_tracks()
        orig_track = next((t for t in atracks if not t.get("external")), None)
        if orig_track is not None:
            self.mpv.set_audio_track(orig_track["id"])
        elif atracks:
            self.mpv.set_audio_track(atracks[0]["id"])
        self.mpv.set_mute(self.control_bar._muted)
        self.mpv.set_volume(self.cfg.player.volume)
        self.mpv.play()

    def set_dub_target_language(self, code: str) -> None:
        self.cfg.dub.target_language = code
        self._sync_dub_meta()

        def _fetch_voices():
            return list_voices_cached(self.tts, self.cache.cache_dir)

        def _on_voices(voices) -> None:
            if self._closing or self.cfg.dub.target_language != code:
                return
            self.cfg.tts.voice = pick_default_voice(code, self.cfg.tts.voice_by_language, voices)
            self.cfg.tts.voice_by_language[code] = self.cfg.tts.voice
            self._sync_dub_meta()
            if self.sync.is_active and self._current_source:
                self.sync.reanchor(
                    self._current_source,
                    self._current_duration or 3600.0,
                    self.mpv.get_current_audio_track_index(),
                )

        run_in_thread(_fetch_voices, on_finished=_on_voices)

    def set_dub_source_language(self, code: str) -> None:
        self.cfg.dub.source_language = code
        if self.sync.is_active and self._current_source:
            self.sync.reanchor(
                self._current_source,
                self._current_duration or 3600.0,
                self.mpv.get_current_audio_track_index(),
            )

    def set_dub_buffer(self, sec: int) -> None:
        self.cfg.dub.buffer_seconds = sec
        self._sync_dub_meta()

    def set_dub_strategy(self, strat: str) -> None:
        self.cfg.dub.overflow_strategy = strat
        self._sync_dub_meta()
        self.sync.update_config(self.cfg)

    def _sync_dub_meta(self) -> None:
        self.control_bar.dub_chip.configure_meta(
            self.cfg.dub.target_language,
            self.cfg.tts.voice,
            self.cfg.dub.buffer_seconds,
            self.cfg.dub.overflow_strategy,
        )

    # ------------------------------------------------------------------ Fullscreen / UI helpers
    _MOUSE_FS_DEBOUNCE_S = 0.35
    _WIN_FS_SETTLE_GUARD_S = 0.60

    def _toggle_fullscreen_from_mouse(self) -> None:
        """Toggle fullscreen from mouse click / double-click smoothly.

        On Windows, resizing a window synchronously inside WM_LBUTTONDBLCLK or
        WM_LBUTTONUP mutates the window out from under the active cursor / pressed
        button. Deferring until after mouse release finishes the click sequence
        cleanly, and a short cooldown blocks bounced duplicate double-clicks.
        """
        now = time.monotonic()
        if (now - self._last_mouse_fs_toggle_ts) < self._MOUSE_FS_DEBOUNCE_S:
            logger.debug(
                "Ignoring bounced mouse fullscreen toggle (elapsed=%.3fs)",
                now - self._last_mouse_fs_toggle_ts,
            )
            return
        if not sys.platform.startswith("win"):
            self._last_mouse_fs_toggle_ts = now
            self.action_toggle_fullscreen()
            return
        if self._fullscreen_mouse_pending:
            logger.debug("Ignoring duplicate pending mouse fullscreen toggle")
            return
        self._fullscreen_mouse_pending = True
        self._finish_deferred_fullscreen_toggle(retries_left=12)

    def _finish_deferred_fullscreen_toggle(self, retries_left: int = 0) -> None:
        if not self._fullscreen_mouse_pending or self._closing:
            self._fullscreen_mouse_pending = False
            return
        if retries_left > 0 and (QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
            QTimer.singleShot(15, self, lambda r=retries_left - 1: self._finish_deferred_fullscreen_toggle(r))
            return
        QTimer.singleShot(0, self, self._run_deferred_fullscreen_toggle)

    def _run_deferred_fullscreen_toggle(self) -> None:
        if not self._fullscreen_mouse_pending or self._closing:
            self._fullscreen_mouse_pending = False
            return
        self._fullscreen_mouse_pending = False
        now = time.monotonic()
        if (now - self._last_mouse_fs_toggle_ts) < self._MOUSE_FS_DEBOUNCE_S:
            logger.debug(
                "Ignoring bounced deferred mouse fullscreen toggle (elapsed=%.3fs)",
                now - self._last_mouse_fs_toggle_ts,
            )
            return
        self._last_mouse_fs_toggle_ts = now
        self.action_toggle_fullscreen()

    def _enter_qt_fullscreen(self) -> None:
        # On Windows, avoid leaving WindowMaximized OR'd with WindowFullScreen when entering
        # from a maximized window; Qt's QWindowsWindow handles a pure WindowFullScreen state
        # cleanly without conflicting WS_MAXIMIZE/WS_BORDER style mutations.
        if sys.platform.startswith("win") and self._pre_fullscreen_was_maximized and self.isVisible():
            clean_state = (
                self.windowState()
                & ~Qt.WindowState.WindowMinimized
                & ~Qt.WindowState.WindowMaximized
            ) | Qt.WindowState.WindowFullScreen
            self.setWindowState(clean_state)
            if not self.isVisible():
                self.show()
        else:
            self.showFullScreen()

    def _reassert_windows_fullscreen(self, epoch: int | None = None) -> None:
        if (
            self._closing
            or not self._in_fullscreen
            or self._fullscreen_transitioning
            or self.isMinimized()
            or self.isFullScreen()
            or (epoch is not None and epoch != self._fullscreen_epoch)
        ):
            return
        logger.info("Re-asserting Windows fullscreen after transient WindowStateChange drop")
        self._fullscreen_transitioning = True
        try:
            if self.isVisible() and self.isMaximized():
                self.setWindowState(
                    (
                        self.windowState()
                        & ~Qt.WindowState.WindowMinimized
                        & ~Qt.WindowState.WindowMaximized
                    )
                    | Qt.WindowState.WindowFullScreen
                )
            else:
                self.showFullScreen()
            self._fullscreen_confirmed = bool(self.isFullScreen())
            self.raise_()
            self.activateWindow()
            self.video_widget.setFocus(Qt.FocusReason.OtherFocusReason)
        finally:
            self._fullscreen_transitioning = False
        if not self.isFullScreen():
            logger.warning("OS rejected fullscreen re-assert; restoring window chrome cleanly")
            self._exit_fullscreen(reason="reassert_rejected")
            return
        self.video_widget._position_overlays()
        self.video_widget.update()

    def action_toggle_fullscreen(self) -> None:
        if self._fullscreen_transitioning:
            return
        self._fullscreen_mouse_pending = False
        if self.isFullScreen() or self._in_fullscreen:
            self._exit_fullscreen(reason="toggle")
        else:
            self._fullscreen_transitioning = True
            try:
                if self.isMinimized():
                    self.showNormal()
                self._pre_fullscreen_was_maximized = self.isMaximized()
                self._pre_fullscreen_geom = self.normalGeometry() if self.isMaximized() else self.geometry()

                target_screen = detect_window_screen(self)

                win_handle = self.windowHandle()
                if win_handle is not None and target_screen is not None and win_handle.screen() != target_screen:
                    win_handle.setScreen(target_screen)

                self._in_fullscreen = True
                self._fullscreen_confirmed = False
                self._fullscreen_reasserted = False
                self._fullscreen_epoch += 1
                self._fullscreen_entered_ts = time.monotonic()
                self.menuBar().hide()
                self.status_bar.hide()
                self.control_bar.show()
                self.control_bar.set_fullscreen(True)
                app_inst = QCoreApplication.instance()
                if app_inst and not self._fullscreen_filter_installed:
                    app_inst.installEventFilter(self)
                    self._fullscreen_filter_installed = True

                # Let Qt6 own Win32 GWL_STYLE / SWP_FRAMECHANGED completely. In PySide6,
                # QWindow has no nativeInterface().setHasBorderInFullScreen(), so mutating
                # WS_BORDER + SWP_FRAMECHANGED behind Qt's back causes frame/state desync
                # and bounces Windows straight back out of fullscreen.
                self._enter_qt_fullscreen()
                self._fullscreen_confirmed = bool(self.isFullScreen())
                self.raise_()
                self.activateWindow()
                self.video_widget.setFocus(Qt.FocusReason.OtherFocusReason)
                self.unsetCursor()
                self.video_widget.unsetCursor()
            finally:
                self._fullscreen_transitioning = False
            logger.info(
                "Entered fullscreen (platform=%s, was_max=%s, is_fs=%s, state=0x%x, geom=%s)",
                sys.platform,
                self._pre_fullscreen_was_maximized,
                self.isFullScreen(),
                int(self.windowState().value),
                self.geometry().getRect(),
            )
            self.video_widget._position_overlays()
            self.video_widget.update()
            self._autohide_timer.start(int(max(1, getattr(self.cfg.player, "controls_autohide_s", 2)) * 1000))

    def _exit_fullscreen(self, reason: str = "user") -> None:
        if not (self.isFullScreen() or self._in_fullscreen) or self._fullscreen_transitioning:
            return
        self._fullscreen_transitioning = True
        try:
            self._fullscreen_mouse_pending = False
            self._autohide_timer.stop()
            QToolTip.hideText()
            app_inst = QCoreApplication.instance()
            if app_inst and self._fullscreen_filter_installed:
                app_inst.removeEventFilter(self)
                self._fullscreen_filter_installed = False

            self._in_fullscreen = False
            self._fullscreen_confirmed = False
            self._fullscreen_reasserted = False
            self._fullscreen_epoch += 1
            self._fullscreen_entered_ts = 0.0
            self.menuBar().show()
            self.status_bar.show()
            self.control_bar.show()
            self.control_bar.set_fullscreen(False)

            was_max = bool(getattr(self, "_pre_fullscreen_was_maximized", False))
            pre_geom = getattr(self, "_pre_fullscreen_geom", None)

            if sys.platform.startswith("win"):
                # Call showNormal() first so Qt clears WindowFullScreen/WindowMaximized
                # cleanly without a direct FullScreen->Maximized DWM/OpenGL transition
                # or manual Win32 GWL_STYLE mutation behind Qt6's back.
                self.showNormal()
                if was_max:
                    self.showMaximized()
                elif pre_geom is not None and pre_geom.isValid() and self.geometry() != pre_geom:
                    if any(s.geometry().intersects(pre_geom) for s in QGuiApplication.screens()):
                        self.setGeometry(pre_geom)
                self.raise_()
                self.activateWindow()
                if self.isVisible():
                    try:
                        bring_windows_window_to_front(int(self.winId()))
                    except Exception:
                        pass
            else:
                if was_max:
                    self.setWindowState(
                        (self.windowState() & ~Qt.WindowState.WindowFullScreen)
                        | Qt.WindowState.WindowMaximized
                    )
                else:
                    self.showNormal()
                    if pre_geom is not None and pre_geom.isValid():
                        if QGuiApplication.platformName().startswith("wayland"):
                            if self.size() != pre_geom.size():
                                self.resize(pre_geom.size())
                        elif self.geometry() != pre_geom:
                            self.setGeometry(pre_geom)

            self.unsetCursor()
            self.video_widget.unsetCursor()
            self.video_widget.setFocus(Qt.FocusReason.OtherFocusReason)
        finally:
            self._fullscreen_transitioning = False
        logger.info(
            "Exited fullscreen (reason=%s, was_max=%s, is_fs=%s, state=0x%x, geom=%s)",
            reason,
            bool(getattr(self, "_pre_fullscreen_was_maximized", False)),
            self.isFullScreen(),
            int(self.windowState().value),
            self.geometry().getRect(),
        )
        self.video_widget._position_overlays()
        self.update()
        self.video_widget.update()

    def _hide_controls_in_fullscreen(self) -> None:
        if not (self.isFullScreen() or self._in_fullscreen):
            return
        if (
            QApplication.activePopupWidget() is not None
            or QApplication.activeModalWidget() is not None
            or self._fullscreen_mouse_pending
            or self.control_bar.underMouse()
        ):
            self._autohide_timer.start(int(max(1, getattr(self.cfg.player, "controls_autohide_s", 2)) * 1000))
            return
        QToolTip.hideText()
        focus_w = QApplication.focusWidget()
        if focus_w is not None and (focus_w is self.control_bar or self.control_bar.isAncestorOf(focus_w)):
            self.video_widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self.control_bar.hide()
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.video_widget.setCursor(Qt.CursorShape.BlankCursor)

    def _on_fullscreen_user_activity(self) -> None:
        if self.isFullScreen() or self._in_fullscreen:
            if not self.control_bar.isVisible():
                self.control_bar.show()
            self.unsetCursor()
            self.video_widget.unsetCursor()
            self._autohide_timer.start(int(max(1, getattr(self.cfg.player, "controls_autohide_s", 2)) * 1000))

    def _on_video_mouse_move(self) -> None:
        self._on_fullscreen_user_activity()

    def _is_fullscreen_exit_key(self, event: QKeyEvent) -> bool:
        if not (self.isFullScreen() or self._in_fullscreen):
            return False
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            return False
        focus_w = QApplication.focusWidget()
        if isinstance(focus_w, (QLineEdit, QTextEdit, QPlainTextEdit, QKeySequenceEdit)):
            return False
        if event.key() == Qt.Key.Key_Escape:
            return True
        if not self._fullscreen_key_seq.isEmpty():
            mods = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier & ~Qt.KeyboardModifier.GroupSwitchModifier
            try:
                from PySide6.QtCore import QKeyCombination

                kc = QKeyCombination(mods, Qt.Key(event.key()))
                if QKeySequence(kc) == self._fullscreen_key_seq:
                    return True
            except Exception:
                pass
        return False

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._is_fullscreen_exit_key(event):
            self._exit_fullscreen(reason="key_press")
            event.accept()
            return
        super().keyPressEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() != QEvent.Type.WindowStateChange or self._closing:
            return
        if not self._in_fullscreen:
            return
        if self.isFullScreen():
            self._fullscreen_confirmed = True
            return
        if self.isMinimized():
            return
        old_state = event.oldState() if hasattr(event, "oldState") else Qt.WindowState.WindowNoState
        was_os_fullscreen = bool(old_state & Qt.WindowState.WindowFullScreen)
        # Ignore intermediate async WM/compositor state updates while entering fullscreen
        # (Wayland, X11, and Windows may emit WindowStateChange before isFullScreen() turns True).
        if not self._fullscreen_transitioning:
            elapsed = time.monotonic() - self._fullscreen_entered_ts if self._fullscreen_entered_ts else float("inf")
            if sys.platform.startswith("win") and elapsed < self._WIN_FS_SETTLE_GUARD_S:
                logger.warning(
                    "Unexpected WindowStateChange exiting fullscreen on Windows "
                    "(elapsed=%.3fs, old=0x%x, new=0x%x, reasserted=%s, geom=%s)",
                    elapsed,
                    int(old_state.value),
                    int(self.windowState().value),
                    self._fullscreen_reasserted,
                    self.geometry().getRect(),
                )
                if not self._fullscreen_reasserted:
                    self._fullscreen_reasserted = True
                    ep = self._fullscreen_epoch
                    QTimer.singleShot(0, self, lambda e=ep: self._reassert_windows_fullscreen(e))
                    return
            if self._fullscreen_confirmed or was_os_fullscreen:
                logger.info(
                    "External WindowStateChange left fullscreen (platform=%s, elapsed=%.3fs, old=0x%x, new=0x%x)",
                    sys.platform,
                    elapsed,
                    int(old_state.value),
                    int(self.windowState().value),
                )
                self._exit_fullscreen(reason="os_state_change")

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self.isFullScreen() or self._in_fullscreen:
            belongs_to_self = (
                watched is self
                or watched is self.windowHandle()
                or (isinstance(watched, QWidget) and watched.window() is self)
            )
            if belongs_to_self:
                ev_type = event.type()
                if ev_type == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
                    if self._is_fullscreen_exit_key(event):
                        self._exit_fullscreen(reason="event_filter_key")
                        event.accept()
                        return True
                elif ev_type in (
                    QEvent.Type.MouseMove,
                    QEvent.Type.MouseButtonPress,
                    QEvent.Type.MouseButtonRelease,
                    QEvent.Type.Wheel,
                ):
                    self._on_fullscreen_user_activity()
        return super().eventFilter(watched, event)

    def action_toggle_playlist(self) -> None:
        vis = not self.playlist_panel.isVisible()
        self.playlist_panel.setVisible(vis)
        self.cfg.window.playlist_visible = vis
        self.control_bar.set_playlist_visible(vis)

    def _refresh_theme_widgets(self) -> None:
        dark = is_dark_theme(self.cfg.ui.theme)
        self.control_bar.refresh_theme(dark)
        self.playlist_panel.refresh_theme(dark)

    @staticmethod
    def _apply_badge_style(lbl: QLabel, role: str) -> None:
        dark = is_dark_theme()
        if role == "ai":
            fg, bg, border = ("#86efac", "rgba(22, 101, 52, 0.35)", "#22c55e") if dark else ("#166534", "#dcfce7", "#22c55e")
        elif role == "mithi":
            fg, bg, border = ("#fdba74", "rgba(234, 88, 12, 0.24)", "#f97316") if dark else ("#c2410c", "#ffedd5", "#ea580c")
        else:
            fg, bg, border = ("#94a3b8", "rgba(255, 255, 255, 0.04)", "#2b3446") if dark else ("#475569", "#f1f5f9", "#cbd5e1")
        lbl.setStyleSheet(
            f"QLabel {{ padding: 2px 9px; margin: 2px 3px; border-radius: 5px; "
            f"font-size: 11px; font-weight: 500; color: {fg}; background-color: {bg}; border: 1px solid {border}; }}"
        )

    def action_toggle_ontop(self) -> None:
        ontop = not self.cfg.window.always_on_top
        self.cfg.window.always_on_top = ontop
        self.act_ontop.setChecked(ontop)
        was_fullscreen = self.isFullScreen() or self._in_fullscreen
        was_maximized = self.isMaximized()
        self._fullscreen_transitioning = True
        try:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, ontop)
            if was_fullscreen:
                self._in_fullscreen = True
                self._fullscreen_epoch += 1
                self._fullscreen_entered_ts = time.monotonic()
                self._fullscreen_reasserted = False
                self.showFullScreen()
                self._fullscreen_confirmed = bool(self.isFullScreen())
            elif was_maximized:
                self.showMaximized()
            else:
                self.show()
            if not self.video_widget.uses_render_context:
                self.mpv.fallback_to_wid(self.video_widget.get_wid())
        finally:
            self._fullscreen_transitioning = False

    def open_model_manager(self, banner_msg: str = "") -> None:
        from .model_manager_dialog import ModelManagerDialog

        dlg = ModelManagerDialog(self.model_manager, self.cfg, banner_msg=banner_msg, parent=self)
        dlg.enable_dub_requested.connect(self.action_toggle_dub)
        mgr_w = getattr(dlg, "widget", None)
        if mgr_w is not None and hasattr(mgr_w, "model_dir_changed"):
            mgr_w.model_dir_changed.connect(lambda _d: save_config(self.cfg, self.paths.config_file))
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def open_settings(self, tab: int = 0) -> None:
        from .settings_dialog import SettingsDialog

        dlg = self._settings_dlg
        devices = self.mpv.cached_audio_devices()
        need_probe = not self.mpv.has_cached_audio_devices
        if dlg is None or getattr(dlg, "_ui_lang_at_build", None) != self.cfg.ui.language:
            if dlg is not None:
                dlg.deleteLater()
            dlg = SettingsDialog(
                cfg=self.cfg,
                paths=self.paths,
                cache=self.cache,
                model_manager=self.model_manager,
                tts=self.tts,
                dub_player=self.dub_player,
                audio_devices=devices,
                initial_tab=tab,
                parent=self,
            )
            dlg.settings_applied.connect(self._apply_new_config)
            dlg.settings_applied.connect(lambda _c, d=dlg: d.refresh_theme())
            self._settings_dlg = dlg
        else:
            dlg.prepare_open(self.cfg, devices, initial_tab=tab)

        if need_probe:
            run_in_thread(
                self.mpv.get_audio_devices,
                on_finished=lambda devs, d=dlg: d.update_audio_devices(devs) if not self._closing else None,
                on_error=lambda _err: None,
            )
        dlg.exec()

    def _apply_new_config(self, new_cfg: AppConfig) -> None:
        old_lang = self.cfg.ui.language
        old_theme = self.cfg.ui.theme
        reanchor_needed = (
            new_cfg.dub.target_language != self.cfg.dub.target_language
            or new_cfg.dub.source_language != self.cfg.dub.source_language
            or new_cfg.tts.voice != self.cfg.tts.voice
            or new_cfg.tts.rate != self.cfg.tts.rate
        )
        was_dub_enabled = self.cfg.dub.enabled
        self.cfg = new_cfg
        save_config(self.cfg, self.paths.config_file)

        self.cache.set_max_gb(self.cfg.cache.max_gb)
        set_log_level(self.cfg.ui.log_level)
        self.recent_store.set_max(self.cfg.player.recent_max)
        self.mpv.set_audio_device(self.cfg.player.audio_device)
        self.dub_player.set_device(self.cfg.player.audio_device)
        self.mpv.set_subtitle_scale(self.cfg.player.subtitle_size)
        self.pipeline.update_config(self.cfg)
        self.sync.update_config(self.cfg)
        self._sync_dub_meta()
        self._sync_subtitle_ui()
        self._bind_shortcuts()

        if self.cfg.ui.theme != old_theme or self.cfg.ui.language != old_lang:
            set_language(self.cfg.ui.language)
            app = QApplication.instance()
            if isinstance(app, QApplication):
                apply_theme(app, self.cfg.ui.theme, self.cfg.ui.language)
            self._refresh_theme_widgets()
            self._build_menus()

        if self.cfg.dub.enabled and not was_dub_enabled:
            self.cfg.dub.enabled = False
            self.action_toggle_dub()
            save_config(self.cfg, self.paths.config_file)
        elif not self.cfg.dub.enabled and was_dub_enabled:
            self.cfg.dub.enabled = True
            self.action_toggle_dub()
            save_config(self.cfg, self.paths.config_file)
        elif reanchor_needed and self.sync.is_active and self._current_source:
            self.sync.reanchor(
                self._current_source,
                self._current_duration or 3600.0,
                self.mpv.get_current_audio_track_index(),
            )
        if self.cfg.tts.engine == "edge":
            tts_mod = sys.modules.get("livedub.dub.tts")
            mithi_cls = getattr(tts_mod, "MithiProvider", None) if tts_mod is not None else None
            if mithi_cls is not None and getattr(mithi_cls, "_model", None) is not None:
                try:
                    mithi_cls.unload()
                except Exception:
                    pass

    def action_media_info(self) -> None:
        from .dialogs import MediaInfoDialog

        dlg = MediaInfoDialog(self.mpv.get_media_info(), self)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def action_diagnostics(self) -> None:
        from .dialogs import DiagnosticsDialog

        dlg = DiagnosticsDialog(self.mpv.mpv_version, self.cfg, self.model_manager, self.tts, self)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    # ------------------------------------------------------------------ Event handlers
    def _update_preserved_caption(self, pos: float) -> None:
        """Display existing Whisper/translated captions at `pos` when pregenerated or dubbing is paused/off."""
        if self.sync.is_active:
            return
        if self._pregenerated_captions:
            dst, src, frac = "", "", 0.0
            hi = bisect.bisect_right(self._pregen_starts, pos)
            for idx in range(hi - 1, max(-1, hi - 4), -1):
                s_t, e_t, d_txt, s_txt = self._pregenerated_captions[idx]
                if s_t <= pos <= e_t + 0.3:
                    dst = d_txt if self.cfg.dub.show_dub_captions else ""
                    src = s_txt if self.cfg.dub.show_source_captions else ""
                    if not dst and not src and self.cfg.dub.show_dub_captions and s_txt:
                        src = s_txt
                    frac = max(0.0, min(1.0, (pos - s_t) / max(0.2, e_t - s_t)))
                    break
            self.video_widget.set_caption(dst, src, progress=frac)
            return
        if self._current_source and self.pipeline.has_preserved_state_for(self._current_source):
            seg = self.timeline.registry.get_segment_at(pos, pad=0.25)
            if seg is not None:
                dst = (seg.dst_text or "") if self.cfg.dub.show_dub_captions else ""
                src = (seg.src_text or "") if self.cfg.dub.show_source_captions else ""
                if not dst and not src and self.cfg.dub.show_dub_captions and seg.src_text:
                    src = seg.src_text
                frac = max(0.0, min(1.0, (pos - seg.src_start) / max(0.2, seg.src_end - seg.src_start)))
                self.video_widget.set_caption(dst, src, progress=frac)
            else:
                self.video_widget.set_caption("", "")

    def _on_time_pos(self, pos: float) -> None:
        if self._seek_scrubbing or self._seek_settle_timer.isActive():
            return
        if self._current_source and not (self.sync.is_active and (self.sync.is_internal_pause() or self.mpv.is_eof)):
            if bool(self.control_bar._paused) != bool(self.mpv.is_paused):
                self.control_bar.set_paused(self.mpv.is_paused)
        self.control_bar.set_position(pos)
        self._update_preserved_caption(pos)

    def _on_duration(self, dur: float) -> None:
        self._current_duration = dur
        self.control_bar.set_duration(dur)
        if self._current_source and not self.sync.is_active and not self._dub_starting_for_file:
            self.pipeline.restore_saved_state_preview(
                self._current_source,
                dur,
                self.mpv.get_current_audio_track_index(),
                self.mpv.time_pos,
            )
        self._refresh_dub_coverage_bar()

    def _on_pause_changed(self, paused: bool) -> None:
        if not self._current_source:
            self.control_bar.set_paused(True)
            return
        if paused and self.sync.is_active and (self.sync.is_internal_pause() or self.mpv.is_eof):
            # Video pause was triggered internally by SyncController or by mpv keep_open at EOF;
            # never treat it as a user pause (which would pause trailing dub audio and deadlock playlist advance!).
            logger.debug(
                "Ignoring internal/EOF pause (internal=%s, eof=%s)",
                self.sync.is_internal_pause(),
                self.mpv.is_eof,
            )
            return
        self.control_bar.set_paused(paused)
        self.sync.handle_user_pause(paused)

    def _on_eof(self) -> None:
        logger.info("mpv EOF reached for %s", self._current_source)
        if self.sync.handle_eof():
            return
        self._finish_eof_actions()

    def _on_dub_eof_completed(self) -> None:
        self._finish_eof_actions()

    def _finish_eof_actions(self) -> None:
        if not self._current_source:
            return
        if self.cfg.player.resume_position:
            self.resume_store.set(self._current_source, 0.0)
        if self.cfg.player.autoplay_next or self.cfg.player.repeat in ("one", "all"):
            nxt = self.playlist_panel.next_source(auto_advance=True)
            if nxt:
                logger.info("Playlist auto-advancing to next source: %s", nxt)
                self._load_media(nxt)
                return
        # Video finished cleanly: pause on final frame and show Play/Resume button
        self._reset_seek_state()
        self.mpv.pause()
        self.control_bar.set_paused(True)

    def action_toggle_play_pause(self) -> None:
        if not self._current_source or self._resolving_stream:
            return
        if self.sync.is_active and self.sync.is_waiting_for_chunk():
            self.video_widget.show_toast(tr("dub.waiting_for_chunk"))
            return
        if self.sync.is_active and self.sync.is_internal_pause():
            return
        dur = self._current_duration or self.mpv.duration
        at_eof = self.mpv.is_eof or (
            dur > 1.0 and self.mpv.time_pos >= dur - 0.35 and self.mpv.is_paused
        )
        if at_eof:
            self.seek_to(0.0)
            if not (self.sync.is_active and self.sync.is_waiting_for_chunk()):
                self.mpv.play()
                self.control_bar.set_paused(False)
            return
        self.mpv.toggle_pause()

    def _on_same_language_detected(self, lang: str) -> None:
        """Restore original audio cleanly when detected video language matches target language."""
        self._dub_starting_for_file = False
        self.sync.stop()
        self._pre_dub_seek_pos = None
        self.video_widget.loading_overlay.hide_overlay()
        atracks = self.mpv.get_audio_tracks()
        orig_track = next((t for t in atracks if not t.get("external")), None)
        if orig_track is not None:
            self.mpv.set_audio_track(orig_track["id"])
        elif atracks:
            self.mpv.set_audio_track(atracks[0]["id"])
        self.mpv.set_mute(self.control_bar._muted)
        self.mpv.set_volume(self.cfg.player.volume)
        self.mpv.play()
        self.control_bar.set_paused(False)
        msg = tr("dub.same_language", lang=lang)
        self.video_widget.show_toast(msg, 4500)
        self.status_bar.showMessage(msg, 6000)

    def _on_pipeline_stage(self, stage_key: str) -> None:
        title_base = Path(self._current_source).name if self._current_source and "://" not in self._current_source else (self._current_source or APP_NAME)
        if not stage_key:
            self.video_widget.loading_overlay.hide_overlay()
            if self._current_source:
                self._set_title_if_changed(f"{title_base} — {APP_NAME}")
            self.status_bar.showMessage("Dubbing active")
            return
        label = tr(stage_key) if stage_key.startswith("dub.") else stage_key
        if self.sync.state == "loading":
            self.video_widget.loading_overlay.show_stage(stage_key)
        else:
            self.video_widget.loading_overlay.hide_overlay()
        if self._current_source:
            self._set_title_if_changed(f"{title_base} [{label}] — {APP_NAME}")
        self.status_bar.showMessage(f"Dubbing: {label}")

    def _on_tts_engine_changed(self, engine: str) -> None:
        if engine == "mithi":
            self._tts_badge.setText("TTS: Mithi v1 Flash (offline)")
            self._apply_badge_style(self._tts_badge, "mithi")
        else:
            self._tts_badge.setText("TTS: Edge TTS (online)")
            self._apply_badge_style(self._tts_badge, "neutral")

    def _on_translation_provider_changed(self, provider_id: str) -> None:
        _DISPLAY = {
            "google": "Google Translate",
            "mymemory": "MyMemory",
            "libretranslate": "LibreTranslate",
        }
        if provider_id.startswith("ai_fallback:"):
            parts = provider_id.split(":", 2)
            model = parts[2] if len(parts) > 2 else "Fallback AI"
            label = f"Fallback ({model})"
            self._translate_badge.setText(f"Translation: {label}")
            self._apply_badge_style(self._translate_badge, "mithi")
        elif provider_id.startswith("ai:"):
            # e.g. "ai:openai:gpt-4o-mini" → "AI (gpt-4o-mini)"
            parts = provider_id.split(":", 2)
            model = parts[2] if len(parts) > 2 else "AI"
            label = f"AI ({model})"
            self._translate_badge.setText(f"Translation: {label}")
            self._apply_badge_style(self._translate_badge, "ai")
        else:
            label = _DISPLAY.get(provider_id, provider_id)
            self._translate_badge.setText(f"Translation: {label}")
            self._apply_badge_style(self._translate_badge, "neutral")

    def _on_offline_tts_warning(self, reason: str) -> None:
        """Show a one-time warning when Mithi v1 Flash falls back to Edge TTS."""
        is_strict = self.cfg.tts.engine == "mithi"
        # Always update status bar
        self.status_bar.showMessage(f"⚠️ Mithi TTS unavailable — using Edge TTS. {reason[:80]}", 10000)
        if is_strict:
            # Strict (mithi) mode: show a dialog so user knows why their choice wasn't honoured
            dlg = QMessageBox(self)
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dlg.setWindowTitle("Mithi TTS Unavailable")
            dlg.setIcon(QMessageBox.Icon.Warning)
            dlg.setText(
                "<b>Mithi v1 Flash could not generate audio</b> — automatically switched to Edge TTS for this session."
            )
            import html as _html

            dlg.setInformativeText(
                f"<b>Reason:</b> {_html.escape(str(reason))}<br><br>"
                "To use Mithi v1 Flash:<br>"
                "• Download the <b>Mithi v1 Flash</b> model from <b>Tools → Model Manager</b><br>"
                "• Select voice (Charvi/Satvik) in <b>Settings → Voice</b><br>"
                "• Restart dubbing after downloading"
            )
            dlg.setStandardButtons(QMessageBox.StandardButton.Ok)
            dlg.setModal(False)  # non-blocking — video keeps playing
            dlg.show()
        else:
            # Auto mode: a toast is enough
            self.video_widget.show_toast("⚠️ Mithi TTS unavailable → Edge TTS", 5000)

    def _on_dub_state_changed(self, st: str) -> None:
        self.control_bar.dub_chip.set_state(st)
        self.control_bar.set_dub_enabled(st != "off" and self.cfg.dub.enabled)
        if st in ("ready", "off", "degraded", "error", "buffering"):
            self.video_widget.loading_overlay.hide_overlay()
            if st == "off" and self._current_source:
                title_base = Path(self._current_source).name if "://" not in self._current_source else self._current_source
                self._set_title_if_changed(f"{title_base} — {APP_NAME}")
            if st == "off":
                self._tts_badge.setText("TTS: —")
                self._apply_badge_style(self._tts_badge, "neutral")
                self._translate_badge.setText("Translation: —")
                self._apply_badge_style(self._translate_badge, "neutral")
        self._on_ready_until_changed(self.timeline.ready_until)

    def _on_buffering_changed(self, buffering: bool) -> None:
        # Never cover the video with 'Waiting for dubbing...' overlay during playback;
        # show buffering state in the title bar, status bar, and Dub chip instead.
        self.video_widget.loading_overlay.hide_overlay()
        if buffering and self._current_source:
            title_base = Path(self._current_source).name if "://" not in self._current_source else self._current_source
            self._set_title_if_changed(f"{title_base} [{tr('dub.waiting')}] — {APP_NAME}")
            self.status_bar.showMessage(tr("dub.waiting"))

    def _schedule_dub_coverage_refresh(self, *_args) -> None:
        if not self._dub_coverage_timer.isActive():
            self._dub_coverage_timer.start()

    def _refresh_dub_coverage_bar(self) -> None:
        if self._using_pregenerated_opus:
            dur = float(self._current_duration or self.mpv.duration or 0.0)
            self.control_bar.seek_bar.set_dub_coverage(
                dur > 0.0, [(0.0, dur)] if dur > 0.0 else [], [], []
            )
            return
        if self.sync.is_active or (
            self._current_source and self.pipeline.has_preserved_state_for(self._current_source)
        ):
            ready_ranges, trans_ranges, asr_ranges = self.pipeline.get_dub_stage_intervals()
            has_any = bool(ready_ranges or trans_ranges or asr_ranges)
            self.control_bar.seek_bar.set_dub_coverage(
                self.sync.is_active or has_any, ready_ranges, trans_ranges, asr_ranges
            )
            return
        self.control_bar.seek_bar.set_dub_coverage(False, [], [], [])

    def _on_ready_until_changed(self, _ready_until: float) -> None:
        self._refresh_dub_coverage_bar()

    def _on_repeat_changed(self, mode: str) -> None:
        self.cfg.player.repeat = mode
        try:
            save_config(self.cfg, self.paths.config_file)
        except Exception as exc:
            logger.debug("Failed to persist repeat mode: %s", exc)

    def _on_shuffle_changed(self, enabled: bool) -> None:
        self.cfg.player.shuffle = enabled
        try:
            save_config(self.cfg, self.paths.config_file)
        except Exception as exc:
            logger.debug("Failed to persist shuffle mode: %s", exc)

    def _rebuild_track_menus(self, _tracks=None) -> None:
        atracks = self.mpv.get_audio_tracks()
        stracks = self.mpv.get_subtitle_tracks()
        sig = (
            tuple((t.get("id"), t.get("lang", ""), t.get("title", ""), bool(t.get("selected"))) for t in atracks),
            tuple((t.get("id"), t.get("lang", ""), t.get("title", ""), bool(t.get("selected"))) for t in stracks),
        )
        if sig == self._last_tracks_sig:
            return
        self._last_tracks_sig = sig

        self.m_audio_tracks.clear()
        for t in atracks:
            tid = t.get("id")
            label = f"#{tid} {t.get('lang', '')} {t.get('title', '')}".strip()
            a = self.m_audio_tracks.addAction(label, lambda _=False, i=tid: self.select_audio_track(i))
            a.setCheckable(True)
            a.setChecked(bool(t.get("selected")))

        self.m_sub_tracks.clear()
        for t in stracks:
            tid = t.get("id")
            label = f"#{tid} {t.get('lang', '')} {t.get('title', '')}".strip()
            a = self.m_sub_tracks.addAction(label, lambda _=False, i=tid: self.mpv.set_subtitle_track(i))
            a.setCheckable(True)
            a.setChecked(bool(t.get("selected")))

    def _show_video_context_menu(self, global_pos) -> None:
        menu = QMenu(self)
        menu.addAction(tr("menu.play_pause"), self.action_toggle_play_pause)
        menu.addAction(tr("menu.stop"), self.action_stop)
        menu.addSeparator()
        menu.addAction(tr("menu.dub_toggle"), self.action_toggle_dub)
        menu.addAction(tr("menu.fullscreen"), self.action_toggle_fullscreen)
        menu.addAction(tr("menu.screenshot"), self.action_screenshot)
        menu.addSeparator()
        menu.addAction(tr("menu.settings"), lambda: self.open_settings(tab=0))
        try:
            menu.exec(global_pos)
        finally:
            menu.deleteLater()

    def _restore_geometry(self) -> None:
        wcfg = self.cfg.window
        screens = QApplication.screens()
        primary = QApplication.primaryScreen()
        has_explicit_saved = bool(
            wcfg.remember_geometry
            and (wcfg.window_rect or wcfg.screen_name or wcfg.screen_serial or wcfg.screen_model)
        )
        has_legacy_blob = bool(wcfg.remember_geometry and wcfg.geometry and not has_explicit_saved)

        if has_legacy_blob:
            # Seamless upgrade path for pre-existing config.json containing only Qt base64 geometry
            try:
                self.restoreGeometry(QByteArray.fromBase64(wcfg.geometry.encode("ascii")))
                g = self.normalGeometry() if self.isMaximized() else self.geometry()
                if g.isValid() and g.width() >= 200 and g.height() >= 200:
                    wcfg.window_rect = [g.x(), g.y(), g.width(), g.height()]
                wcfg.maximized = self.isMaximized()
                has_explicit_saved = True
            except Exception:
                pass

        target_screen, matched_saved = resolve_target_screen(
            screens, wcfg, primary_screen=primary
        )
        if target_screen is not None:
            rect = compute_restored_rect(
                target_screen,
                wcfg.window_rect if has_explicit_saved else None,
                wcfg.screen_geometry if has_explicit_saved else None,
                matched_saved=matched_saved,
                default_size=(1120, 680),
                min_size=(720, 480),
            )
            self._pending_restore_screen = target_screen
            self._pending_restore_rect = rect
            self._pending_restore_maximized = bool(has_explicit_saved and wcfg.maximized)
            self._pending_restore_from_saved = has_explicit_saved

            win_handle = self.windowHandle()
            if win_handle is not None and win_handle.screen() != target_screen:
                try:
                    win_handle.setScreen(target_screen)
                except Exception:
                    pass
            if QGuiApplication.platformName().startswith("wayland"):
                self.resize(rect.size())
            else:
                self.setGeometry(rect)

        if self.width() < 720 or self.height() < 480:
            self.resize(1120, 680)
        if wcfg.always_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

    def _apply_initial_monitor_placement(self) -> None:
        """Anchor window cleanly onto the resolved target monitor on first show (handles Windows mixed-DPI & maximized)."""
        target_screen = self._pending_restore_screen
        target_rect = self._pending_restore_rect
        want_max = self._pending_restore_maximized
        from_saved = self._pending_restore_from_saved
        if target_screen is None or target_rect is None:
            return
        if target_screen not in QApplication.screens():
            return

        win_handle = self.windowHandle()
        if win_handle is not None and win_handle.screen() != target_screen:
            try:
                win_handle.setScreen(target_screen)
            except Exception:
                pass

        is_wayland = QGuiApplication.platformName().startswith("wayland")
        if is_wayland:
            if want_max and not self.isMaximized() and not self.isFullScreen():
                self.showMaximized()
            return

        # Respect explicit showMaximized() called externally (e.g. caller/test) when no saved state overrides it
        if not from_saved and (self.isMaximized() or self.isFullScreen()):
            return

        if want_max:
            if not self.isFullScreen():
                if self.isMaximized():
                    if detect_window_screen(self) != target_screen:
                        self.showNormal()
                        self.setGeometry(target_rect)
                        self.showMaximized()
                else:
                    if self.geometry() != target_rect:
                        self.setGeometry(target_rect)
                    self.showMaximized()
        elif not self.isFullScreen() and not self.isMaximized():
            if self.geometry() != target_rect or detect_window_screen(self) != target_screen:
                self.setGeometry(target_rect)
                if sys.platform.startswith("win"):
                    # Guard against Windows mixed-DPI WM_DPICHANGED shifting pos on initial show
                    QTimer.singleShot(
                        0,
                        lambda s=target_screen, r=target_rect: self._verify_windows_initial_rect(s, r),
                    )

    def _verify_windows_initial_rect(self, target_screen, target_rect) -> None:
        if self.isFullScreen() or self.isMaximized():
            return
        if target_screen in QApplication.screens() and detect_window_screen(self) != target_screen:
            self.setGeometry(target_rect)

    def _capture_window_placement(self) -> None:
        capture_window_placement(
            self,
            self.cfg.window,
            pre_fullscreen_geom=getattr(self, "_pre_fullscreen_geom", None),
            pre_fullscreen_maximized=bool(getattr(self, "_pre_fullscreen_was_maximized", False)),
        )

    def _ensure_windows_taskbar_properties(self) -> None:
        if not sys.platform.startswith("win"):
            return
        try:
            hwnd = int(self.winId())
        except Exception:
            return
        if hwnd and hwnd != self._win_props_hwnd:
            if set_windows_window_app_properties(hwnd):
                self._win_props_hwnd = hwnd

    def showEvent(self, event: QShowEvent) -> None:
        self._ensure_windows_taskbar_properties()
        super().showEvent(event)
        if not self._did_initial_show:
            self._did_initial_show = True
            self._apply_initial_monitor_placement()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closing = True
        self._reset_seek_state()
        self._preload_whisper_timer.stop()
        self._autohide_timer.stop()
        self._ml_idle_timer.stop()
        self._dub_coverage_timer.stop()

        # Release single-instance IPC socket/pipe immediately so a quick relaunch never blocks
        if self._instance_mgr is not None:
            mgr = self._instance_mgr
            self._instance_mgr = None
            try:
                mgr.stop()
            except Exception:
                pass

        self._pregenerated_captions.clear()
        self._pregen_starts.clear()
        if self._settings_dlg is not None:
            try:
                self._settings_dlg.close()
                self._settings_dlg.deleteLater()
            except Exception:
                pass
            self._settings_dlg = None
        app_inst = QCoreApplication.instance()
        if app_inst and self._fullscreen_filter_installed:
            app_inst.removeEventFilter(self)
            self._fullscreen_filter_installed = False

        # Snapshot memory-only state (position + monitor/rect) BEFORE hiding window
        if self._current_source and self.cfg.player.resume_position:
            try:
                self.resume_store.set(self._current_source, self.mpv.time_pos)
            except Exception:
                pass
        try:
            self._capture_window_placement()
        except Exception as exc:
            logger.debug("Window placement capture skipped on close: %s", exc)

        # Cancel background work non-blockingly, silence audio, detach OpenGL context while valid,
        # and hide the window immediately so visual close feels instantaneous.
        self.sync.stop(save_state=False)
        self.pipeline.shutdown(save_state=False)
        self.mpv.set_mute(True)
        self.mpv.pause()
        uses_render_ctx = self.video_widget.uses_render_context
        self.video_widget.shutdown()
        if self.isVisible():
            self.hide()
            try:
                QGuiApplication.sync()
            except Exception:
                pass

        # Run state persistence, SQLite flush, mpv, dub player, and TTS teardown concurrently
        def _persist_state() -> None:
            try:
                self.pipeline.save_state_snapshot()
            except Exception as exc:
                logger.debug("Failed to persist dub state on close: %s", exc)
            try:
                self.resume_store.flush()
                self.recent_store.flush()
                save_config(self.cfg, self.paths.config_file)
            except Exception as exc:
                logger.warning("Failed to persist state on close: %s", exc)

        from PySide6.QtCore import QThreadPool

        QThreadPool.globalInstance().clear()

        teardown_start = time.monotonic()
        save_worker = threading.Thread(target=_persist_state, name="CloseSave", daemon=True)
        teardown_workers = [
            threading.Thread(target=self.mpv.shutdown, name="CloseMpv", daemon=True),
            threading.Thread(target=self.tts.shutdown, name="CloseTTS", daemon=True),
            threading.Thread(target=self.dub_player.shutdown, name="CloseDub", daemon=True),
        ]
        save_worker.start()
        for w in teardown_workers:
            w.start()

        # Finish disk/SQLite flush cleanly before closing CacheManager so nothing is lost or locked on Windows.
        save_worker.join(timeout=0.60)
        if not save_worker.is_alive():
            self.cache.close()

        # Wait on mpv / TTS / dub player with ONE shared deadline instead of sequential per-thread timeouts.
        deadline = teardown_start + (0.35 if uses_render_ctx else 0.50)
        for w in teardown_workers:
            rem = deadline - time.monotonic()
            if rem > 0.0 and w.is_alive():
                w.join(timeout=rem)

        # Non-blocking ML unload avoids freezing close if Whisper/Mithi inference is mid-flight on a daemon thread.
        self._unload_idle_ml_weights(non_blocking=True)
        clear_icon_caches()
        clear_active_workers()
        super().closeEvent(event)
