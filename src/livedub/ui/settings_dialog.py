"""Full 9-tab Settings dialog (§11) with live preview, conflict detection, and per-tab reset."""

from __future__ import annotations

import copy
import os
import re
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, DEFAULT_SHORTCUTS, reset_section, validate_and_clamp
from ..constants import AI_PROVIDER_PRESETS, DEFAULT_AI_SYSTEM_PROMPT, SUPPORTED_LANGUAGES
from ..dub.cache import CacheManager
from ..dub.model_manager import ModelManager
from ..dub.tts import (
    EdgeTTSProvider,
    VoiceInfo,
    filter_voices_for_language,
    list_voices_cached,
    pick_default_voice,
)
from ..i18n import tr
from ..paths import AppPaths
from ..player.dub_audio_player import DubAudioPlayer
from ..utils.threads import run_in_thread
from .model_manager_dialog import ModelManagerWidget, _open_folder_in_os
from .shortcuts import SHORTCUT_LABELS, find_shortcut_conflicts
from .theme import PreventInputScrollFilter, is_dark_theme


def _parse_pct_int(s: str) -> int:
    m = re.search(r"-?\d+", s or "0")
    return int(m.group(0)) if m else 0


def _set_combo_item_enabled(combo: QComboBox, index: int, enabled: bool) -> None:
    model = combo.model()
    if hasattr(model, "item"):
        item = model.item(index)
        if item is not None:
            if enabled:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            else:
                item.setFlags((item.flags() & ~Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsSelectable)


class SettingsDialog(QDialog):
    """9-tab Settings dialog matching §11."""

    settings_applied = Signal(object)  # AppConfig

    def __init__(
        self,
        cfg: AppConfig,
        paths: AppPaths,
        cache: CacheManager,
        model_manager: ModelManager,
        tts: EdgeTTSProvider,
        dub_player: DubAudioPlayer,
        audio_devices: list[dict[str, str]],
        initial_tab: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(840, 640)
        self._hint_labels: list[QLabel] = []

        self._orig_cfg = cfg
        self._cfg = copy.deepcopy(cfg)
        self._ui_lang_at_build = cfg.ui.language
        self._last_theme_dark = is_dark_theme()
        self._loading_ui = False
        self._wheel_filter = PreventInputScrollFilter(self)
        self._paths = paths
        self._cache = cache
        self._model_manager = model_manager
        self._tts = tts
        self._dub_player = dub_player
        self._audio_devices = list(audio_devices)
        self._all_voices: list[VoiceInfo] = []

        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.tabs.setUpdatesEnabled(False)
        root.addWidget(self.tabs, 1)

        try:
            self._build_general_tab()
            self._build_playback_tab()
            self._build_dubbing_tab()
            self._build_sync_tab()
            self._build_voice_tab()
            self._build_model_tab()
            self._build_translate_tab()
            self._build_cache_tab()
            self._build_shortcuts_tab()
        finally:
            self.tabs.setUpdatesEnabled(True)

        self.tabs.setCurrentIndex(max(0, min(self.tabs.count() - 1, initial_tab)))

        btn_row = QHBoxLayout()
        self.btn_reset_tab = QPushButton(tr("btn.reset_defaults"))
        self.btn_reset_tab.clicked.connect(self._reset_current_tab)
        btn_row.addWidget(self.btn_reset_tab)
        btn_row.addStretch(1)

        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel
        )
        self._btn_apply = box.button(QDialogButtonBox.StandardButton.Apply)
        self._btn_apply.setEnabled(False)
        box.accepted.connect(self._on_ok)
        self._btn_apply.clicked.connect(self._on_apply)
        box.rejected.connect(self.reject)
        btn_row.addWidget(box)
        root.addLayout(btn_row)

        self._baseline_snapshot: tuple | None = None
        self._load_values_to_ui()
        self._connect_dirty_signals()
        self._mark_clean()
        self._load_voices_async()

    def _wrap_tab(self, inner: QWidget, title: str) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        scroll.viewport().setAutoFillBackground(False)
        inner.setAutoFillBackground(False)
        self.tabs.addTab(scroll, title)

    # --- 1. General ---
    def _build_general_tab(self) -> None:
        w = QWidget()
        form = QFormLayout(w)
        self.cmb_ui_lang = QComboBox()
        self.cmb_ui_lang.addItem("English", "en")
        self.cmb_ui_lang.addItem("বাংলা (Bangla)", "bn")
        self.cmb_theme = QComboBox()
        for t in ("system", "dark", "light"):
            self.cmb_theme.addItem(t.capitalize(), t)
        self.chk_resume = QCheckBox("Remember last playback position per file")
        self.chk_autoplay = QCheckBox("Autoplay next item in playlist")
        self.cmb_repeat = QComboBox()
        for r in ("off", "one", "all"):
            self.cmb_repeat.addItem(r.capitalize(), r)
        self.cmb_hwdec = QComboBox()
        for h in ("auto-safe", "auto", "vaapi", "nvdec", "no"):
            self.cmb_hwdec.addItem(h, h)
        self.ed_vo = QLineEdit()
        self.ed_vo.setPlaceholderText("Default (leave blank; try 'x11' or 'gpu' if black video)")
        self.ed_shot_dir = QLineEdit()
        self.spn_recent_max = QSpinBox()
        self.spn_recent_max.setRange(0, 50)
        self.chk_remember_geom = QCheckBox("Remember window size and position")

        form.addRow("UI Language:", self.cmb_ui_lang)
        form.addRow("Theme:", self.cmb_theme)
        form.addRow("Repeat:", self.cmb_repeat)
        form.addRow("Hardware Decoding:", self.cmb_hwdec)
        form.addRow("Video Output (Advanced):", self.ed_vo)
        form.addRow("Screenshot Folder:", self.ed_shot_dir)
        form.addRow("Max Recent Files:", self.spn_recent_max)
        form.addRow("", self.chk_resume)
        form.addRow("", self.chk_autoplay)
        form.addRow("", self.chk_remember_geom)
        self._wrap_tab(w, "General")

    # --- 2. Playback / Audio ---
    def _build_playback_tab(self) -> None:
        w = QWidget()
        form = QFormLayout(w)
        self.spn_player_vol = QSpinBox()
        self.spn_player_vol.setRange(0, 130)
        self.spn_player_vol.setSuffix(" %")
        self.cmb_audio_dev = QComboBox()
        self.cmb_audio_dev.addItem("Auto (System Default)", "auto")
        for d in self._audio_devices:
            if d.get("name") and d["name"] != "auto":
                self.cmb_audio_dev.addItem(d.get("description") or d["name"], d["name"])
        self.spn_seek_short = QSpinBox()
        self.spn_seek_short.setRange(1, 120)
        self.spn_seek_short.setSuffix(" s")
        self.spn_seek_long = QSpinBox()
        self.spn_seek_long.setRange(5, 600)
        self.spn_seek_long.setSuffix(" s")
        self.spn_sub_size = QSpinBox()
        self.spn_sub_size.setRange(15, 120)
        self.chk_sub_vis = QCheckBox("Show subtitles by default")

        form.addRow("Default Volume:", self.spn_player_vol)
        form.addRow("Audio Output Device:", self.cmb_audio_dev)
        form.addRow("Short Seek Step:", self.spn_seek_short)
        form.addRow("Long Seek Step:", self.spn_seek_long)
        form.addRow("Subtitle Font Size:", self.spn_sub_size)
        form.addRow("", self.chk_sub_vis)
        self._wrap_tab(w, "Playback / Audio")

    # --- 3. Dubbing ---
    def _build_dubbing_tab(self) -> None:
        w = QWidget()
        form = QFormLayout(w)
        self.chk_dub_enabled = QCheckBox("Enable Live Dubbing")
        self.cmb_target_lang = QComboBox()
        for code, name, _ in SUPPORTED_LANGUAGES:
            self.cmb_target_lang.addItem(name, code)
        self.cmb_target_lang.currentIndexChanged.connect(self._on_target_lang_changed)

        self.cmb_source_lang = QComboBox()
        self.cmb_source_lang.addItem("Auto-detect", "auto")
        for code, name, _ in SUPPORTED_LANGUAGES:
            self.cmb_source_lang.addItem(name, code)

        self.spn_buffer_s = QSpinBox()
        self.spn_buffer_s.setRange(20, 300)
        self.spn_buffer_s.setSuffix(" s")
        self.spn_startup_s = QSpinBox()
        self.spn_startup_s.setRange(5, 60)
        self.spn_startup_s.setSuffix(" s")
        self.spn_resume_ahead = QSpinBox()
        self.spn_resume_ahead.setRange(2, 60)
        self.spn_resume_ahead.setSuffix(" s")
        self.spn_dub_vol = QSpinBox()
        self.spn_dub_vol.setRange(0, 150)
        self.spn_dub_vol.setSuffix(" %")
        self.spn_orig_speech = QSpinBox()
        self.spn_orig_speech.setRange(0, 100)
        self.spn_orig_speech.setSuffix(" %")
        self.spn_orig_other = QSpinBox()
        self.spn_orig_other.setRange(0, 100)
        self.spn_orig_other.setSuffix(" %")

        self.chk_dub_caps = QCheckBox("Show translated dub captions")
        self.chk_src_caps = QCheckBox("Show original recognised captions")
        self.chk_skip_same = QCheckBox("Skip dubbing if video speech is already in target language")
        self.chk_fallback_orig = QCheckBox("Play original audio when a segment fails")
        self.chk_continuous_proc = QCheckBox("Continuously generate dubbing for full video without pausing")

        form.addRow("", self.chk_dub_enabled)
        form.addRow("Target Language:", self.cmb_target_lang)
        form.addRow("Source Language:", self.cmb_source_lang)
        form.addRow("Audio Buffer Window:", self.spn_buffer_s)
        form.addRow("Startup Window:", self.spn_startup_s)
        form.addRow("Resume Lookahead:", self.spn_resume_ahead)
        form.addRow("Dub Volume:", self.spn_dub_vol)
        form.addRow("Original Audio (during speech):", self.spn_orig_speech)
        form.addRow("Original Audio (otherwise):", self.spn_orig_other)
        form.addRow("", self.chk_dub_caps)
        form.addRow("", self.chk_src_caps)
        form.addRow("", self.chk_skip_same)
        form.addRow("", self.chk_fallback_orig)
        form.addRow("", self.chk_continuous_proc)
        self._wrap_tab(w, "Dubbing")

    def _hint_color(self) -> str:
        return "#94a3b8" if is_dark_theme() else "#475569"

    def _make_hint_label(self, txt: str) -> QLabel:
        lbl = QLabel(txt)
        lbl.setStyleSheet(f"color: {self._hint_color()}; font-size: 11px;")
        lbl.setWordWrap(True)
        self._hint_labels.append(lbl)
        return lbl

    # --- 4. Sync ---
    def _build_sync_tab(self) -> None:
        w = QWidget()
        form = QFormLayout(w)

        def _hint(txt: str) -> QLabel:
            return self._make_hint_label(txt)

        self.spn_min_audio_speed = QDoubleSpinBox()
        self.spn_min_audio_speed.setRange(0.50, 1.00)
        self.spn_min_audio_speed.setSingleStep(0.05)
        self.spn_min_audio_speed.setDecimals(2)
        self.spn_min_audio_speed.setSuffix("×")

        self.spn_max_audio_speed = QDoubleSpinBox()
        self.spn_max_audio_speed.setRange(1.00, 2.00)
        self.spn_max_audio_speed.setSingleStep(0.05)
        self.spn_max_audio_speed.setDecimals(2)
        self.spn_max_audio_speed.setSuffix("×")

        self.cmb_overflow = QComboBox()
        self.cmb_overflow.addItem("Pause video", "pause_video")
        self.cmb_overflow.addItem("Slow video", "slow_video")
        self.cmb_overflow.addItem("None (allow lag)", "none")

        self.spn_tolerance = QDoubleSpinBox()
        self.spn_tolerance.setRange(0.5, 10.0)
        self.spn_tolerance.setSingleStep(0.5)
        self.spn_tolerance.setDecimals(1)
        self.spn_tolerance.setSuffix(" s")

        self.spn_min_vid_speed = QDoubleSpinBox()
        self.spn_min_vid_speed.setRange(0.25, 1.00)
        self.spn_min_vid_speed.setSingleStep(0.05)
        self.spn_min_vid_speed.setDecimals(2)
        self.spn_min_vid_speed.setSuffix("×")

        self.spn_max_vid_speed = QDoubleSpinBox()
        self.spn_max_vid_speed.setRange(1.00, 2.50)
        self.spn_max_vid_speed.setSingleStep(0.05)
        self.spn_max_vid_speed.setDecimals(2)
        self.spn_max_vid_speed.setSuffix("×")

        self.spn_offset_ms = QSpinBox()
        self.spn_offset_ms.setRange(-2000, 2000)
        self.spn_offset_ms.setSingleStep(50)
        self.spn_offset_ms.setSuffix(" ms")

        form.addRow("Min Voice Speed:", self.spn_min_audio_speed)
        form.addRow("", _hint("Lowest voice tempo for minor gap smoothing (0.95× avoids slow-sounding speech)."))
        form.addRow("Max Voice Speed:", self.spn_max_audio_speed)
        form.addRow("", _hint("Maximum tempo speed-up of a dub clip to fit inside tight time slots."))
        form.addRow("Min Video Speed:", self.spn_min_vid_speed)
        form.addRow("", _hint("Lowest video speed when waiting for overflowing dub audio in 'Slow video' mode."))
        form.addRow("Max Video Speed:", self.spn_max_vid_speed)
        form.addRow("", _hint("Video fast-forward limit to close sentence gaps without slowing down the voice."))
        form.addRow("Overflow Strategy:", self.cmb_overflow)
        form.addRow("", _hint("Action when dub audio still lags beyond threshold even at max voice speed."))
        form.addRow("Mismatch Threshold:", self.spn_tolerance)
        form.addRow("", _hint("Seconds of audio lag tolerated before applying pause/slow strategy."))
        form.addRow("Dub Audio Offset:", self.spn_offset_ms)
        form.addRow("", _hint("Manual offset for Bluetooth or hardware audio latency (Ctrl+[ / Ctrl+])."))
        self._wrap_tab(w, "Sync")

    # --- 5. Voice ---
    def _build_voice_tab(self) -> None:
        w = QWidget()
        vbox = QVBoxLayout(w)

        lbl_sec_title = QLabel("TTS Engine")
        lbl_sec_title.setStyleSheet("font-size: 15px; font-weight: bold; margin-bottom: 2px;")
        vbox.addWidget(lbl_sec_title)

        # 1. Local TTS (Mithi v1 Flash)
        self.grp_mithi = QGroupBox("Mithi v1 Flash (Local TTS)")
        mithi_form = QFormLayout(self.grp_mithi)

        self.lbl_mithi_status = QLabel("")
        self.lbl_mithi_status.setWordWrap(True)

        self.cmb_mithi_voice = QComboBox()
        self.cmb_mithi_voice.addItem("Charvi (Female)", "charvi")
        self.cmb_mithi_voice.addItem("Satvik (Male)", "satvik")

        self.lbl_mithi_note = self._make_hint_label(
            "Mithi v1 Flash supports: Bengali, Hindi, English, Gujarati, Kannada, "
            "Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu. "
            "Download model from Tools \u2192 Model Manager."
        )

        mithi_form.addRow("Status:", self.lbl_mithi_status)
        mithi_form.addRow("Voice:", self.cmb_mithi_voice)
        mithi_form.addRow("", self.lbl_mithi_note)
        vbox.addWidget(self.grp_mithi)

        # 2. Edge TTS (Online)
        self.grp_edge = QGroupBox("Edge TTS (Online)")
        edge_form = QFormLayout(self.grp_edge)

        self.cmb_voice = QComboBox()
        self.chk_all_voices = QCheckBox("Show voices for all languages")
        self.chk_all_voices.toggled.connect(lambda _: self._populate_voice_combo())

        self.sld_rate = QSlider(Qt.Orientation.Horizontal)
        self.sld_rate.setRange(-50, 100)
        self.lbl_rate = QLabel("+0%")
        self.sld_rate.valueChanged.connect(lambda v: self.lbl_rate.setText(f"{v:+d}%"))
        rate_row = QHBoxLayout()
        rate_row.addWidget(self.sld_rate, 1)
        rate_row.addWidget(self.lbl_rate)

        self.sld_pitch = QSlider(Qt.Orientation.Horizontal)
        self.sld_pitch.setRange(-50, 50)
        self.lbl_pitch = QLabel("+0Hz")
        self.sld_pitch.valueChanged.connect(lambda v: self.lbl_pitch.setText(f"{v:+d}Hz"))
        pitch_row = QHBoxLayout()
        pitch_row.addWidget(self.sld_pitch, 1)
        pitch_row.addWidget(self.lbl_pitch)

        self.sld_tts_vol = QSlider(Qt.Orientation.Horizontal)
        self.sld_tts_vol.setRange(-50, 50)
        self.lbl_tts_vol = QLabel("+0%")
        self.sld_tts_vol.valueChanged.connect(lambda v: self.lbl_tts_vol.setText(f"{v:+d}%"))
        vol_row = QHBoxLayout()
        vol_row.addWidget(self.sld_tts_vol, 1)
        vol_row.addWidget(self.lbl_tts_vol)

        self.ed_preview = QLineEdit("হ্যালো, এটি লাইভ ডাবিং ভয়েস প্রিভিউ।")
        self.btn_preview = QPushButton(tr("btn.preview"))
        self.btn_preview.clicked.connect(self._on_preview_voice)
        prev_row = QHBoxLayout()
        prev_row.addWidget(self.ed_preview, 1)
        prev_row.addWidget(self.btn_preview)

        edge_form.addRow("Voice:", self.cmb_voice)
        edge_form.addRow("", self.chk_all_voices)
        edge_form.addRow("Rate:", rate_row)
        edge_form.addRow("Pitch:", pitch_row)
        edge_form.addRow("Voice Volume:", vol_row)
        edge_form.addRow("Preview Text:", prev_row)
        vbox.addWidget(self.grp_edge)

        # 3. Default TTS Engine
        default_tts_layout = QFormLayout()
        self.cmb_default_tts = QComboBox()
        self.lbl_default_tts_hint = self._make_hint_label("")
        default_tts_layout.addRow("Default TTS Engine:", self.cmb_default_tts)
        default_tts_layout.addRow("", self.lbl_default_tts_hint)
        vbox.addLayout(default_tts_layout)

        vbox.addStretch(1)
        self._wrap_tab(w, "Voice")

    def _update_tts_ui_state(self) -> None:
        mithi_installed = self._model_manager.is_installed("mithi-v1-flash")

        dark = is_dark_theme()
        if mithi_installed:
            self.lbl_mithi_status.setText("Installed (Ready to use)")
            self.lbl_mithi_status.setStyleSheet(
                f"color: {'#4ade80' if dark else '#15803d'}; font-weight: bold;"
            )
            self.cmb_mithi_voice.setEnabled(True)
        else:
            self.lbl_mithi_status.setText("Not downloaded (Download from Tools \u2192 Model Manager to enable)")
            self.lbl_mithi_status.setStyleSheet(
                f"color: {'#f87171' if dark else '#dc2626'}; font-weight: 500;"
            )
            self.cmb_mithi_voice.setEnabled(False)

        cur_sel = self.cmb_default_tts.currentData() or self._cfg.tts.engine
        self.cmb_default_tts.blockSignals(True)
        self.cmb_default_tts.clear()
        self.cmb_default_tts.addItem("Edge TTS (Online)", "edge")

        if mithi_installed:
            self.cmb_default_tts.addItem("Mithi v1 Flash (Local TTS)", "mithi")
            self.cmb_default_tts.addItem("Auto (Mithi if supported, else Edge TTS)", "auto")
            self.cmb_default_tts.setEnabled(True)
            self.lbl_default_tts_hint.setText("Local TTS is downloaded. You can select either Edge TTS or Mithi v1 Flash as default.")
            idx = self.cmb_default_tts.findData(cur_sel)
            self.cmb_default_tts.setCurrentIndex(max(0, idx))
        else:
            self.cmb_default_tts.setEnabled(False)
            self.cmb_default_tts.setCurrentIndex(0)
            self.lbl_default_tts_hint.setText("Local TTS is not downloaded. Only Edge TTS can be used as default TTS.")

        self.cmb_default_tts.blockSignals(False)
    # --- 6. Model ---
    def _build_model_tab(self) -> None:
        w = QWidget()
        layout = QVBoxLayout(w)
        self.model_mgr_widget = ModelManagerWidget(self._model_manager, self._cfg, self)
        layout.addWidget(self.model_mgr_widget)

        form = QFormLayout()
        self.cmb_asr_dev = QComboBox()
        for d in ("auto", "cpu", "cuda"):
            self.cmb_asr_dev.addItem(d, d)
        self.cmb_asr_compute = QComboBox()
        for c in ("auto", "int8", "float16", "float32"):
            self.cmb_asr_compute.addItem(c, c)
        self.spn_beam = QSpinBox()
        self.spn_beam.setRange(1, 10)
        self.spn_threads = QSpinBox()
        self.spn_threads.setRange(0, 64)
        self.chk_vad = QCheckBox("Enable Silero VAD filter")
        self.ed_hf_endpoint = QLineEdit()

        form.addRow("ASR Device:", self.cmb_asr_dev)
        form.addRow("Compute Type:", self.cmb_asr_compute)
        form.addRow("Beam Size (1 = fastest):", self.spn_beam)
        form.addRow("CPU Threads (0 = auto):", self.spn_threads)
        form.addRow("", self.chk_vad)
        form.addRow("HuggingFace Endpoint:", self.ed_hf_endpoint)
        layout.addLayout(form)
        self._wrap_tab(w, "Model")

    # --- 7. Translation ---
    def _build_translate_tab(self) -> None:
        w = QWidget()
        form = QFormLayout(w)
        self.cmb_tr_provider = QComboBox()
        self.cmb_tr_provider.addItem("Google Translate (Free)", "google")
        self.cmb_tr_provider.addItem("AI / OpenAI-Compatible (CSE Natural Dubbing)", "ai")
        self.cmb_tr_provider.addItem("MyMemory", "mymemory")
        self.cmb_tr_provider.addItem("LibreTranslate", "libretranslate")

        self.cmb_ai_preset = QComboBox()
        for pid, pname, _url, _model in AI_PROVIDER_PRESETS:
            self.cmb_ai_preset.addItem(pname, pid)
        self.cmb_ai_preset.currentIndexChanged.connect(self._on_ai_preset_changed)

        self.ed_ai_base_url = QLineEdit()
        self.ed_ai_base_url.setPlaceholderText("https://ollama.com/v1")
        self.ed_ai_model = QLineEdit()
        self.ed_ai_model.setPlaceholderText("e.g. gemma4:31b-cloud, gpt-4o-mini")
        self.ed_ai_key = QLineEdit()
        self.ed_ai_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_ai_key.setPlaceholderText("Enter API key to enable AI translation")
        self.ed_ai_key.textChanged.connect(lambda _: self._update_translation_options_state())

        self.ed_ai_prompt = QPlainTextEdit()
        self.ed_ai_prompt.setMinimumHeight(110)
        self.ed_ai_prompt.setPlaceholderText(DEFAULT_AI_SYSTEM_PROMPT)

        self.lbl_ai_note = self._make_hint_label(
            "Note: Each AI request sends up to the previous 2 translated responses as a sliding context window "
            "for natural native continuity. If API Key is empty or AI fails, Google Translate is used as fallback."
        )

        self.ed_lt_url = QLineEdit()
        self.ed_lt_url.setPlaceholderText("https://libretranslate.com")
        self.ed_lt_key = QLineEdit()
        self.ed_lt_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_lt_key.setPlaceholderText("Enter API key to enable LibreTranslate")
        self.ed_lt_key.textChanged.connect(lambda _: self._update_translation_options_state())

        self.spn_tr_timeout = QSpinBox()
        self.spn_tr_timeout.setRange(2, 120)
        self.spn_tr_timeout.setSuffix(" s")
        self.spn_tr_retries = QSpinBox()
        self.spn_tr_retries.setRange(0, 10)

        # Optional Fallback AI Group
        grp_fallback = QGroupBox("Fallback AI Model (Optional)")
        fb_form = QFormLayout(grp_fallback)
        self.chk_ai_fallback_enabled = QCheckBox("Use fallback AI model when primary AI fails")
        self.chk_ai_fallback_enabled.toggled.connect(lambda _: self._update_fallback_ui_state())

        self.cmb_ai_fallback_preset = QComboBox()
        for pid, pname, _url, _model in AI_PROVIDER_PRESETS:
            self.cmb_ai_fallback_preset.addItem(pname, pid)
        self.cmb_ai_fallback_preset.currentIndexChanged.connect(self._on_ai_fallback_preset_changed)

        self.ed_ai_fallback_base_url = QLineEdit()
        self.ed_ai_fallback_base_url.setPlaceholderText("https://ollama.com/v1")
        self.ed_ai_fallback_model = QLineEdit()
        self.ed_ai_fallback_model.setPlaceholderText("Leave empty to skip fallback AI and go to Google Translate")
        self.ed_ai_fallback_api_key = QLineEdit()
        self.ed_ai_fallback_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_ai_fallback_api_key.setPlaceholderText("Enter fallback API key (optional for local Ollama)")

        self.spn_ai_recovery_s = QSpinBox()
        self.spn_ai_recovery_s.setRange(15, 300)
        self.spn_ai_recovery_s.setSingleStep(15)
        self.spn_ai_recovery_s.setSuffix(" s")

        self.lbl_ai_fallback_note = self._make_hint_label(
            "When primary AI fails, dubbing switches to this model first and only falls back to Google Translate "
            "if this model also fails. Periodically probes the primary model to auto-switch back once healthy."
        )

        fb_form.addRow("", self.chk_ai_fallback_enabled)
        fb_form.addRow("Fallback AI Provider:", self.cmb_ai_fallback_preset)
        fb_form.addRow("Fallback Base URL:", self.ed_ai_fallback_base_url)
        fb_form.addRow("Fallback Model:", self.ed_ai_fallback_model)
        fb_form.addRow("Fallback API Key:", self.ed_ai_fallback_api_key)
        fb_form.addRow("Primary Recovery Check:", self.spn_ai_recovery_s)
        fb_form.addRow("", self.lbl_ai_fallback_note)

        form.addRow("Default Translation Mechanism:", self.cmb_tr_provider)
        form.addRow("AI Provider:", self.cmb_ai_preset)
        form.addRow("Base URL:", self.ed_ai_base_url)
        form.addRow("Model Name:", self.ed_ai_model)
        form.addRow("API Key:", self.ed_ai_key)
        form.addRow("System Prompt:", self.ed_ai_prompt)
        form.addRow("", self.lbl_ai_note)
        form.addRow(grp_fallback)
        form.addRow("LibreTranslate URL:", self.ed_lt_url)
        form.addRow("LibreTranslate API Key:", self.ed_lt_key)
        form.addRow("Timeout:", self.spn_tr_timeout)
        form.addRow("Retries:", self.spn_tr_retries)
        self._wrap_tab(w, "Translation")

    @staticmethod
    def _fill_ai_preset_fields(preset_combo: QComboBox, url_edit: QLineEdit, model_edit: QLineEdit) -> None:
        pid = preset_combo.currentData()
        for p_id, _pname, url, model in AI_PROVIDER_PRESETS:
            if p_id == pid:
                url_edit.setText(url)
                model_edit.setText(model)
                break

    def _on_ai_preset_changed(self) -> None:
        self._fill_ai_preset_fields(self.cmb_ai_preset, self.ed_ai_base_url, self.ed_ai_model)

    def _on_ai_fallback_preset_changed(self) -> None:
        self._fill_ai_preset_fields(
            self.cmb_ai_fallback_preset, self.ed_ai_fallback_base_url, self.ed_ai_fallback_model
        )

    def _update_fallback_ui_state(self) -> None:
        enabled = self.chk_ai_fallback_enabled.isChecked()
        for w in (
            self.cmb_ai_fallback_preset,
            self.ed_ai_fallback_base_url,
            self.ed_ai_fallback_model,
            self.ed_ai_fallback_api_key,
            self.spn_ai_recovery_s,
        ):
            w.setEnabled(enabled)

    def _update_translation_options_state(self) -> None:
        has_ai_key = bool(self.ed_ai_key.text().strip())
        has_lt_key = bool(self.ed_lt_key.text().strip())

        ai_idx = self.cmb_tr_provider.findData("ai")
        lt_idx = self.cmb_tr_provider.findData("libretranslate")

        if ai_idx >= 0:
            _set_combo_item_enabled(self.cmb_tr_provider, ai_idx, has_ai_key)
            if has_ai_key:
                self.cmb_tr_provider.setItemText(ai_idx, "AI / OpenAI-Compatible (CSE Natural Dubbing)")
            else:
                self.cmb_tr_provider.setItemText(ai_idx, "AI / OpenAI-Compatible (API Key Required)")

        if lt_idx >= 0:
            _set_combo_item_enabled(self.cmb_tr_provider, lt_idx, has_lt_key)
            if has_lt_key:
                self.cmb_tr_provider.setItemText(lt_idx, "LibreTranslate")
            else:
                self.cmb_tr_provider.setItemText(lt_idx, "LibreTranslate (API Key Required)")

        cur = self.cmb_tr_provider.currentData()
        if (cur == "ai" and not has_ai_key) or (cur == "libretranslate" and not has_lt_key):
            g_idx = self.cmb_tr_provider.findData("google")
            if g_idx >= 0:
                self.cmb_tr_provider.setCurrentIndex(g_idx)

    # --- 8. Cache & Logs ---
    def _build_cache_tab(self) -> None:
        w = QWidget()
        form = QFormLayout(w)
        self.lbl_cache_size = QLabel("Calculating…")
        self.spn_cache_max_gb = QDoubleSpinBox()
        self.spn_cache_max_gb.setRange(0.1, 100.0)
        self.spn_cache_max_gb.setSingleStep(0.5)
        self.spn_cache_max_gb.setSuffix(" GB")
        btn_clear = QPushButton(tr("btn.clear_cache"))
        btn_clear.clicked.connect(self._on_clear_cache)
        btn_open_cache = QPushButton("Open Cache Folder")
        btn_open_cache.clicked.connect(lambda: _open_folder_in_os(self._cache.cache_dir))
        btn_open_logs = QPushButton("Open Log Folder")
        btn_open_logs.clicked.connect(lambda: _open_folder_in_os(self._paths.logs_dir))

        self.cmb_log_level = QComboBox()
        for lv in ("INFO", "DEBUG", "WARNING", "ERROR"):
            self.cmb_log_level.addItem(lv, lv)

        row_btns = QHBoxLayout()
        row_btns.addWidget(btn_clear)
        row_btns.addWidget(btn_open_cache)
        row_btns.addWidget(btn_open_logs)

        form.addRow("Current Cache Size:", self.lbl_cache_size)
        form.addRow("Max Cache Size:", self.spn_cache_max_gb)
        form.addRow("Log Level:", self.cmb_log_level)
        form.addRow("", row_btns)
        self._wrap_tab(w, "Cache && Logs")
        self._refresh_cache_size_label()

    # --- 9. Shortcuts ---
    def _build_shortcuts_tab(self) -> None:
        w = QWidget()
        layout = QVBoxLayout(w)
        self.tbl_shortcuts = QTableWidget(len(DEFAULT_SHORTCUTS), 2)
        self.tbl_shortcuts.setHorizontalHeaderLabels(["Action", "Shortcut"])
        self.tbl_shortcuts.horizontalHeader().setStretchLastSection(True)
        self.tbl_shortcuts.setColumnWidth(0, 260)
        self._shortcut_edits: dict[str, QKeySequenceEdit] = {}

        self.tbl_shortcuts.setUpdatesEnabled(False)
        try:
            for row, (act, _default) in enumerate(DEFAULT_SHORTCUTS.items()):
                lbl_item = QTableWidgetItem(SHORTCUT_LABELS.get(act, act))
                lbl_item.setFlags(lbl_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.tbl_shortcuts.setItem(row, 0, lbl_item)
                edit = QKeySequenceEdit()
                self._shortcut_edits[act] = edit
                self.tbl_shortcuts.setCellWidget(row, 1, edit)
        finally:
            self.tbl_shortcuts.setUpdatesEnabled(True)

        layout.addWidget(self.tbl_shortcuts)
        self._wrap_tab(w, "Shortcuts")

    # --- Data binding ---
    def _load_values_to_ui(self) -> None:
        self._loading_ui = True
        try:
            self._apply_cfg_to_widgets()
        finally:
            self._loading_ui = False

    def _apply_cfg_to_widgets(self) -> None:
        c = self._cfg
        self.cmb_ui_lang.setCurrentIndex(max(0, self.cmb_ui_lang.findData(c.ui.language)))
        self.cmb_theme.setCurrentIndex(max(0, self.cmb_theme.findData(c.ui.theme)))
        self.chk_resume.setChecked(c.player.resume_position)
        self.chk_autoplay.setChecked(c.player.autoplay_next)
        self.cmb_repeat.setCurrentIndex(max(0, self.cmb_repeat.findData(c.player.repeat)))
        self.cmb_hwdec.setCurrentIndex(max(0, self.cmb_hwdec.findData(c.player.hwdec)))
        self.ed_vo.setText(c.player.vo)
        self.ed_shot_dir.setText(c.player.screenshot_dir or str(self._paths.default_screenshot_dir()))
        self.spn_recent_max.setValue(c.player.recent_max)
        self.chk_remember_geom.setChecked(c.window.remember_geometry)

        self.spn_player_vol.setValue(c.player.volume)
        self.cmb_audio_dev.setCurrentIndex(max(0, self.cmb_audio_dev.findData(c.player.audio_device)))
        self.spn_seek_short.setValue(c.player.seek_short)
        self.spn_seek_long.setValue(c.player.seek_long)
        self.spn_sub_size.setValue(c.player.subtitle_size)
        self.chk_sub_vis.setChecked(c.player.subtitle_visible)

        self.chk_dub_enabled.setChecked(c.dub.enabled)
        self.cmb_target_lang.setCurrentIndex(max(0, self.cmb_target_lang.findData(c.dub.target_language)))
        self.cmb_source_lang.setCurrentIndex(max(0, self.cmb_source_lang.findData(c.dub.source_language)))
        self.spn_buffer_s.setValue(c.dub.buffer_seconds)
        self.spn_startup_s.setValue(c.dub.startup_window_seconds)
        self.spn_resume_ahead.setValue(c.dub.resume_lookahead_seconds)
        self.spn_dub_vol.setValue(c.dub.volume)
        self.spn_orig_speech.setValue(c.dub.original_volume_during_speech)
        self.spn_orig_other.setValue(c.dub.original_volume_otherwise)
        self.chk_dub_caps.setChecked(c.dub.show_dub_captions)
        self.chk_src_caps.setChecked(c.dub.show_source_captions)
        self.chk_skip_same.setChecked(c.dub.skip_when_same_language)
        self.chk_fallback_orig.setChecked(c.dub.fallback_to_original_on_failure)
        self.chk_continuous_proc.setChecked(c.dub.continuous_processing)

        self.spn_min_audio_speed.setValue(c.dub.min_audio_speed)
        self.spn_max_audio_speed.setValue(c.dub.max_audio_speed)
        self.cmb_overflow.setCurrentIndex(max(0, self.cmb_overflow.findData(c.dub.overflow_strategy)))
        self.spn_tolerance.setValue(c.dub.sync_tolerance_seconds)
        self.spn_min_vid_speed.setValue(c.dub.min_video_speed)
        self.spn_max_vid_speed.setValue(c.dub.max_video_speed)
        self.spn_offset_ms.setValue(c.dub.audio_offset_ms)

        self.cmb_mithi_voice.setCurrentIndex(max(0, self.cmb_mithi_voice.findData(c.tts.mithi_voice)))
        self._update_tts_ui_state()
        if self.cmb_default_tts.isEnabled():
            idx_tts = self.cmb_default_tts.findData(c.tts.engine)
            if idx_tts >= 0:
                self.cmb_default_tts.setCurrentIndex(idx_tts)
        self.chk_all_voices.setChecked(c.tts.show_all_voices)
        self.sld_rate.setValue(_parse_pct_int(c.tts.rate))
        self.sld_pitch.setValue(_parse_pct_int(c.tts.pitch))
        self.sld_tts_vol.setValue(_parse_pct_int(c.tts.volume))

        self.cmb_asr_dev.setCurrentIndex(max(0, self.cmb_asr_dev.findData(c.asr.device)))
        self.cmb_asr_compute.setCurrentIndex(max(0, self.cmb_asr_compute.findData(c.asr.compute_type)))
        self.spn_beam.setValue(c.asr.beam_size)
        self.spn_threads.setValue(c.asr.cpu_threads)
        self.chk_vad.setChecked(c.asr.vad_filter)
        self.ed_hf_endpoint.setText(c.model.hf_endpoint)

        self.cmb_ai_preset.blockSignals(True)
        self.cmb_ai_preset.setCurrentIndex(max(0, self.cmb_ai_preset.findData(c.translate.ai_provider)))
        self.cmb_ai_preset.blockSignals(False)
        self.ed_ai_base_url.setText(c.translate.ai_base_url)
        self.ed_ai_model.setText(c.translate.ai_model)
        self.ed_ai_key.setText(c.translate.ai_api_key)
        self.ed_ai_prompt.setPlainText(c.translate.ai_system_prompt)
        self.chk_ai_fallback_enabled.setChecked(c.translate.ai_fallback_enabled)
        self.cmb_ai_fallback_preset.blockSignals(True)
        self.cmb_ai_fallback_preset.setCurrentIndex(
            max(0, self.cmb_ai_fallback_preset.findData(c.translate.ai_fallback_provider))
        )
        self.cmb_ai_fallback_preset.blockSignals(False)
        self.ed_ai_fallback_base_url.setText(c.translate.ai_fallback_base_url)
        self.ed_ai_fallback_model.setText(c.translate.ai_fallback_model)
        self.ed_ai_fallback_api_key.setText(c.translate.ai_fallback_api_key)
        self.spn_ai_recovery_s.setValue(c.translate.ai_recovery_check_seconds)
        self.ed_lt_url.setText(c.translate.libretranslate_url)
        self.ed_lt_key.setText(c.translate.libretranslate_key)
        self.spn_tr_timeout.setValue(c.translate.timeout_s)
        self.spn_tr_retries.setValue(c.translate.retries)

        self._update_fallback_ui_state()
        self._update_translation_options_state()
        target_prov = c.translate.provider
        if target_prov == "ai" and not c.translate.ai_api_key.strip():
            target_prov = "google"
        elif target_prov == "libretranslate" and not c.translate.libretranslate_key.strip():
            target_prov = "google"
        idx_prov = self.cmb_tr_provider.findData(target_prov)
        self.cmb_tr_provider.setCurrentIndex(max(0, idx_prov))

        self.spn_cache_max_gb.setValue(c.cache.max_gb)
        self.cmb_log_level.setCurrentIndex(max(0, self.cmb_log_level.findData(c.ui.log_level)))

        for act, edit in self._shortcut_edits.items():
            edit.setKeySequence(c.shortcuts.get(act, DEFAULT_SHORTCUTS[act]))

    def _collect_ui_to_cfg(self) -> bool:
        c = self._cfg
        c.ui.language = self.cmb_ui_lang.currentData()
        c.ui.theme = self.cmb_theme.currentData()
        c.player.resume_position = self.chk_resume.isChecked()
        c.player.autoplay_next = self.chk_autoplay.isChecked()
        c.player.repeat = self.cmb_repeat.currentData()
        c.player.hwdec = self.cmb_hwdec.currentData()
        c.player.vo = self.ed_vo.text().strip()
        c.player.screenshot_dir = self.ed_shot_dir.text().strip()
        c.player.recent_max = self.spn_recent_max.value()
        c.window.remember_geometry = self.chk_remember_geom.isChecked()

        c.player.volume = self.spn_player_vol.value()
        c.player.audio_device = self.cmb_audio_dev.currentData() or "auto"
        c.player.seek_short = self.spn_seek_short.value()
        c.player.seek_long = self.spn_seek_long.value()
        c.player.subtitle_size = self.spn_sub_size.value()
        c.player.subtitle_visible = self.chk_sub_vis.isChecked()

        c.dub.enabled = self.chk_dub_enabled.isChecked()
        c.dub.target_language = self.cmb_target_lang.currentData()
        c.dub.source_language = self.cmb_source_lang.currentData()
        c.dub.buffer_seconds = self.spn_buffer_s.value()
        c.dub.startup_window_seconds = self.spn_startup_s.value()
        c.dub.resume_lookahead_seconds = self.spn_resume_ahead.value()
        c.dub.volume = self.spn_dub_vol.value()
        c.dub.original_volume_during_speech = self.spn_orig_speech.value()
        c.dub.original_volume_otherwise = self.spn_orig_other.value()
        c.dub.show_dub_captions = self.chk_dub_caps.isChecked()
        c.dub.show_source_captions = self.chk_src_caps.isChecked()
        c.dub.skip_when_same_language = self.chk_skip_same.isChecked()
        c.dub.fallback_to_original_on_failure = self.chk_fallback_orig.isChecked()
        c.dub.continuous_processing = self.chk_continuous_proc.isChecked()

        c.dub.min_audio_speed = self.spn_min_audio_speed.value()
        c.dub.max_audio_speed = self.spn_max_audio_speed.value()
        c.dub.overflow_strategy = self.cmb_overflow.currentData()
        c.dub.sync_tolerance_seconds = self.spn_tolerance.value()
        c.dub.min_video_speed = self.spn_min_vid_speed.value()
        c.dub.max_video_speed = self.spn_max_vid_speed.value()
        c.dub.audio_offset_ms = self.spn_offset_ms.value()

        c.tts.engine = self.cmb_default_tts.currentData() or "edge"
        c.tts.mithi_voice = self.cmb_mithi_voice.currentData() or "charvi"
        if self.cmb_voice.currentData():
            c.tts.voice = self.cmb_voice.currentData()
            c.tts.voice_by_language[c.dub.target_language] = c.tts.voice
        c.tts.show_all_voices = self.chk_all_voices.isChecked()
        c.tts.rate = f"{self.sld_rate.value():+d}%"
        c.tts.pitch = f"{self.sld_pitch.value():+d}Hz"
        c.tts.volume = f"{self.sld_tts_vol.value():+d}%"

        c.asr.device = self.cmb_asr_dev.currentData()
        c.asr.compute_type = self.cmb_asr_compute.currentData()
        c.asr.beam_size = self.spn_beam.value()
        c.asr.cpu_threads = self.spn_threads.value()
        c.asr.vad_filter = self.chk_vad.isChecked()
        c.model.hf_endpoint = self.ed_hf_endpoint.text().strip()

        tr_prov = self.cmb_tr_provider.currentData() or "google"
        if tr_prov == "ai" and not self.ed_ai_key.text().strip():
            tr_prov = "google"
        if tr_prov == "libretranslate" and not self.ed_lt_key.text().strip():
            tr_prov = "google"
        c.translate.provider = tr_prov
        c.translate.ai_provider = self.cmb_ai_preset.currentData() or "ollama_cloud"
        c.translate.ai_base_url = self.ed_ai_base_url.text().strip()
        c.translate.ai_model = self.ed_ai_model.text().strip()
        c.translate.ai_api_key = self.ed_ai_key.text().strip()
        c.translate.ai_system_prompt = self.ed_ai_prompt.toPlainText().strip() or DEFAULT_AI_SYSTEM_PROMPT
        c.translate.ai_fallback_enabled = self.chk_ai_fallback_enabled.isChecked()
        c.translate.ai_fallback_provider = self.cmb_ai_fallback_preset.currentData() or "ollama_cloud"
        c.translate.ai_fallback_base_url = self.ed_ai_fallback_base_url.text().strip()
        c.translate.ai_fallback_model = self.ed_ai_fallback_model.text().strip()
        c.translate.ai_fallback_api_key = self.ed_ai_fallback_api_key.text().strip()
        c.translate.ai_recovery_check_seconds = self.spn_ai_recovery_s.value()
        c.translate.libretranslate_url = self.ed_lt_url.text().strip()
        c.translate.libretranslate_key = self.ed_lt_key.text().strip()
        c.translate.timeout_s = self.spn_tr_timeout.value()
        c.translate.retries = self.spn_tr_retries.value()

        c.cache.max_gb = self.spn_cache_max_gb.value()
        c.ui.log_level = self.cmb_log_level.currentData()

        new_sc = {act: edit.keySequence().toString() for act, edit in self._shortcut_edits.items()}
        conflicts = find_shortcut_conflicts(new_sc)
        if conflicts:
            msg = "\n".join(f"{seq}: {', '.join(acts)}" for seq, acts in conflicts.items())
            QMessageBox.warning(self, "Shortcut Conflict", f"Duplicate shortcuts found:\n{msg}")
            return False
        c.shortcuts = new_sc
        validate_and_clamp(c)
        return True

    def _current_ui_snapshot(self) -> tuple:
        """Return comparable snapshot of all persisted UI control states."""
        tr_prov = self.cmb_tr_provider.currentData() or "google"
        if tr_prov == "ai" and not self.ed_ai_key.text().strip():
            tr_prov = "google"
        if tr_prov == "libretranslate" and not self.ed_lt_key.text().strip():
            tr_prov = "google"
        return (
            # General
            self.cmb_ui_lang.currentData(),
            self.cmb_theme.currentData(),
            self.chk_resume.isChecked(),
            self.chk_autoplay.isChecked(),
            self.cmb_repeat.currentData(),
            self.cmb_hwdec.currentData(),
            self.ed_vo.text().strip(),
            self.ed_shot_dir.text().strip(),
            self.spn_recent_max.value(),
            self.chk_remember_geom.isChecked(),
            # Playback
            self.spn_player_vol.value(),
            self.cmb_audio_dev.currentData() or "auto",
            self.spn_seek_short.value(),
            self.spn_seek_long.value(),
            self.spn_sub_size.value(),
            self.chk_sub_vis.isChecked(),
            # Dubbing
            self.chk_dub_enabled.isChecked(),
            self.cmb_target_lang.currentData(),
            self.cmb_source_lang.currentData(),
            self.spn_buffer_s.value(),
            self.spn_startup_s.value(),
            self.spn_resume_ahead.value(),
            self.spn_dub_vol.value(),
            self.spn_orig_speech.value(),
            self.spn_orig_other.value(),
            self.chk_dub_caps.isChecked(),
            self.chk_src_caps.isChecked(),
            self.chk_skip_same.isChecked(),
            self.chk_fallback_orig.isChecked(),
            self.chk_continuous_proc.isChecked(),
            # Sync
            round(self.spn_min_audio_speed.value(), 4),
            round(self.spn_max_audio_speed.value(), 4),
            self.cmb_overflow.currentData(),
            round(self.spn_tolerance.value(), 4),
            round(self.spn_min_vid_speed.value(), 4),
            round(self.spn_max_vid_speed.value(), 4),
            self.spn_offset_ms.value(),
            # Voice
            self.cmb_default_tts.currentData() or "edge",
            self.cmb_mithi_voice.currentData() or "charvi",
            self.cmb_voice.currentData() or self._cfg.tts.voice,
            self.chk_all_voices.isChecked(),
            self.sld_rate.value(),
            self.sld_pitch.value(),
            self.sld_tts_vol.value(),
            # Model / ASR
            self._cfg.model.dir,
            self.cmb_asr_dev.currentData(),
            self.cmb_asr_compute.currentData(),
            self.spn_beam.value(),
            self.spn_threads.value(),
            self.chk_vad.isChecked(),
            self.ed_hf_endpoint.text().strip(),
            # Translation
            tr_prov,
            self.cmb_ai_preset.currentData() or "ollama_cloud",
            self.ed_ai_base_url.text().strip(),
            self.ed_ai_model.text().strip(),
            self.ed_ai_key.text().strip(),
            self.ed_ai_prompt.toPlainText().strip() or DEFAULT_AI_SYSTEM_PROMPT,
            self.chk_ai_fallback_enabled.isChecked(),
            self.cmb_ai_fallback_preset.currentData() or "ollama_cloud",
            self.ed_ai_fallback_base_url.text().strip(),
            self.ed_ai_fallback_model.text().strip(),
            self.ed_ai_fallback_api_key.text().strip(),
            self.spn_ai_recovery_s.value(),
            self.ed_lt_url.text().strip(),
            self.ed_lt_key.text().strip(),
            self.spn_tr_timeout.value(),
            self.spn_tr_retries.value(),
            # Cache & Logs
            round(self.spn_cache_max_gb.value(), 4),
            self.cmb_log_level.currentData(),
            # Shortcuts
            tuple((act, edit.keySequence().toString()) for act, edit in sorted(self._shortcut_edits.items())),
        )

    def _is_dirty(self) -> bool:
        if self._baseline_snapshot is None:
            return False
        return self._current_ui_snapshot() != self._baseline_snapshot

    def _update_apply_state(self, *_args) -> None:
        if self._loading_ui:
            return
        self._btn_apply.setEnabled(self._is_dirty())

    def _mark_clean(self) -> None:
        self._baseline_snapshot = self._current_ui_snapshot()
        self._btn_apply.setEnabled(False)

    def _connect_dirty_signals(self) -> None:
        for w in self.tabs.findChildren(QWidget):
            if isinstance(w, QCheckBox):
                w.toggled.connect(self._update_apply_state)
            elif isinstance(w, QComboBox):
                w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                w.installEventFilter(self._wheel_filter)
                w.currentIndexChanged.connect(self._update_apply_state)
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.installEventFilter(self._wheel_filter)
                le = w.lineEdit()
                if le is not None:
                    le.installEventFilter(self._wheel_filter)
                w.valueChanged.connect(self._update_apply_state)
            elif isinstance(w, QSlider):
                w.installEventFilter(self._wheel_filter)
                w.valueChanged.connect(self._update_apply_state)
            elif isinstance(w, QLineEdit):
                if w is self.ed_preview or w.objectName() == "qt_spinbox_lineedit":
                    continue
                w.textChanged.connect(self._update_apply_state)
            elif isinstance(w, QPlainTextEdit):
                w.textChanged.connect(self._update_apply_state)
            elif isinstance(w, QKeySequenceEdit):
                w.keySequenceChanged.connect(self._update_apply_state)
        self.model_mgr_widget.model_dir_changed.connect(self._update_apply_state)

    def update_audio_devices(self, audio_devices: list[dict[str, str]]) -> None:
        """Populate audio output devices asynchronously without resetting user edits or dirty state."""
        if audio_devices == self._audio_devices:
            return
        try:
            from shiboken6 import isValid
            if not isValid(self) or not isValid(self.cmb_audio_dev):
                return
        except Exception:
            pass
        was_dirty = self._is_dirty()
        cur_data = self.cmb_audio_dev.currentData() or self._cfg.player.audio_device
        self._audio_devices = list(audio_devices)
        self.cmb_audio_dev.blockSignals(True)
        self.cmb_audio_dev.clear()
        self.cmb_audio_dev.addItem("Auto (System Default)", "auto")
        for d in self._audio_devices:
            if d.get("name") and d["name"] != "auto":
                self.cmb_audio_dev.addItem(d.get("description") or d["name"], d["name"])
        idx = self.cmb_audio_dev.findData(cur_data)
        self.cmb_audio_dev.setCurrentIndex(max(0, idx))
        self.cmb_audio_dev.blockSignals(False)
        if not was_dirty and self._baseline_snapshot is not None:
            self._baseline_snapshot = self._current_ui_snapshot()

    def prepare_open(
        self,
        cfg: AppConfig,
        audio_devices: list[dict[str, str]],
        initial_tab: int = 0,
    ) -> None:
        self._orig_cfg = cfg
        self._cfg = copy.deepcopy(cfg)

        if audio_devices != self._audio_devices:
            self._audio_devices = list(audio_devices)
            self.cmb_audio_dev.blockSignals(True)
            self.cmb_audio_dev.clear()
            self.cmb_audio_dev.addItem("Auto (System Default)", "auto")
            for d in self._audio_devices:
                if d.get("name") and d["name"] != "auto":
                    self.cmb_audio_dev.addItem(d.get("description") or d["name"], d["name"])
            self.cmb_audio_dev.blockSignals(False)

        self.model_mgr_widget.refresh_for_config(self._cfg)
        if is_dark_theme() != self._last_theme_dark:
            self.refresh_theme()
        self._load_values_to_ui()
        if self._all_voices:
            self._populate_voice_combo()
        else:
            self._load_voices_async()
        self._refresh_cache_size_label()
        self._mark_clean()
        self.tabs.setCurrentIndex(max(0, min(self.tabs.count() - 1, initial_tab)))

    def _load_voices_async(self) -> None:
        run_in_thread(
            list_voices_cached,
            self._tts,
            self._cache.cache_dir,
            on_finished=self._on_voices_loaded,
            on_error=lambda _err: None,
        )

    def _on_voices_loaded(self, voices: list[VoiceInfo]) -> None:
        try:
            from shiboken6 import isValid
            if not isValid(self) or not isValid(self.cmb_voice):
                return
        except Exception:
            pass
        try:
            was_dirty = self._is_dirty()
            self._all_voices = voices
            self._populate_voice_combo()
            if not was_dirty and self._baseline_snapshot is not None:
                self._baseline_snapshot = self._current_ui_snapshot()
            self._update_apply_state()
        except RuntimeError:
            pass

    def _on_target_lang_changed(self) -> None:
        lang = self.cmb_target_lang.currentData()
        if not lang:
            return
        self._populate_voice_combo(auto_pick_for_lang=lang)

    def _populate_voice_combo(self, auto_pick_for_lang: str | None = None) -> None:
        lang = self.cmb_target_lang.currentData() or "bn"
        voices = (
            self._all_voices
            if self.chk_all_voices.isChecked()
            else filter_voices_for_language(self._all_voices, lang)
        )
        if not voices:
            voices = self._all_voices

        self.cmb_voice.blockSignals(True)
        self.cmb_voice.clear()
        for v in sorted(voices, key=lambda x: (x.locale, x.short_name)):
            label = f"[{v.locale}] {v.short_name} — {v.gender}"
            self.cmb_voice.addItem(label, v.short_name)

        target_voice = (
            pick_default_voice(auto_pick_for_lang, self._cfg.tts.voice_by_language, self._all_voices)
            if auto_pick_for_lang
            else self._cfg.tts.voice
        )
        idx = self.cmb_voice.findData(target_voice)
        if idx >= 0:
            self.cmb_voice.setCurrentIndex(idx)
        self.cmb_voice.blockSignals(False)

    def _on_preview_voice(self) -> None:
        text = self.ed_preview.text().strip() or "Hello, this is a voice preview."
        voice = self.cmb_voice.currentData() or self._cfg.tts.voice
        rate = f"{self.sld_rate.value():+d}%"
        pitch = f"{self.sld_pitch.value():+d}Hz"
        vol = f"{self.sld_tts_vol.value():+d}%"
        self.btn_preview.setEnabled(False)

        def _work() -> Path:
            fd, tmp_str = tempfile.mkstemp(prefix="livedub_preview_", suffix=".mp3", dir=str(self._cache.cache_dir))
            os.close(fd)
            out = Path(tmp_str)
            self._tts.synthesize(text, voice, rate, pitch, vol, out)
            return out

        def _done(path: Path) -> None:
            try:
                from shiboken6 import isValid
                if not isValid(self) or not isValid(self.btn_preview):
                    return
            except Exception:
                pass
            try:
                self.btn_preview.setEnabled(True)
                self._dub_player.play(-1, path, tempo=1.0, volume=self.spn_dub_vol.value())
            except RuntimeError:
                pass

        def _err(msg: str) -> None:
            try:
                from shiboken6 import isValid
                if not isValid(self) or not isValid(self.btn_preview):
                    return
            except Exception:
                pass
            try:
                self.btn_preview.setEnabled(True)
                QMessageBox.warning(self, "Voice Preview", f"Preview failed: {msg}")
            except RuntimeError:
                pass

        run_in_thread(_work, on_finished=_done, on_error=_err)

    def _refresh_cache_size_label(self) -> None:
        try:
            sz = self._cache.get_cache_size_bytes()
            self.lbl_cache_size.setText(f"{sz / (1024 * 1024):.1f} MB")
        except Exception:
            self.lbl_cache_size.setText("0.0 MB")

    def _on_clear_cache(self) -> None:
        try:
            self._cache.clear_all()
        except Exception as exc:
            QMessageBox.warning(self, "Cache", f"Could not clear all cache files: {exc}")
        self._refresh_cache_size_label()

    def _reset_current_tab(self) -> None:
        idx = self.tabs.currentIndex()
        tab_sections = {
            0: ("ui", "window"),
            1: ("player",),
            2: ("dub",),
            3: ("dub",),
            4: ("tts",),
            5: ("model", "asr"),
            6: ("translate",),
            7: ("cache",),
            8: ("shortcuts",),
        }
        for sec in tab_sections.get(idx, ()):
            reset_section(self._cfg, sec)
        self._load_values_to_ui()
        self._update_apply_state()

    def refresh_theme(self) -> None:
        self._last_theme_dark = is_dark_theme()
        hint_css = f"color: {self._hint_color()}; font-size: 11px;"
        for lbl in self._hint_labels:
            lbl.setStyleSheet(hint_css)
        self.model_mgr_widget.refresh_theme()
        self._update_tts_ui_state()

    def _on_apply(self) -> bool:
        if not self._collect_ui_to_cfg():
            return False
        applied = copy.deepcopy(self._cfg)
        self._orig_cfg = copy.deepcopy(applied)
        self.settings_applied.emit(applied)
        self._mark_clean()
        return True

    def _on_ok(self) -> None:
        if self._on_apply():
            self.accept()
