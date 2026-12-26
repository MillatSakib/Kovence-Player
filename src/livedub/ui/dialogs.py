"""Auxiliary dialogs: Open URL, Media Info, Diagnostics, Privacy Note, About, Missing libmpv."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig
from ..constants import (
    APP_NAME,
    APP_VERSION,
    APP_WEBSITE_URL,
    DEVELOPER_NAME,
    DEVELOPER_URL,
)
from .theme import is_dark_theme
from ..dub.asr import ASREngine
from ..dub.audio_extract import find_ffmpeg
from ..dub.model_manager import ModelManager
from ..dub.translate import build_translator
from ..dub.tts import EdgeTTSProvider
from ..i18n import tr
from ..paths import AppPaths, get_bin_dir
from ..utils.net import check_internet
from ..utils.threads import run_in_thread


class OpenUrlDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Open URL")
        self.resize(460, 120)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Enter media URL (http, https, rtsp, YouTube via yt-dlp):"))
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://...")
        layout.addWidget(self.url_edit)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def url(self) -> str:
        return self.url_edit.text().strip()


class MediaInfoDialog(QDialog):
    def __init__(self, info: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Media Info")
        self.resize(520, 400)
        layout = QVBoxLayout(self)
        text = QTextEdit()
        text.setReadOnly(True)
        lines = []
        for k in (
            "media-title", "path", "file-format", "duration",
            "video-codec", "width", "height", "container-fps", "video-bitrate",
            "audio-codec", "audio-bitrate", "audio-params",
        ):
            val = info.get(k)
            if val is not None:
                lines.append(f"{k}: {val}")
        tracks = info.get("track-list") or []
        if tracks:
            lines.append("\nTracks:")
            for t in tracks:
                lines.append(
                    f"  [{t.get('type')}] id={t.get('id')} lang={t.get('lang', '?')} "
                    f"title={t.get('title', '')} codec={t.get('codec', '')}"
                )
        text.setPlainText("\n".join(lines) or "No media loaded.")
        layout.addWidget(text)
        btn = QPushButton(tr("btn.close"))
        btn.clicked.connect(self.accept)
        layout.addWidget(btn, alignment=Qt.AlignmentFlag.AlignRight)


class DiagnosticsDialog(QDialog):
    """Displays libmpv version, ffmpeg path, model status, ASR device, and connectivity test."""

    def __init__(
        self,
        mpv_version: str,
        cfg: AppConfig,
        model_manager: ModelManager,
        tts: EdgeTTSProvider,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Diagnostics")
        self.resize(540, 380)
        self._cfg = cfg
        self._tts = tts

        layout = QVBoxLayout(self)
        form = QFormLayout()

        ffmpeg_path = find_ffmpeg() or "NOT FOUND"
        model_status = model_manager.get_status(cfg.model.id, cfg.model.dir)
        asr = ASREngine.instance()
        device_info = (
            f"{asr.active_device} ({asr.active_compute_type})"
            if asr.is_loaded
            else f"configured: {cfg.asr.device} / {cfg.asr.compute_type} (not loaded yet)"
        )

        form.addRow("libmpv:", QLabel(mpv_version))
        form.addRow("ffmpeg:", QLabel(ffmpeg_path))
        form.addRow(f"Model ({cfg.model.id}):", QLabel(model_status))
        form.addRow("ASR device:", QLabel(device_info))
        layout.addLayout(form)

        self.net_output = QTextEdit()
        self.net_output.setReadOnly(True)
        self.net_output.setPlaceholderText("Click 'Run Connectivity Test' to check Edge TTS & Translator…")
        layout.addWidget(self.net_output, 1)

        row = QHBoxLayout()
        self.btn_test = QPushButton("Run Connectivity Test")
        self.btn_test.clicked.connect(self._run_test)
        btn_close = QPushButton(tr("btn.close"))
        btn_close.clicked.connect(self.accept)
        row.addWidget(self.btn_test)
        row.addStretch(1)
        row.addWidget(btn_close)
        layout.addLayout(row)

    def _run_test(self) -> None:
        self.btn_test.setEnabled(False)
        self.net_output.setPlainText("Testing connectivity…")

        def _work() -> str:
            lines = []
            ok_hf, msg_hf = check_internet(self._cfg.model.hf_endpoint)
            lines.append(f"HuggingFace ({self._cfg.model.hf_endpoint}): {'OK' if ok_hf else 'FAIL'} ({msg_hf})")
            try:
                tr_impl = build_translator(
                    self._cfg.translate.provider,
                    timeout_s=self._cfg.translate.timeout_s,
                    libretranslate_url=self._cfg.translate.libretranslate_url,
                    libretranslate_key=self._cfg.translate.libretranslate_key,
                    ai_provider=self._cfg.translate.ai_provider,
                    ai_base_url=self._cfg.translate.ai_base_url,
                    ai_model=self._cfg.translate.ai_model,
                    ai_api_key=self._cfg.translate.ai_api_key,
                    ai_extra_body=self._cfg.translate.ai_extra_body,
                    ai_system_prompt=self._cfg.translate.ai_system_prompt,
                    ai_fallback_enabled=self._cfg.translate.ai_fallback_enabled,
                    ai_fallback_provider=self._cfg.translate.ai_fallback_provider,
                    ai_fallback_base_url=self._cfg.translate.ai_fallback_base_url,
                    ai_fallback_model=self._cfg.translate.ai_fallback_model,
                    ai_fallback_api_key=self._cfg.translate.ai_fallback_api_key,
                    ai_fallback_extra_body=self._cfg.translate.ai_fallback_extra_body,
                    ai_recovery_check_seconds=self._cfg.translate.ai_recovery_check_seconds,
                )
                try:
                    res = tr_impl.translate(["Hello"], "en", "bn")
                    active_id = getattr(tr_impl, "active_provider_cache_id", self._cfg.translate.provider)
                    lines.append(f"Translator ({active_id}): OK -> {res[0]}")
                finally:
                    close_fn = getattr(tr_impl, "close", None)
                    if callable(close_fn):
                        close_fn()
            except Exception as exc:
                lines.append(f"Translator ({self._cfg.translate.provider}): FAIL ({exc})")
            try:
                voices = self._tts.list_voices()
                lines.append(f"Edge TTS list_voices: OK ({len(voices)} voices)")
            except Exception as exc:
                lines.append(f"Edge TTS list_voices: FAIL ({exc})")
            return "\n".join(lines)

        def _done(report: str) -> None:
            try:
                from shiboken6 import isValid
                if not isValid(self) or not isValid(self.net_output):
                    return
            except Exception:
                pass
            try:
                self.net_output.setPlainText(report)
                self.btn_test.setEnabled(True)
            except RuntimeError:
                pass

        run_in_thread(_work, on_finished=_done, on_error=lambda e: _done(f"Error: {e}"))


def show_privacy_note_if_needed(cfg: AppConfig, parent: QWidget | None = None) -> bool:
    """Show first-time dubbing privacy note; return True if user acknowledges."""
    if cfg.dub.privacy_acknowledged:
        return True
    ans = QMessageBox.information(
        parent,
        tr("dub.privacy_title"),
        tr("dub.privacy_body"),
        QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
    )
    if ans == QMessageBox.StandardButton.Ok:
        cfg.dub.privacy_acknowledged = True
        return True
    return False


def show_missing_libmpv_dialog(error_detail: str) -> None:
    """Show platform-specific instructions when libmpv cannot be loaded."""
    if sys.platform.startswith("win"):
        bin_dir = get_bin_dir()
        msg = (
            f"{APP_NAME} could not load libmpv-2.dll.\n\n"
            f"Please download a Windows libmpv build and place libmpv-2.dll in:\n"
            f"  {bin_dir}\n\n"
            f"Details: {error_detail}"
        )
    else:
        msg = (
            f"{APP_NAME} could not load libmpv.\n\n"
            f"On Ubuntu 24.04 run:\n  sudo apt install -y libmpv2 libmpv-dev\n"
            f"On Ubuntu 22.04 run:\n  sudo apt install -y libmpv1 libmpv-dev\n\n"
            f"Details: {error_detail}"
        )
    QMessageBox.critical(None, f"{APP_NAME} — Missing libmpv", msg)


def build_about_html() -> str:
    link_color = "#fb923c" if is_dark_theme() else "#ea580c"
    return (
        f"<h3>{APP_NAME} {APP_VERSION}</h3>"
        "<p>Cross-platform media player powered by libmpv, faster-whisper, "
        "deep-translator, and Microsoft Edge TTS.</p>"
        f'<p>Developed by <a href="{DEVELOPER_URL}" '
        f'style="color:{link_color}; text-decoration:underline;"><b>{DEVELOPER_NAME}</b></a><br>'
        f'Website: <a href="{APP_WEBSITE_URL}" '
        f'style="color:{link_color}; text-decoration:underline;">{APP_WEBSITE_URL}</a></p>'
    )


def show_about_dialog(parent: QWidget | None = None) -> None:
    QMessageBox.about(parent, f"About {APP_NAME}", build_about_html())
