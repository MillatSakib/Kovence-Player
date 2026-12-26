"""Model Manager widget and dialog with download icon, progress, pause/resume, verify, delete."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig
from ..constants import MODEL_REGISTRY
from ..dub.model_manager import ModelDownloadTask, ModelManager
from ..i18n import tr
from .icons import make_icon
from .theme import is_dark_theme


def _chip_stylesheet(role: str) -> str:
    dark = is_dark_theme()
    dark_styles = {
        "installed": ("#14532d", "#bbf7d0", "#22c55e"),
        "corrupted": ("#7f1d1d", "#fee2e2", "#ef4444"),
        "downloading": ("#431407", "#fed7aa", "#f97316"),
        "not_installed": ("#1e2533", "#cbd5e1", "#334155"),
    }
    light_styles = {
        "installed": ("#dcfce7", "#166534", "#86efac"),
        "corrupted": ("#fee2e2", "#991b1b", "#fca5a5"),
        "downloading": ("#ffedd5", "#9a3412", "#fdba74"),
        "not_installed": ("#e2e8f0", "#334155", "#cbd5e1"),
    }
    bg, fg, border = (dark_styles if dark else light_styles).get(
        role, (dark_styles if dark else light_styles)["not_installed"]
    )
    return (
        f"padding: 3px 10px; border-radius: 10px; font-weight: 600; font-size: 12px; "
        f"background-color: {bg}; color: {fg}; border: 1px solid {border};"
    )


def _open_folder_in_os(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


class ModelRowWidget(QFrame):
    """Single row in Model Manager corresponding to a MODEL_REGISTRY entry."""

    model_installed = Signal(str)

    def __init__(
        self,
        model_id: str,
        info: dict,
        manager: ModelManager,
        cfg: AppConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_id = model_id
        self.info = info
        self.manager = manager
        self.cfg = cfg

        self.setFrameShape(QFrame.Shape.StyledPanel)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        top = QHBoxLayout()
        title = QLabel(f"<b>{info['title']}</b>  (≈ {info['approx_size_mb']} MB)")
        self._chip_role = "not_installed"
        self.status_chip = QLabel("Not installed")
        self.status_chip.setStyleSheet(_chip_stylesheet("not_installed"))

        self.btn_download = QPushButton("Download")
        self.btn_download.setIconSize(QSize(15, 15))
        self.btn_download.setToolTip("Download model")
        self.btn_download.clicked.connect(self._on_download)

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setIconSize(QSize(15, 15))
        self.btn_pause.clicked.connect(self._on_pause_resume)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setIconSize(QSize(15, 15))
        self.btn_cancel.clicked.connect(self._on_cancel)

        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setIconSize(QSize(15, 15))
        self.btn_delete.clicked.connect(self._on_delete)

        self.btn_open = QPushButton("")
        self.btn_open.setFixedWidth(36)
        self.btn_open.setIconSize(QSize(16, 16))
        self.btn_open.setToolTip(tr("btn.open_folder"))
        self.btn_open.clicked.connect(self._on_open_folder)

        top.addWidget(title, 1)
        top.addWidget(self.status_chip)
        top.addWidget(self.btn_download)
        top.addWidget(self.btn_pause)
        top.addWidget(self.btn_cancel)
        top.addWidget(self.btn_delete)
        top.addWidget(self.btn_open)
        root.addLayout(top)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.hide()
        self.detail_label = QLabel("")
        self.detail_label.hide()
        root.addWidget(self.progress_bar)
        root.addWidget(self.detail_label)

        self._connected_task: ModelDownloadTask | None = None
        self._pause_icon_mode = "pause"
        self._last_theme_dark: bool | None = None
        self._last_chip_style_key: tuple[str, bool] | None = None
        self.refresh_theme()
        self.refresh_state()

    def _apply_chip_style(self, role: str) -> None:
        dark = is_dark_theme()
        key = (role, dark)
        if key == self._last_chip_style_key:
            return
        self._last_chip_style_key = key
        self.status_chip.setStyleSheet(_chip_stylesheet(role))

    def refresh_theme(self) -> None:
        dark = is_dark_theme()
        self._apply_chip_style(self._chip_role)
        if dark == self._last_theme_dark:
            return
        self._last_theme_dark = dark
        fg = "#e2e8f0" if dark else "#1e293b"
        dis = "#64748b" if dark else "#94a3b8"
        danger = "#fca5a5" if dark else "#dc2626"
        self.btn_download.setIcon(make_icon("download", "#ea580c" if not dark else "#fb923c", 15, dis))
        self.btn_pause.setIcon(make_icon(self._pause_icon_mode, fg, 15, dis))
        self.btn_cancel.setIcon(make_icon("close", fg, 15, dis))
        self.btn_delete.setIcon(make_icon("trash", danger, 15, dis))
        self.btn_open.setIcon(make_icon("folder", fg, 16, dis))

    def _custom_dir(self) -> str:
        return self.cfg.model.dir if self.cfg.model.id == self.model_id else ""

    def refresh_state(self) -> None:
        custom = self._custom_dir()
        st = self.manager.get_status(self.model_id, custom)
        if st == "installed":
            self._chip_role = "installed"
            self.status_chip.setText("Installed ✓")
            self._apply_chip_style("installed")
            self.btn_download.hide()
            self.btn_pause.hide()
            self.btn_cancel.hide()
            self.btn_delete.show()
            self.progress_bar.hide()
            self.detail_label.hide()
        elif st in ("downloading", "paused"):
            self._chip_role = "downloading"
            self._apply_chip_style("downloading")
            self.btn_download.hide()
            self.btn_pause.show()
            next_mode = "play" if st == "paused" else "pause"
            if next_mode != self._pause_icon_mode:
                self._pause_icon_mode = next_mode
                fg = "#e2e8f0" if is_dark_theme() else "#1e293b"
                self.btn_pause.setIcon(make_icon(self._pause_icon_mode, fg, 15))
            self.btn_pause.setText("Resume" if st == "paused" else "Pause")
            self.btn_cancel.show()
            self.btn_delete.hide()
            self.progress_bar.show()
            self.detail_label.show()
        elif st == "corrupted":
            self._chip_role = "corrupted"
            self.status_chip.setText("Corrupted")
            self._apply_chip_style("corrupted")
            self.btn_download.setText("Re-download")
            self.btn_download.show()
            self.btn_pause.hide()
            self.btn_cancel.hide()
            self.btn_delete.show()
            self.progress_bar.hide()
            self.detail_label.hide()
        else:
            self._chip_role = "not_installed"
            self.status_chip.setText("Not installed")
            self._apply_chip_style("not_installed")
            self.btn_download.setText("Download")
            self.btn_download.show()
            self.btn_pause.hide()
            self.btn_cancel.hide()
            self.btn_delete.hide()
            self.progress_bar.hide()
            self.detail_label.hide()

        task = self.manager.get_task(self.model_id)
        if task is not None:
            self._attach_task(task)

    def _attach_task(self, task: ModelDownloadTask) -> None:
        if self._connected_task is task:
            return
        if self._connected_task is not None:
            try:
                self._connected_task.progress.disconnect(self._on_progress)
                self._connected_task.status_changed.disconnect(self._on_status)
                self._connected_task.finished.disconnect(self._on_finished)
            except Exception:
                pass
        self._connected_task = task
        task.progress.connect(self._on_progress)
        task.status_changed.connect(self._on_status)
        task.finished.connect(self._on_finished)

    def _on_download(self) -> None:
        task = self.manager.start_download(
            self.model_id,
            hf_endpoint=self.cfg.model.hf_endpoint,
            asr_device=self.cfg.asr.device,
            asr_compute=self.cfg.asr.compute_type,
        )
        self._attach_task(task)
        self._chip_role = "downloading"
        self.status_chip.setText("Downloading…")
        self.status_chip.setStyleSheet(_chip_stylesheet("downloading"))
        self.refresh_state()

    def _on_pause_resume(self) -> None:
        task = self.manager.get_task(self.model_id)
        if not task:
            return
        fg = "#e2e8f0" if is_dark_theme() else "#1e293b"
        if task.is_paused:
            task.resume()
            self._pause_icon_mode = "pause"
            self.btn_pause.setIcon(make_icon("pause", fg, 15))
            self.btn_pause.setText("Pause")
            self.status_chip.setText("Downloading…")
        else:
            task.pause()
            self._pause_icon_mode = "play"
            self.btn_pause.setIcon(make_icon("play", fg, 15))
            self.btn_pause.setText("Resume")
            self.status_chip.setText("Paused")

    def _on_cancel(self) -> None:
        task = self.manager.get_task(self.model_id)
        if task:
            task.cancel()

    def _on_delete(self) -> None:
        ans = QMessageBox.question(
            self,
            "Delete Model",
            f"Delete {self.info['title']} from disk?",
        )
        if ans == QMessageBox.StandardButton.Yes:
            if self._connected_task is not None:
                try:
                    self._connected_task.progress.disconnect(self._on_progress)
                    self._connected_task.status_changed.disconnect(self._on_status)
                    self._connected_task.finished.disconnect(self._on_finished)
                except Exception:
                    pass
                self._connected_task = None
            self.manager.delete_model(self.model_id, self._custom_dir())
        self.refresh_state()

    def _on_open_folder(self) -> None:
        _open_folder_in_os(self.manager.get_model_dir(self.model_id, self._custom_dir()))

    def _on_progress(self, mid: str, done: int, total: int, pct: float, speed: float, eta: float) -> None:
        if mid != self.model_id:
            return
        self.progress_bar.setValue(int(pct))
        self.status_chip.setText(f"Downloading {int(pct)} %")
        mb_done = done / (1024 * 1024)
        mb_tot = total / (1024 * 1024)
        spd_mb = speed / (1024 * 1024)
        self.detail_label.setText(f"{mb_done:.1f} / {mb_tot:.1f} MB — {spd_mb:.1f} MB/s — ETA {int(eta)} s")

    def _on_status(self, mid: str, text: str) -> None:
        if mid == self.model_id:
            self.detail_label.setText(text)
            self.detail_label.show()

    def _on_finished(self, mid: str, ok: bool, msg: str) -> None:
        if mid != self.model_id:
            return
        self._connected_task = None
        self.refresh_state()
        if ok:
            self.model_installed.emit(self.model_id)
        elif msg != "Cancelled":
            QMessageBox.warning(self, "Model Download", f"Failed: {msg}")


class ModelManagerWidget(QWidget):
    """Embeddable Model Manager widget (used in both dialog and Settings -> Model)."""

    model_ready_for_dub = Signal(str)
    model_dir_changed = Signal(str)

    def __init__(self, manager: ModelManager, cfg: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.manager = manager
        self.cfg = cfg

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self._rows: list[ModelRowWidget] = []
        for mid, info in MODEL_REGISTRY.items():
            row = ModelRowWidget(mid, info, manager, cfg, self)
            row.model_installed.connect(self.model_ready_for_dub.emit)
            self._rows.append(row)
            layout.addWidget(row)

        adv = QHBoxLayout()
        self.btn_existing = QPushButton("Advanced → Use existing model folder…")
        self.btn_existing.clicked.connect(self._choose_existing_folder)
        self.lbl_custom = QLabel(cfg.model.dir or "Using default model directory")
        adv.addWidget(self.btn_existing)
        adv.addWidget(self.lbl_custom, 1)
        layout.addLayout(adv)
        layout.addStretch(1)

    def _choose_existing_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select CTranslate2 Whisper Model Folder")
        if not folder:
            return
        p = Path(folder)
        if not (p / "model.bin").exists():
            QMessageBox.warning(self, "Invalid Model Folder", "Selected folder does not contain model.bin.")
            return
        self.cfg.model.dir = str(p)
        self.lbl_custom.setText(str(p))
        inv = getattr(self.manager, "invalidate_cache", None)
        if callable(inv):
            inv()
        for r in self._rows:
            r.refresh_state()
        self.model_dir_changed.emit(str(p))

    def refresh_for_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.lbl_custom.setText(cfg.model.dir or "Using default model directory")
        for r in self._rows:
            r.cfg = cfg
            r.refresh_state()

    def refresh_theme(self) -> None:
        for r in self._rows:
            r.refresh_theme()


class ModelManagerDialog(QDialog):
    """Standalone Model Manager dialog."""

    enable_dub_requested = Signal()

    def __init__(
        self,
        manager: ModelManager,
        cfg: AppConfig,
        banner_msg: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model Manager")
        self.resize(640, 320)

        layout = QVBoxLayout(self)
        if banner_msg:
            lbl = QLabel(banner_msg)
            lbl.setWordWrap(True)
            if is_dark_theme():
                lbl.setStyleSheet(
                    "background: #1e293b; color: #e2e8f0; border: 1px solid #334155; "
                    "padding: 9px 12px; border-radius: 7px; font-weight: 500;"
                )
            else:
                lbl.setStyleSheet(
                    "background: #fff7ed; color: #9a3412; border: 1px solid #fdba74; "
                    "padding: 9px 12px; border-radius: 7px; font-weight: 500;"
                )
            layout.addWidget(lbl)

        self.widget = ModelManagerWidget(manager, cfg, self)
        self.widget.model_ready_for_dub.connect(self._on_model_ready)
        layout.addWidget(self.widget, 1)

        btn_close = QPushButton(tr("btn.close"))
        btn_close.clicked.connect(self.accept)
        h = QHBoxLayout()
        h.addStretch(1)
        h.addWidget(btn_close)
        layout.addLayout(h)

    def _on_model_ready(self, _model_id: str) -> None:
        ans = QMessageBox.question(self, "Live Dubbing", tr("dub.enable_now"))
        if ans == QMessageBox.StandardButton.Yes:
            self.enable_dub_requested.emit()
            self.accept()
