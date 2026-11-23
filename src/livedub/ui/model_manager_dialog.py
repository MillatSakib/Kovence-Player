"""Model Manager widget and dialog with download icon, progress, pause/resume, verify, delete."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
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


def _open_folder_in_os(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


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
        self.status_chip = QLabel("Not installed")
        self.status_chip.setStyleSheet("padding: 2px 8px; border-radius: 10px; background: #2b303b;")

        self.btn_download = QPushButton("⬇ Download")
        self.btn_download.setToolTip("Download model")
        self.btn_download.clicked.connect(self._on_download)

        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_pause.clicked.connect(self._on_pause_resume)

        self.btn_cancel = QPushButton("✖ Cancel")
        self.btn_cancel.clicked.connect(self._on_cancel)

        self.btn_delete = QPushButton("🗑 Delete")
        self.btn_delete.clicked.connect(self._on_delete)

        self.btn_open = QPushButton("📂")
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
        self.refresh_state()

    def refresh_state(self) -> None:
        custom = self.cfg.model.dir if self.cfg.model.id == self.model_id else ""
        st = self.manager.get_status(self.model_id, custom)
        if st == "installed":
            self.status_chip.setText("Installed ✓")
            self.status_chip.setStyleSheet("padding: 2px 8px; border-radius: 10px; background: #1b5e3c; color: #fff;")
            self.btn_download.hide()
            self.btn_pause.hide()
            self.btn_cancel.hide()
            self.btn_delete.show()
            self.progress_bar.hide()
            self.detail_label.hide()
        elif st in ("downloading", "paused"):
            self.btn_download.hide()
            self.btn_pause.show()
            self.btn_pause.setText("▶ Resume" if st == "paused" else "⏸ Pause")
            self.btn_cancel.show()
            self.btn_delete.hide()
            self.progress_bar.show()
            self.detail_label.show()
        elif st == "corrupted":
            self.status_chip.setText("Corrupted")
            self.status_chip.setStyleSheet("padding: 2px 8px; border-radius: 10px; background: #7a2222; color: #fff;")
            self.btn_download.setText("⬇ Re-download")
            self.btn_download.show()
            self.btn_pause.hide()
            self.btn_cancel.hide()
            self.btn_delete.show()
            self.progress_bar.hide()
            self.detail_label.hide()
        else:
            self.status_chip.setText("Not installed")
            self.status_chip.setStyleSheet("padding: 2px 8px; border-radius: 10px; background: #2b303b;")
            self.btn_download.setText("⬇ Download")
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
        self.status_chip.setText("Downloading…")
        self.status_chip.setStyleSheet("padding: 2px 8px; border-radius: 10px; background: #2d4a7c; color: #fff;")
        self._connected_task: ModelDownloadTask | None = None
        self.refresh_state()

    def _on_pause_resume(self) -> None:
        task = self.manager.get_task(self.model_id)
        if not task:
            return
        if task.is_paused:
            task.resume()
            self.btn_pause.setText("⏸ Pause")
            self.status_chip.setText("Downloading…")
        else:
            task.pause()
            self.btn_pause.setText("▶ Resume")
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
            self.manager.delete_model(self.model_id, self.cfg.model.dir)
            self._connected_task: ModelDownloadTask | None = None
        self.refresh_state()

    def _on_open_folder(self) -> None:
        _open_folder_in_os(self.manager.get_model_dir(self.model_id, self.cfg.model.dir))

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
        self._connected_task: ModelDownloadTask | None = None
        self.refresh_state()
        if ok:
            self.model_installed.emit(self.model_id)
        elif msg != "Cancelled":
            QMessageBox.warning(self, "Model Download", f"Failed: {msg}")


class ModelManagerWidget(QWidget):
    """Embeddable Model Manager widget (used in both dialog and Settings -> Model)."""

    model_ready_for_dub = Signal(str)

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
        for r in self._rows:
            r.refresh_state()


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
            lbl.setStyleSheet("background: #23304a; padding: 8px; border-radius: 6px;")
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
