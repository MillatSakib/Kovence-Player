"""Semi-transparent loading overlay bar shown over the bottom/control area during dub startup/buffering."""

from __future__ import annotations

import time
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from ..i18n import tr


class LoadingOverlay(QWidget):
    """Non-intrusive bottom bar showing dubbing preparation stage, elapsed seconds, and 'Play without dub'."""

    play_without_dub_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "LoadingOverlay { background-color: rgba(18, 22, 30, 215); "
            "border: 1px solid rgba(90, 130, 220, 140); border-radius: 8px; }"
            "QLabel { color: #eef2ff; font-size: 13px; background: transparent; }"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(12)

        self._stage_key = "dub.stage.model"
        self._label = QLabel(tr(self._stage_key))
        self._elapsed_label = QLabel("0 s")
        self._btn_skip = QPushButton(tr("dub.play_without"))
        self._btn_skip.clicked.connect(self.play_without_dub_clicked.emit)

        layout.addWidget(self._label, 1)
        layout.addWidget(self._elapsed_label)
        layout.addWidget(self._btn_skip)

        self._start_t = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._update_elapsed)
        self.hide()

    def show_stage(self, stage_key: str) -> None:
        self._stage_key = stage_key
        if not self.isVisible():
            self._start_t = time.monotonic()
            self._timer.start()
            self.show()
        self._label.setText(tr(stage_key) if stage_key.startswith("dub.") else stage_key)
        self._btn_skip.setText(tr("dub.play_without"))
        self._update_elapsed()

    def hide_overlay(self) -> None:
        self._timer.stop()
        self.hide()

    def _update_elapsed(self) -> None:
        sec = int(time.monotonic() - self._start_t)
        self._elapsed_label.setText(f"{sec} s")
