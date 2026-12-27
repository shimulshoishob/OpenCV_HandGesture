"""Latency profiler across input resolutions and execution providers."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QLineEdit, QPlainTextEdit, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from ..config import AppConfig
from ..evaluation.benchmark import RESOLUTIONS
from .job import Job
from .widgets import muted


class BenchTab(QWidget):
    def __init__(self, config: AppConfig, get_profile, get_model) -> None:
        super().__init__(objectName="page")
        self.config, self.get_profile, self.get_model = config, get_profile, get_model
        self.result = ""
        self.boxes = [QCheckBox(f"{w}x{h}", checked=True) for w, h in RESOLUTIONS]
        self.runs = QSpinBox(minimum=10, maximum=5000, value=100)
        self.image = QLineEdit()
        self.image.setPlaceholderText("Optional hand photo (without one, only hand search is timed)")
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self.image.setText(
            QFileDialog.getOpenFileName(self, "Hand photo", "", "Images (*.png *.jpg *.jpeg)")[0]))
        self.button = QPushButton("Run benchmark")
        self.button.clicked.connect(self.run)
        folder = QPushButton("Open results")
        folder.clicked.connect(lambda: self.result and QDesktopServices.openUrl(QUrl.fromLocalFile(self.result)))
        self.log = QPlainTextEdit(readOnly=True)
        self.job = Job(self)
        self.job.line.connect(self.log.appendPlainText)
        self.job.done.connect(self._done)

        row = QHBoxLayout()
        for box in self.boxes:
            row.addWidget(box)
        row.addWidget(muted("runs"))
        row.addWidget(self.runs)
        row.addStretch()
        row.addWidget(self.button)
        row.addWidget(folder)
        path = QHBoxLayout()
        path.addWidget(self.image, 1)
        path.addWidget(browse)
        layout = QVBoxLayout(self)
        layout.addWidget(muted("Times the landmark and classifier stages with the current profile and model. "
                               "Stop the live view first for clean numbers."))
        layout.addLayout(row)
        layout.addLayout(path)
        layout.addWidget(self.log, 1)

    def run(self) -> None:
        if self.job.running:
            return
        resolutions = [r for r, box in zip(RESOLUTIONS, self.boxes) if box.isChecked()]
        if not resolutions:
            return
        self.log.clear()
        self.button.setEnabled(False)
        self.job.start("bench", {"config": self.config.model_dump(), "profile": self.get_profile(), "model": self.get_model(),
                                 "image": self.image.text() or None, "runs": self.runs.value(),
                                 "resolutions": resolutions, "name": time.strftime("%Y%m%d_%H%M%S")})

    def _done(self, result: str) -> None:
        self.button.setEnabled(True)
        self.result = result
