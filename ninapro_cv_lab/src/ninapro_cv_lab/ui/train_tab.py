"""Split, train, export, and compare models."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..config import AppConfig, Profile
from ..evaluation.splits import SPLIT_KINDS
from ..evaluation.trainer import MODEL_KINDS, compare_models
from ..protocol.replay import list_sessions
from .job import Job
from .widgets import muted, panel


def fill_table(table: QTableWidget, rows: list[dict]) -> None:
    columns = list(rows[0]) if rows else []
    table.setColumnCount(len(columns))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels(columns)
    for r, row in enumerate(rows):
        for c, key in enumerate(columns):
            value = row[key]
            table.setItem(r, c, QTableWidgetItem(f"{value:.3f}" if isinstance(value, float) else str(value)))
    table.resizeColumnsToContents()


class TrainTab(QWidget):
    model_ready = Signal(str)

    def __init__(self, config: AppConfig, profile: Profile) -> None:
        super().__init__(objectName="page")
        self.config, self.profile = config, profile
        self.sessions = QListWidget()
        self.kind = QComboBox()
        self.kind.addItems(MODEL_KINDS)
        self.split = QComboBox()
        self.split.addItems(SPLIT_KINDS)
        self.test_reps = QLineEdit("2,5")
        self.window_size = QSpinBox(minimum=2, maximum=64, value=8)
        self.epochs = QSpinBox(minimum=1, maximum=500, value=30)
        self.align = QCheckBox("Align to palm frame", checked=True)
        self.orientation = QCheckBox("Keep palm orientation (wrist moves)", checked=True)
        self.temporal = QCheckBox("Velocity / acceleration features")
        self.pretrained = QCheckBox("ImageNet weights (downloads)")
        self.button = QPushButton("Train && export")
        self.button.clicked.connect(self.train)
        self.job = Job(self)
        self.job.line.connect(lambda t: self.log.appendPlainText(t))
        self.job.done.connect(self._done)

        refresh = QPushButton("Refresh sessions")
        refresh.clicked.connect(self.refresh)
        form = QFormLayout()
        form.addRow("Model", self.kind)
        form.addRow("Split", self.split)
        form.addRow("Test reps", self.test_reps)
        form.addRow("Window (CNN/TCN)", self.window_size)
        form.addRow("Epochs (torch)", self.epochs)
        for box in (self.align, self.orientation, self.temporal, self.pretrained):
            form.addRow(box)
        form.addRow(self.button)
        left = panel(muted("Sessions"), self.sessions, refresh)
        left.layout().addLayout(form)
        left.setFixedWidth(320)

        self.log = QPlainTextEdit(readOnly=True)
        self.per_class = QTableWidget()
        self.confusion = QLabel("Train a model to see its confusion matrix.", alignment=Qt.AlignCenter)
        self.comparison = QTableWidget()
        figures = QPushButton("Open figures && CSV folder")
        figures.clicked.connect(self._open)
        self.views = QTabWidget()
        for widget, title in ((self.log, "Log"), (self.confusion, "Confusion matrix"),
                              (self.per_class, "Per class"), (self.comparison, "Model comparison")):
            self.views.addTab(widget, title)
        right = QVBoxLayout()
        right.addWidget(self.views, 1)
        right.addWidget(figures)
        layout = QHBoxLayout(self)
        layout.addWidget(left)
        layout.addLayout(right, 1)
        self.last: Path | None = None
        self.refresh()

    def set_profile(self, profile: Profile) -> None:
        self.profile = profile

    def refresh(self) -> None:
        root = self.config.paths.resolve("sessions")
        self.sessions.clear()
        for folder in list_sessions(root):
            item = QListWidgetItem(f"{folder.parent.name} / {folder.name}")
            item.setData(Qt.UserRole, str(folder))
            item.setCheckState(Qt.Checked)
            self.sessions.addItem(item)
        fill_table(self.comparison, compare_models(self.config.paths.resolve("models")))

    def train(self) -> None:
        if self.job.running:
            return
        items = [self.sessions.item(i) for i in range(self.sessions.count())]
        chosen = [i.data(Qt.UserRole) for i in items if i.checkState() == Qt.Checked]
        if not chosen:
            self.log.appendPlainText("No sessions selected. Record one in the Collect tab first.")
            return
        try:
            reps = [int(x) for x in self.test_reps.text().split(",") if x.strip()]
        except ValueError:
            self.log.appendPlainText("Test reps must be comma-separated integers.")
            return
        self.log.clear()
        self.views.setCurrentIndex(0)
        self.button.setEnabled(False)
        self.job.start("train", {"config": self.config.model_dump(), "profile": self.profile.key, "sessions": chosen, "options": {
            "kind": self.kind.currentText(), "split": self.split.currentText(), "test_reps": reps,
            "window": self.window_size.value(), "epochs": self.epochs.value(),
            "pretrained": self.pretrained.isChecked(),
            "features": {"align_orientation": self.align.isChecked(),
                         "use_orientation": self.orientation.isChecked(),
                         "use_temporal": self.temporal.isChecked()}}})

    def _done(self, result: str) -> None:
        self.button.setEnabled(True)
        if not result:
            return
        self.last = Path(result)
        data = json.loads((self.last / "metrics.json").read_text())
        fill_table(self.per_class, data["per_class"])
        fill_table(self.comparison, compare_models(self.config.paths.resolve("models")))
        pixmap = QPixmap(str(self.last / "figures" / "confusion_matrix.png"))
        self.confusion.setPixmap(pixmap.scaled(self.views.width() - 20, self.views.height() - 50,
                                               Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.views.setCurrentIndex(1)
        self.model_ready.emit(self.last.name)

    def _open(self) -> None:
        folder = self.last or self.config.paths.resolve("models")
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
