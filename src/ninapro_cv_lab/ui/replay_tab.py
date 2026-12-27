"""Frame-accurate playback with synchronised plots and error inspection."""

from __future__ import annotations

import shutil

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QPushButton, QSlider, QVBoxLayout,
                               QWidget)

from ..config import AppConfig
from ..core.events import Hand
from ..protocol.recorder import export_csv
from ..protocol.replay import Session, list_sessions
from .theme import PANEL
from .widgets import VideoView, muted


class ReplayTab(QWidget):
    def __init__(self, config: AppConfig) -> None:
        super().__init__(objectName="page")
        self.config = config
        self.session: Session | None = None
        self.video = VideoView()
        self.video.placeholder = "Open a session"
        self.picker = QComboBox()
        self.picker.activated.connect(lambda _: self.load())
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        self.info = muted("")
        self.play = QPushButton("Play", checkable=True)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance)
        self.play.toggled.connect(self._toggle)
        self.landmark = QComboBox()
        self.landmark.addItems([f"landmark {i}" for i in range(21)])
        self.landmark.setCurrentIndex(8)
        self.landmark.currentIndexChanged.connect(lambda _: self._plot())

        top = QHBoxLayout()
        top.addWidget(self.picker, 1)
        for text, slot in (("Refresh", self.refresh), ("Export CSV…", self.export)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            top.addWidget(button)
        controls = QHBoxLayout()
        controls.addWidget(self.play)
        for text, slot in (("◀ Frame", lambda: self._step(-1)), ("Frame ▶", lambda: self._step(1)),
                           ("Next error", self.next_error)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            controls.addWidget(button)
        controls.addWidget(self.landmark)
        controls.addWidget(self.slider, 1)

        self.traj = pg.PlotWidget(background=PANEL, title="Landmark position (normalised)")
        self.pred = pg.PlotWidget(background=PANEL, title="Ninapro ID: truth (green) vs prediction (blue)")
        self.pred.setXLink(self.traj)
        self.cursors = []
        plots = QVBoxLayout()
        plots.addWidget(self.traj)
        plots.addWidget(self.pred)
        middle = QHBoxLayout()
        middle.addWidget(self.video, 1)
        middle.addLayout(plots, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(middle, 1)
        layout.addLayout(controls)
        layout.addWidget(self.info)
        self.refresh()

    def refresh(self) -> None:
        self.picker.clear()
        for folder in list_sessions(self.config.paths.resolve("sessions")):
            self.picker.addItem(f"{folder.parent.name} / {folder.name}", str(folder))
        self.picker.setCurrentIndex(-1)

    def load(self) -> None:
        if self.session:
            self.session.close()
        try:
            self.session = Session(self.picker.currentData())
        except Exception as error:
            self.session = None
            self.info.setText(f"Cannot open session: {error}")
            return
        self.slider.setRange(0, max(len(self.session) - 1, 0))
        self.slider.setValue(0)
        self._plot()
        self.show_frame(0)

    def _plot(self) -> None:
        self.traj.clear()
        self.pred.clear()
        self.cursors = []
        if not self.session or not len(self.session):
            return
        rows = [self.session.results.get(f["frame_id"]) for f in self.session.frames]
        index = self.landmark.currentIndex()
        values = np.full((len(rows), 2), np.nan)
        predicted = np.full(len(rows), np.nan)
        for i, row in enumerate(rows):
            if row:
                predicted[i] = row["pred_id"]
                if row["norm"]:
                    values[i] = row["norm"][index * 3: index * 3 + 2]
        truth = np.array([f["label_id"] for f in self.session.frames], float)
        truth[truth < 0] = np.nan          # transitions are unlabelled
        x = np.arange(len(rows))
        for column, color in ((0, "#4cc2ff"), (1, "#f5b83d")):
            self.traj.plot(x, values[:, column], pen=color, connect="finite")
        self.pred.plot(x, truth, pen=pg.mkPen("#3ecf8e", width=2), connect="finite")
        self.pred.plot(x, predicted, pen="#4cc2ff", connect="finite")
        for plot in (self.traj, self.pred):
            line = pg.InfiniteLine(self.slider.value(), pen="#f2606a")
            plot.addItem(line)
            self.cursors.append(line)

    def show_frame(self, i: int) -> None:
        if not self.session or not len(self.session):
            return
        image, info, row = self.session.frame(i)
        hands = []
        if row and row["img"]:
            hands = [Hand(np.asarray(row["img"]).reshape(21, 3), np.asarray(row["world"]).reshape(21, 3),
                          row["handedness"], row["chirality"], row["score"])]
        if image is None:
            image = np.zeros((480, 640, 3), np.uint8)
        self.video.set_frame(image, hands)
        for line in self.cursors:
            line.setValue(i)
        t = (info["t_capture_ns"] - self.session.frames[0]["t_capture_ns"]) / 1e9
        text = (f"frame {i + 1}/{len(self.session)}  ·  t={t:.3f}s  ·  truth {info['label_id']}  ·  "
                f"rep {info['repetition']}  ·  {info['phase'] or '-'}")
        text += (f"  ·  predicted {row['pred_id']} ({row['confidence']:.0%})  ·  landmark "
                 f"{row['landmark_ms']:.1f} ms" if row else "  ·  not processed (dropped as stale)")
        self.info.setText(text)

    def _toggle(self, on: bool) -> None:
        self.play.setText("Pause" if on else "Play")
        if on and self.session:
            fps = self.session.manifest.get("recorded_fps") or 30
            self.timer.start(int(1000 / max(fps, 1)))
        else:
            self.timer.stop()

    def _step(self, delta: int) -> None:
        self.slider.setValue(self.slider.value() + delta)

    def _advance(self) -> None:
        if self.slider.value() >= self.slider.maximum():
            self.play.setChecked(False)
        else:
            self._step(1)

    def next_error(self) -> None:
        if self.session:
            later = [i for i in self.session.errors() if i > self.slider.value()]
            if later:
                self.slider.setValue(later[0])
            else:
                self.info.setText("No further labelled errors.")

    def export(self) -> None:
        if not self.session:
            return
        target = QFileDialog.getExistingDirectory(self, "Export to")
        if target:
            from pathlib import Path
            base = Path(target) / f"{self.session.folder.parent.name}_{self.session.folder.name}"
            base.mkdir(exist_ok=True)
            for name in ("frames", "landmarks"):
                export_csv(self.session.folder / f"{name}.parquet", base / f"{name}.csv")
            shutil.copy(self.session.folder / "manifest.json", base / "manifest.json")
            self.info.setText(f"Exported to {base}")
