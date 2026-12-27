"""Guided Ninapro data collection."""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..config import Profile
from ..core.clock import now_ns
from ..core.events import ResultPacket
from ..protocol.collector import GuidedProtocol, ProtocolConfig
from .theme import BAD, GOOD, WARN, class_color
from .widgets import Silhouette, VideoView, muted, panel

PHASES = {"countdown": "GET READY", "cue": "NEXT", "hold": "HOLD", "rest": "REST"}


class CollectTab(QWidget):
    start_requested = Signal()
    stop_requested = Signal()

    def __init__(self, profile: Profile) -> None:
        super().__init__(objectName="page")
        self.profile = profile
        self.protocol: GuidedProtocol | None = None
        self.t0 = 0
        self._quality: deque[bool] = deque(maxlen=60)

        self.subject = QLineEdit("S01")
        self.handedness = QComboBox()
        self.handedness.addItems(["right", "left"])
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("lighting, distance, mounting…")
        self.spins = {}
        form = QFormLayout()
        form.addRow("Subject ID", self.subject)
        form.addRow("Dominant hand", self.handedness)
        form.addRow("Notes", self.notes)
        defaults = ProtocolConfig()
        for key, title in (("repetitions", "Repetitions"), ("hold_s", "Hold (s)"), ("rest_s", "Rest (s)"),
                           ("cue_s", "Cue (s)"), ("countdown_s", "Countdown (s)"), ("trim_s", "Edge trim (s)")):
            value = getattr(defaults, key)
            spin = QSpinBox(minimum=1, maximum=50) if key == "repetitions" else QDoubleSpinBox(
                minimum=0, maximum=60, singleStep=0.1)
            spin.setValue(value)
            self.spins[key] = spin
            form.addRow(title, spin)
        self.shuffle = QCheckBox("Shuffle gesture order")
        form.addRow(self.shuffle)
        self.button = QPushButton("Start protocol")
        self.button.clicked.connect(lambda: (self.stop_requested if self.protocol else self.start_requested).emit())
        form.addRow(self.button)
        settings = panel()
        settings.layout().addLayout(form)
        settings.setFixedWidth(300)

        self.video = VideoView()
        self.phase = QLabel("READY", objectName="huge", alignment=Qt.AlignCenter)
        self.gesture = QLabel("Choose settings and start", objectName="title", alignment=Qt.AlignCenter)
        self.gesture.setWordWrap(True)
        self.icon = Silhouette(200)
        self.step_bar = QProgressBar(maximum=1000, textVisible=False)
        self.counter = muted("")
        self.total_bar = QProgressBar(maximum=1000, textVisible=False)
        self.quality = QLabel("Hand visibility —")
        cue = panel(self.phase, self.gesture, self.icon, self.step_bar, self.counter, self.total_bar, self.quality)
        cue.setFixedWidth(340)
        layout = QHBoxLayout(self)
        layout.addWidget(settings)
        layout.addWidget(self.video, 1)
        layout.addWidget(cue)

    def set_profile(self, profile: Profile) -> None:
        self.profile = profile

    def config(self) -> ProtocolConfig:
        values = {k: (int(s.value()) if k == "repetitions" else float(s.value())) for k, s in self.spins.items()}
        return ProtocolConfig(shuffle=self.shuffle.isChecked(), **values)

    def begin(self) -> GuidedProtocol:
        self.protocol = GuidedProtocol(self.profile, self.config())
        self.t0 = now_ns()
        self.button.setText("Stop protocol")
        return self.protocol

    def finish(self, message: str) -> None:
        self.protocol = None
        self.button.setText("Start protocol")
        self.phase.setText("DONE")
        self.gesture.setText(message)
        self.video.set_banner()
        self.step_bar.setValue(0)

    def show_result(self, result: ResultPacket) -> None:
        self.video.set_frame(result.frame.image, result.hands)
        self._quality.append(bool(result.hands) and result.hands[0].score >= 0.6)
        ratio = sum(self._quality) / len(self._quality)
        color, word = (GOOD, "good") if ratio > 0.95 else (WARN, "intermittent") if ratio > 0.7 else (BAD, "hand lost")
        self.quality.setText(f"● Hand visibility {ratio:.0%} ({word})")
        self.quality.setStyleSheet(f"color: {color};")

    def tick(self) -> None:
        """Advance the on-screen cue; emits ``stop_requested`` when complete."""
        if self.protocol is None:
            return
        elapsed = (now_ns() - self.t0) / 1e9
        state = self.protocol.at(elapsed)
        if state is None:
            self.stop_requested.emit()
            return
        _, step, into = state
        remaining = step.duration - into
        index = self.profile.index_of_key(step.gesture.key) or 0
        self.phase.setText(PHASES[step.phase])
        self.gesture.setText(step.gesture.name)
        self.icon.set_gesture(step.gesture.key, class_color(index))
        self.step_bar.setValue(int(1000 * into / step.duration))
        self.counter.setText(f"Repetition {step.repetition}/{self.protocol.config.repetitions}  ·  "
                             f"{remaining:.1f} s")
        self.total_bar.setValue(int(1000 * elapsed / self.protocol.total_s))
        self.video.set_banner(f"{PHASES[step.phase]} · {step.gesture.name}", f"{remaining:.1f} s")
