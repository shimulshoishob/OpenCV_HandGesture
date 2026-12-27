"""Main workspace: video, prediction card, probabilities, timeline and telemetry."""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QVBoxLayout, QWidget

from ..config import AppConfig, Profile
from ..core.events import ResultPacket
from .theme import BAD, GOOD, MUTED, WARN, class_color
from .widgets import GestureCard, ProbabilityBars, TelemetryHUD, Timeline, VideoView, panel


class LiveTab(QWidget):
    def __init__(self, config: AppConfig, profile: Profile) -> None:
        super().__init__(objectName="page")
        self.config = config
        self.video = VideoView()
        self.card = GestureCard()
        self.bars = ProbabilityBars()
        self.timeline = Timeline()
        self.hud = TelemetryHUD()
        self.raw = QCheckBox("Show raw (unsmoothed) output")

        toggles = QHBoxLayout()
        for text, attr in (("Skeleton", "show_skeleton"), ("Box", "show_bbox"), ("Angles", "show_angles")):
            box = QCheckBox(text)
            box.setChecked(getattr(config.ui, attr))
            setattr(self.video, attr, box.isChecked())
            box.toggled.connect(lambda on, a=attr: (setattr(self.video, a, on), self.video.update()))
            toggles.addWidget(box)
        toggles.addStretch()
        toggles.addWidget(self.raw)

        left = QVBoxLayout()
        left.addWidget(self.video, 1)
        left.addLayout(toggles)
        left.addWidget(self.timeline)
        right = QVBoxLayout()
        right.addWidget(self.card)
        right.addWidget(panel(self.bars))
        right.addStretch()
        right.addWidget(self.hud)
        side = QWidget()
        side.setLayout(right)
        side.setFixedWidth(380)
        layout = QHBoxLayout(self)
        layout.addLayout(left, 1)
        layout.addWidget(side)
        self.set_profile(profile)

    def set_profile(self, profile: Profile) -> None:
        self.profile = profile
        self.bars.set_classes(profile.names, self.config.ui.top_k)
        self.timeline.clear_history()
        self.card.show_state("IDLE", MUTED, "—", "—", 0.0, "rest", class_color(0))

    def show_result(self, result: ResultPacket) -> None:
        self.video.set_frame(result.frame.image, result.hands, result.frame.t_capture_ns)
        raw = self.raw.isChecked()
        index = result.raw_index if raw else result.class_index
        probs = result.probs if raw else result.smoothed
        confidence = float(probs[index]) if probs is not None and index >= 0 else (
            float(probs.max()) if probs is not None else 0.0)
        names = self.profile.names
        label = lambda i: names[i] if 0 <= i < len(names) else "Unknown"
        compare = f"raw: {label(result.raw_index)}  ·  smoothed: {label(result.class_index)}" if result.hands else ""
        if not result.hands:
            self.card.show_state("NO HAND", MUTED, "No hand", "—", 0.0, "rest", class_color(-1))
        elif 0 <= index < len(names):
            gesture = self.profile.gestures[index]
            color = GOOD if confidence >= 0.8 else WARN
            state = "REST" if gesture.id == 0 else "CONFIDENT" if color == GOOD else "TENTATIVE"
            self.card.show_state(state, MUTED if gesture.id == 0 else color, gesture.name, str(gesture.id),
                                 confidence, gesture.key, class_color(index), compare)
        else:
            self.card.show_state("UNCERTAIN", BAD, "Unknown", "—", confidence, "rest", class_color(-1), compare)
        self.bars.set_probs(probs)
        self.timeline.push(result.frame.t_capture_ns / 1e9, index if result.hands else -1, confidence)
