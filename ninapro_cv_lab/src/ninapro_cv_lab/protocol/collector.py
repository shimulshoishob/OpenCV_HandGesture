"""Guided Ninapro collection protocol: cue, countdown, hold, rest."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..config import Gesture, Profile
from ..core.events import Label


@dataclass
class ProtocolConfig:
    repetitions: int = 6
    cue_s: float = 2.0
    hold_s: float = 5.0
    rest_s: float = 3.0
    countdown_s: float = 3.0
    trim_s: float = 0.4        # hold/rest edges are unlabelled (reaction time)
    shuffle: bool = False


@dataclass
class Step:
    phase: str                 # countdown | cue | hold | rest
    gesture: Gesture
    repetition: int
    duration: float


class GuidedProtocol:
    """Pure timing state machine; call :meth:`at` with elapsed seconds."""

    def __init__(self, profile: Profile, config: ProtocolConfig, seed: int = 0) -> None:
        self.config = config
        targets = [g for g in profile.gestures if g.id != 0]
        rest = profile.gestures[0]
        self.steps: list[Step] = []
        rng = random.Random(seed)
        for rep in range(1, config.repetitions + 1):
            order = list(targets)
            if config.shuffle:
                rng.shuffle(order)
            for gesture in order:
                if not self.steps:
                    self.steps.append(Step("countdown", gesture, rep, config.countdown_s))
                self.steps.append(Step("cue", gesture, rep, config.cue_s))
                self.steps.append(Step("hold", gesture, rep, config.hold_s))
                self.steps.append(Step("rest", rest, rep, config.rest_s))
        self.total_s = sum(s.duration for s in self.steps)

    def at(self, elapsed: float) -> tuple[int, Step, float] | None:
        """Return ``(index, step, seconds_into_step)``, or ``None`` once finished."""
        start = 0.0
        for index, step in enumerate(self.steps):
            if elapsed < start + step.duration:
                return index, step, elapsed - start
            start += step.duration
        return None

    def label_at(self, elapsed: float) -> Label:
        state = self.at(elapsed)
        if state is None:
            return Label()
        _, step, into = state
        labelled = (step.phase in ("hold", "rest")
                    and self.config.trim_s <= into <= step.duration - self.config.trim_s)
        return Label(step.gesture.id if labelled else -1, step.repetition, step.phase)
