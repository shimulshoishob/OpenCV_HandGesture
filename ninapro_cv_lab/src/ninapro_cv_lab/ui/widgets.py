"""Custom widgets: video view, gesture card, probability bars, timeline and HUD."""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from ..core.clock import now_ns
from ..core.events import Hand
from ..vision.features import CHAINS, CONNECTIONS, canonical, joint_angles
from ..vision.synthetic import POSES, make_hand
from .theme import BAD, GOOD, MUTED, PANEL, TEXT, WARN, class_color


def panel(*widgets: QWidget, spacing: int = 8) -> QFrame:
    frame = QFrame(objectName="panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(spacing)
    for widget in widgets:
        layout.addWidget(widget)
    return frame


def muted(text: str) -> QLabel:
    label = QLabel(text, objectName="muted")
    label.setWordWrap(True)
    return label


class VideoView(QWidget):
    """Letterboxed BGR video with hand overlays; no colour conversion or re-encoding."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(360, 270)
        self.show_skeleton = self.show_bbox = True
        self.show_angles = False
        self.placeholder = "Press Start"
        self.on_painted: Callable[[float, int], None] | None = None
        self._image: np.ndarray | None = None
        self._hands: list[Hand] = []
        self._capture_ns = 0
        self._banner = ("", "")

    def set_frame(self, image: np.ndarray | None, hands: list[Hand] = (), capture_ns: int = 0) -> None:
        if image is not None and not image.flags.c_contiguous:
            image = np.ascontiguousarray(image)
        self._image, self._hands, self._capture_ns = image, list(hands), capture_ns
        self.update()

    def set_banner(self, title: str = "", subtitle: str = "") -> None:
        self._banner = (title, subtitle)
        self.update()

    def paintEvent(self, _event) -> None:
        start = now_ns()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#07090c"))
        if self._image is None:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
        else:
            h, w = self._image.shape[:2]
            scale = min(self.width() / w, self.height() / h)
            area = QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale)
            p.drawImage(area, QImage(self._image.data, w, h, self._image.strides[0], QImage.Format_BGR888))
            p.setRenderHint(QPainter.Antialiasing)
            for hand in self._hands:
                self._draw_hand(p, hand, area)
        if self._banner[0]:
            box = QRectF(0, self.height() - 92, self.width(), 92)
            p.fillRect(box, QColor(10, 12, 16, 205))
            p.setPen(QColor(TEXT))
            p.setFont(QFont(p.font().family(), 24, QFont.Bold))
            p.drawText(box.adjusted(0, 8, 0, -30), Qt.AlignCenter, self._banner[0])
            p.setFont(QFont(p.font().family(), 13))
            p.setPen(QColor(MUTED))
            p.drawText(box.adjusted(0, 56, 0, -6), Qt.AlignCenter, self._banner[1])
        p.end()
        if self.on_painted and self._capture_ns:
            done = now_ns()
            self.on_painted((done - start) / 1e6, done - self._capture_ns)
            self._capture_ns = 0        # count each frame once

    def _draw_hand(self, p: QPainter, hand: Hand, area: QRectF) -> None:
        pts = [QPointF(area.x() + x * area.width(), area.y() + y * area.height()) for x, y in hand.image[:, :2]]
        accent = QColor("#4cc2ff" if hand.handedness == "Right" else "#c792ff")
        if self.show_skeleton:
            p.setPen(QPen(accent, 2.5))
            for a, b in CONNECTIONS:
                p.drawLine(pts[a], pts[b])
            p.setPen(QPen(QColor("#0f1216"), 1))
            p.setBrush(QColor(TEXT))
            for i, point in enumerate(pts):
                p.drawEllipse(point, 4.5 if i % 4 == 0 else 3.5, 4.5 if i % 4 == 0 else 3.5)
        xs, ys = [q.x() for q in pts], [q.y() for q in pts]
        box = QRectF(min(xs) - 12, min(ys) - 12, max(xs) - min(xs) + 24, max(ys) - min(ys) + 24)
        p.setBrush(Qt.NoBrush)
        if self.show_bbox:
            p.setPen(QPen(accent, 1, Qt.DashLine))
            p.drawRoundedRect(box, 8, 8)
            badge = QRectF(box.x(), box.y() - 22, 96, 20)
            p.fillRect(badge, accent)
            p.setPen(QColor("#06121a"))
            p.drawText(badge, Qt.AlignCenter, f"{hand.handedness} {hand.score:.0%}")
        if self.show_angles:
            angles = np.degrees(joint_angles(canonical(hand.world))).reshape(5, 3)
            for finger, chain in enumerate(CHAINS):
                centre, prev, nxt = pts[chain[2]], pts[chain[1]], pts[chain[3]]
                a0 = np.degrees(np.arctan2(-(prev.y() - centre.y()), prev.x() - centre.x()))
                a1 = np.degrees(np.arctan2(-(nxt.y() - centre.y()), nxt.x() - centre.x()))
                span = (a1 - a0 + 180) % 360 - 180
                p.setPen(QPen(QColor(WARN), 1.5))
                p.drawArc(QRectF(centre.x() - 11, centre.y() - 11, 22, 22), int(a0 * 16), int(span * 16))
                p.drawText(centre + QPointF(12, -4), f"{angles[finger, 1]:.0f}°")


class Silhouette(QWidget):
    """Reference drawing of a gesture, rendered from the parametric hand model."""

    def __init__(self, size: int = 110) -> None:
        super().__init__()
        self.setMinimumSize(size, size)
        self.key = "rest"
        self.color = class_color(0)

    def set_gesture(self, key: str, color: QColor) -> None:
        if (key, color) != (self.key, self.color):
            self.key, self.color = key, color
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pose = POSES.get(self.key)
        if pose is None:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, "no reference\ndrawing")
            return
        pts = make_hand(pose)[:, :2]
        lo, hi = pts.min(0), pts.max(0)
        scale = 0.82 * min(self.width(), self.height()) / float(max(hi - lo))
        offset = np.array([self.width(), self.height()]) / 2 - (lo + hi) / 2 * scale
        q = [QPointF(*(pt * scale + offset)) for pt in pts]
        p.setPen(QPen(self.color, max(5.0, scale * 0.012), Qt.SolidLine, Qt.RoundCap))
        for a, b in CONNECTIONS:
            p.drawLine(q[a], q[b])


class GestureCard(QFrame):
    def __init__(self) -> None:
        super().__init__(objectName="panel")
        grid = QGridLayout(self)
        self.state = QLabel("IDLE")
        self.name = QLabel("—", objectName="title")
        self.name.setWordWrap(True)
        self.ident = muted("Ninapro ID —")
        self.compare = muted("")
        self.bar = QProgressBar(maximum=1000, textVisible=False)
        self.icon = Silhouette()
        grid.addWidget(self.state, 0, 0)
        grid.addWidget(self.name, 1, 0)
        grid.addWidget(self.ident, 2, 0)
        grid.addWidget(self.icon, 0, 1, 3, 1)
        grid.addWidget(self.bar, 3, 0, 1, 2)
        grid.addWidget(self.compare, 4, 0, 1, 2)
        grid.setColumnStretch(0, 1)

    def show_state(self, state: str, color: str, name: str, ident: str, confidence: float,
                   key: str, tint: QColor, compare: str = "") -> None:
        self.state.setText(f"● {state}")
        self.state.setStyleSheet(f"color: {color}; font-weight: 600;")
        self.name.setText(name)
        self.ident.setText(f"Ninapro ID {ident}  ·  confidence {confidence:.0%}")
        self.bar.setValue(int(confidence * 1000))
        self.icon.set_gesture(key, tint)
        self.compare.setText(compare)


class ProbabilityBars(QWidget):
    """Top-K class probabilities with light display-side easing."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []
        self.values = np.zeros(0)
        self.top_k = 5
        self.setMinimumHeight(140)

    def set_classes(self, names: list[str], top_k: int) -> None:
        self.names, self.top_k = names, top_k
        self.values = np.zeros(len(names))
        self.setMinimumHeight(min(top_k, len(names)) * 28)
        self.update()

    def set_probs(self, probs: np.ndarray | None) -> None:
        target = np.zeros(len(self.names)) if probs is None else probs
        if target.shape == self.values.shape:
            self.values = 0.4 * self.values + 0.6 * target
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for row, index in enumerate(np.argsort(-self.values, kind="stable")[:self.top_k]):
            y = row * 28
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(0, y, self.width() - 48, 16), Qt.AlignLeft, self.names[index])
            p.drawText(QRectF(0, y, self.width(), 16), Qt.AlignRight, f"{self.values[index]:.0%}")
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#252c36"))
            p.drawRoundedRect(QRectF(0, y + 17, self.width(), 6), 3, 3)
            p.setBrush(class_color(int(index)))
            p.drawRoundedRect(QRectF(0, y + 17, max(0.0, self.width() * self.values[index]), 6), 3, 3)


class Timeline(pg.PlotWidget):
    """Last ten seconds of predicted class (colour) and confidence (height)."""

    SPAN = 10.0

    def __init__(self) -> None:
        super().__init__(background=PANEL)
        self.setFixedHeight(110)
        self.setMouseEnabled(False, False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.setXRange(-self.SPAN, 0, padding=0)
        self.setYRange(0, 1, padding=0)
        self.getAxis("left").setWidth(30)
        self.setLabel("bottom", "seconds")
        self._points: deque[tuple[float, int, float]] = deque(maxlen=1200)
        self._bars = pg.BarGraphItem(x0=[], x1=[], y0=0, height=[])
        self.addItem(self._bars)

    def clear_history(self) -> None:
        self._points.clear()

    def push(self, t: float, index: int, confidence: float) -> None:
        self._points.append((t, index, confidence if index >= 0 else 0.08))
        while self._points and t - self._points[0][0] > self.SPAN:
            self._points.popleft()

    def refresh(self) -> None:
        if not self._points:
            self._bars.setOpts(x0=[], x1=[], height=[], brushes=[])
            return
        times = np.array([q[0] for q in self._points])
        x0 = times - now_ns() / 1e9
        x1 = np.append(np.minimum(x0[1:], x0[:-1] + 0.25), x0[-1] + 0.05)
        self._bars.setOpts(x0=x0, x1=x1, y0=0, height=[q[2] for q in self._points],
                           brushes=[class_color(q[1]) for q in self._points], pen=pg.mkPen(None))


class TelemetryHUD(QFrame):
    FIELDS = (("fps", "Camera FPS"), ("capture", "Capture ms"), ("decode", "Decode ms"),
              ("landmark", "Landmark ms"), ("inference", "Inference ms"), ("render", "Render ms"),
              ("p50", "E2E p50 ms"), ("p95", "E2E p95 ms"), ("p99", "E2E p99 ms"), ("dropped", "Dropped"))

    def __init__(self) -> None:
        super().__init__(objectName="panel")
        grid = QGridLayout(self)
        grid.setContentsMargins(12, 8, 12, 8)
        self.values: dict[str, QLabel] = {}
        for i, (key, title) in enumerate(self.FIELDS):
            row, col = divmod(i, 5)
            grid.addWidget(muted(title), row * 2, col)
            label = QLabel("—")
            label.setStyleSheet("font-weight: 600;")
            self.values[key] = label
            grid.addWidget(label, row * 2 + 1, col)

    def update_values(self, stats: dict, health: dict, dropped: int) -> None:
        self.values["fps"].setText(f"{health['fps']:.1f}")
        self.values["decode"].setText(f"{health['decode_ms']:.1f}")
        self.values["dropped"].setText(str(dropped))
        for key in ("capture", "landmark", "inference", "render"):
            self.values[key].setText(f"{stats[key]['p50']:.1f}" if key in stats else "—")
        e2e = stats.get("e2e")
        for key in ("p50", "p95", "p99"):
            self.values[key].setText(f"{e2e[key]:.1f}" if e2e else "—")
        if e2e:
            color = GOOD if e2e["p95"] < 60 else WARN if e2e["p95"] < 120 else BAD
            self.values["p95"].setStyleSheet(f"font-weight: 600; color: {color};")
