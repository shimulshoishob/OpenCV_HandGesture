"""Main window: controls bar, tabs and the glue between UI and pipeline."""

from __future__ import annotations

import json
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QMainWindow, QMessageBox,
                               QPushButton, QTabWidget, QVBoxLayout, QWidget)

from ..capture import adb
from ..capture.devices import list_cameras
from ..capture.manager import CameraManager
from ..capture.sources import SourceSpec
from ..capture.web_server import PhoneServer
from ..config import AppConfig, ProfileLibrary
from ..core.clock import now_ns
from ..core.pipeline import Pipeline
from ..models.classifiers import list_bundles
from ..protocol.recorder import SessionRecorder, file_sha256
from ..streaming.publishers import PublisherHub
from .bench_tab import BenchTab
from .collect_tab import CollectTab
from .dialogs import PhoneDialog, ProfileDialog, StreamDialog
from .live_tab import LiveTab
from .replay_tab import ReplayTab
from .settings_tab import SettingsTab
from .theme import stylesheet
from .train_tab import TrainTab
from .widgets import muted

RESOLUTIONS = ("640x480@30", "320x240@30", "1280x720@30", "1280x720@60", "640x480@60")
CONTINUITY_TIP = ("iPhone over USB or Continuity Camera: unlock the phone, keep it near the Mac, then press "
                  "Refresh. Camo, EpocCam and DroidCam virtual cameras also appear in this list.")


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.library = ProfileLibrary()
        if config.profile not in self.library.keys():
            config.profile = "quick"
        profile = self.library.get(config.profile)
        self.phone = PhoneServer(config.server_port, config.server_https)
        self.camera = CameraManager(self.phone)
        self.pipeline = Pipeline(config, profile, self.camera)
        self.frozen = False
        self.setWindowTitle("Ninapro CV Lab")
        self.resize(1360, 860)

        self.live = LiveTab(config, profile)
        self.live.video.on_painted = self._painted
        self.collect = CollectTab(profile)
        self.train = TrainTab(config, profile)
        self.replay = ReplayTab(config)
        self.bench = BenchTab(config, lambda: self.pipeline.profile.key, lambda: self.config.model)
        self.settings = SettingsTab(config)
        self.tabs = QTabWidget()
        for widget, title in ((self.live, "Live"), (self.collect, "Collect"), (self.train, "Train && Eval"),
                              (self.replay, "Replay && Sync"), (self.bench, "Benchmarks"),
                              (self.settings, "Settings")):
            self.tabs.addTab(widget, title)

        central = QWidget(objectName="page")
        layout = QVBoxLayout(central)
        layout.addLayout(self._camera_bar())
        layout.addLayout(self._session_bar())
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self.health = muted("")
        self.statusBar().addWidget(self.health, 1)

        self.collect.start_requested.connect(self.start_protocol)
        self.collect.stop_requested.connect(self.stop_protocol)
        self.train.model_ready.connect(lambda _: self.refresh_models())
        self.settings.applied.connect(self.apply_settings)
        self.tabs.currentChanged.connect(self._tab_changed)

        self.refresh_cameras()
        self.refresh_models()
        self.apply_settings()
        for interval, slot in ((8, self._poll), (50, self.collect.tick), (400, self._telemetry)):
            timer = QTimer(self)
            timer.timeout.connect(slot)
            timer.start(interval)

    # ---------- controls ----------
    def _button(self, text: str, slot, **kwargs) -> QPushButton:
        button = QPushButton(text, **kwargs)
        (button.toggled if kwargs.get("checkable") else button.clicked).connect(slot)
        return button

    def _camera_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.start_button = self._button("Start", self.toggle_start, checkable=True)
        self.source = QComboBox()
        self.source.setMinimumWidth(240)
        self.source.setToolTip(CONTINUITY_TIP)
        self.source.activated.connect(lambda _: self.select_source())
        self.resolution = QComboBox()
        self.resolution.addItems(RESOLUTIONS)
        self.resolution.activated.connect(lambda _: self.select_source())
        self.mirror = QCheckBox("Mirror", checked=True)
        self.flip = QCheckBox("Flip V")
        self.rotation = QComboBox()
        self.rotation.addItems(["0°", "90°", "180°", "270°"])
        for signal in (self.mirror.toggled, self.flip.toggled, self.rotation.currentIndexChanged):
            signal.connect(lambda _: self._transforms())
        row.addWidget(self.start_button)
        row.addWidget(muted("Camera"))
        row.addWidget(self.source)
        row.addWidget(self._button("Refresh", self.refresh_cameras))
        row.addWidget(self._button("Phone (QR)", self.show_phone))
        row.addWidget(self._button("Stream URL", self.add_stream))
        row.addWidget(self._button("Android USB", self.connect_android))
        row.addStretch()
        row.addWidget(self.resolution)
        row.addWidget(self.rotation)
        row.addWidget(self.mirror)
        row.addWidget(self.flip)
        return row

    def _session_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.profile_box = QComboBox()
        self._fill_profiles()
        self.profile_box.activated.connect(lambda _: self.select_model())
        self.model_box = QComboBox()
        self.model_box.setMinimumWidth(260)
        self.model_box.activated.connect(lambda _: self.select_model())
        self.record = self._button("● Record", self.toggle_record, checkable=True, objectName="record")
        self.freeze = self._button("Freeze", lambda on: setattr(self, "frozen", on), checkable=True)
        row.addWidget(muted("Profile"))
        row.addWidget(self.profile_box)
        row.addWidget(self._button("Custom…", self.build_profile))
        row.addWidget(muted("Model"))
        row.addWidget(self.model_box)
        row.addStretch()
        row.addWidget(self.freeze)
        row.addWidget(self._button("Screenshot", self.screenshot))
        row.addWidget(self.record)
        return row

    def _fill_profiles(self) -> None:
        self.profile_box.clear()
        for key in self.library.keys():
            self.profile_box.addItem(self.library.title(key), key)
        self.profile_box.setCurrentIndex(self.profile_box.findData(self.config.profile))

    def refresh_cameras(self) -> None:
        current = self.source.currentText()
        self.source.clear()
        for index, name in list_cameras():
            self.source.addItem(name, ("uvc", str(index)))
        self.source.addItem("Phone browser (wireless)", ("phone", ""))
        for preset in self.config.stream_presets:
            self.source.addItem(preset.name, ("url", preset.url))
        self.source.addItem("Synthetic demo (no camera)", ("synthetic", ""))
        found = self.source.findText(current)
        if found < 0:       # first launch: the built-in Mac camera, not whatever sorts first
            found = next((i for i in range(self.source.count()) if "FaceTime" in self.source.itemText(i)), 0)
        self.source.setCurrentIndex(max(found, 0))
        self.select_source()

    def select_source(self) -> None:
        kind, target = self.source.currentData()
        self.mirror.setChecked(kind != "synthetic")     # selfie view for real cameras only
        size, fps = self.resolution.currentText().split("@")
        width, height = map(int, size.split("x"))
        self.camera.select(SourceSpec(kind, self.source.currentText(), target, width, height, int(fps)))
        self._transforms()

    def _transforms(self) -> None:
        t = self.camera.transforms
        t.mirror, t.flip_vertical = self.mirror.isChecked(), self.flip.isChecked()
        t.rotation = self.rotation.currentIndex() * 90

    def show_phone(self) -> None:
        try:
            self.phone.start()
        except Exception as error:
            QMessageBox.warning(self, "Phone server", str(error))
            return
        self.source.setCurrentIndex(self.source.findText("Phone browser (wireless)"))
        self.select_source()
        self.start_button.setChecked(True)
        PhoneDialog(self.phone, self).show()

    def _use_url(self, name: str, url: str) -> None:
        self.source.addItem(name, ("url", url))
        self.source.setCurrentIndex(self.source.count() - 1)
        self.select_source()
        self.start_button.setChecked(True)

    def add_stream(self) -> None:
        dialog = StreamDialog(self.config, self)
        if dialog.exec() and dialog.url.text().strip():
            self._use_url(dialog.name.text().strip() or "Network stream", dialog.url.text().strip())

    def connect_android(self) -> None:
        try:
            url = adb.forward(8080)
        except Exception as error:
            QMessageBox.information(self, "Android over USB", str(error))
            return
        QMessageBox.information(self, "Android over USB",
                                "Port 8080 forwarded. Start the server in IP Webcam (or similar) on the phone.")
        self._use_url("Android USB (adb)", url)

    def toggle_start(self, on: bool) -> None:
        self.start_button.setText("Stop" if on else "Start")
        if on:
            self.pipeline.start()
        else:
            if self.collect.protocol:
                self.stop_protocol()
            self.record.setChecked(False)
            self.pipeline.stop()

    # ---------- models ----------
    def refresh_models(self) -> None:
        self.model_box.clear()
        self.model_box.addItem("Demo baseline (rules, no training)", "demo")
        for name in list_bundles(self.config.paths.resolve("models")):
            self.model_box.addItem(name, name)
        self.model_box.setCurrentIndex(max(self.model_box.findData(self.config.model), 0))
        self.select_model()

    def select_model(self) -> None:
        if self.collect.protocol or self.pipeline.recorder:
            self.statusBar().showMessage("Stop recording before changing profile or model.", 4000)
            self.profile_box.setCurrentIndex(self.profile_box.findData(self.pipeline.profile.key))
            return
        profile = self.library.get(self.profile_box.currentData())
        name = self.model_box.currentData()
        try:
            self.pipeline.set_model(name, profile)
        except Exception as error:
            QMessageBox.warning(self, "Model", f"{error}\n\nUsing the demo baseline instead.")
            name = "demo"
            self.pipeline.set_model(name, profile)
            self.model_box.setCurrentIndex(0)
        self.config.model, self.config.profile = name, profile.key
        for tab in (self.live, self.collect, self.train):
            tab.set_profile(profile)
        classifier = self.pipeline.classifier
        self.statusBar().showMessage(f"{classifier.name} on {classifier.provider}", 6000)

    def build_profile(self) -> None:
        dialog = ProfileDialog(self.library, self)
        if dialog.exec():
            self.config.profile = dialog.key
            self._fill_profiles()
            self.select_model()

    def apply_settings(self) -> None:
        QApplication.instance().setStyleSheet(stylesheet(self.config.ui.accent, self.config.ui.font_scale))
        self.phone.https = self.config.server_https
        if not self.phone.running:
            self.phone.port = self.config.server_port
        if self.pipeline.publisher:
            self.pipeline.publisher.close()
        hub = PublisherHub(self.config.streaming)
        self.pipeline.publisher = hub
        if hub.errors:
            QMessageBox.warning(self, "Streaming", "\n".join(hub.errors))
        self.pipeline.reload_vision()
        self.pipeline.smoother.reset()
        self.live.bars.set_classes(self.pipeline.profile.names, self.config.ui.top_k)

    # ---------- recording ----------
    def toggle_record(self, on: bool) -> None:
        if on and not self.pipeline.recorder:
            self.start_button.setChecked(True)
            if self.camera.status != "live":
                self.record.setChecked(False)
                self.statusBar().showMessage(
                    f"Not recording: camera is not live ({self.camera.status}). Press Record again once it is.", 8000)
                return
            self.pipeline.recorder = self._new_recorder()
            self.statusBar().showMessage(f"Recording to {self.pipeline.recorder.folder}", 6000)
        elif not on:
            if self.collect.protocol:
                self.stop_protocol()
                return
            self._close_recorder()

    def _new_recorder(self, protocol: dict | None = None) -> SessionRecorder:
        health = self.camera.health()
        classifier = self.pipeline.classifier
        model_path = self.config.paths.resolve("models") / self.config.model / "model.onnx"
        kind, _ = self.source.currentData()
        meta = {
            "camera": {"source": health["source"], "kind": kind, "width": health["width"],
                       "height": health["height"], "fps": round(health["fps"], 2) or None,
                       "mirror": self.mirror.isChecked(), "flip_vertical": self.flip.isChecked(),
                       "rotation": self.rotation.currentIndex() * 90},
            "model": {"name": classifier.name, "sha256": file_sha256(model_path),
                      "provider": classifier.provider},
            "landmarker_sha256": file_sha256(self.config.paths.resolve("landmarker_task")),
            "vision": self.config.vision.model_dump(), "smoothing": self.config.smoothing.model_dump(),
            "handedness": self.collect.handedness.currentText(), "notes": self.collect.notes.text(),
            "protocol": protocol,
        }
        r = self.config.recording
        return SessionRecorder(self.config.paths.resolve("sessions"), self.collect.subject.text(),
                               self.pipeline.profile, meta, r.save_video, r.lossless_video, r.also_csv)

    def _close_recorder(self) -> str:
        recorder, self.pipeline.recorder = self.pipeline.recorder, None
        if recorder is None:
            return ""
        folder = recorder.close()
        message = f"Saved {recorder.frames_written} frames to {folder}"
        if recorder.dropped:
            message += f" ({recorder.dropped} dropped by disk writer)"
        if recorder.error:
            QMessageBox.warning(self, "Recording", recorder.error)
        self.statusBar().showMessage(message, 8000)
        self.train.refresh()
        self.replay.refresh()
        return message

    def start_protocol(self) -> None:
        if len(self.pipeline.profile.gestures) < 2 or self.pipeline.recorder:
            self.statusBar().showMessage("Stop the current recording first.", 4000)
            return
        self.start_button.setChecked(True)
        if self.camera.status != "live":
            self.statusBar().showMessage("Wait until the camera is live, then start the protocol.", 5000)
            return
        if self.camera.spec.kind == "synthetic":
            self.statusBar().showMessage("Synthetic poses ignore the cues: recordings are for testing only.", 8000)
        protocol = self.collect.begin()
        t0 = self.collect.t0
        self.pipeline.recorder = self._new_recorder(vars(protocol.config).copy())
        self.pipeline.label_provider = lambda stamp: protocol.label_at((stamp - t0) / 1e9)
        self.record.setChecked(True)

    def stop_protocol(self) -> None:
        if not self.collect.protocol:
            return
        self.pipeline.label_provider = None
        self.collect.finish("")
        message = self._close_recorder()
        self.collect.gesture.setText(message or "Stopped")
        self.record.setChecked(False)

    # ---------- display ----------
    def _poll(self) -> None:
        result = self.pipeline.output.get(timeout=0)
        if result is None or self.frozen:
            return
        current = self.tabs.currentWidget()
        if current is self.live:
            self.live.show_result(result)
        elif current is self.collect:
            self.collect.show_result(result)
        self.last_result = result

    def _painted(self, render_ms: float, end_to_end_ns: int) -> None:
        self.pipeline.profiler.add("render", render_ms)
        self.pipeline.profiler.add("e2e", end_to_end_ns / 1e6)

    def _telemetry(self) -> None:
        health = self.camera.health()
        self.live.hud.update_values(self.pipeline.profiler.summary(), health, self.pipeline.dropped)
        self.live.timeline.refresh()
        text = (f"{health['source']}  ·  {health['status']}  ·  {health['width']}x{health['height']}  ·  "
                f"{health['fps']:.1f} fps  ·  reconnects {health['reconnects']}")
        if self.pipeline.recorder:
            text += f"  ·  REC {self.pipeline.recorder.frames_written}"
        if self.pipeline.error:
            text += f"  ·  {self.pipeline.error}"
        self.health.setText(text)

    def _tab_changed(self, _index: int) -> None:
        if self.tabs.currentWidget() is self.train:
            self.train.refresh()

    def screenshot(self) -> None:
        folder = self.config.paths.resolve("exports")
        folder.mkdir(parents=True, exist_ok=True)
        base = folder / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}"
        self.tabs.currentWidget().grab().save(str(base.with_suffix(".png")))
        result = getattr(self, "last_result", None)
        if result is not None and result.probs is not None:
            base.with_suffix(".json").write_text(json.dumps({
                "profile": self.pipeline.profile.key, "classes": self.pipeline.profile.names,
                "probs": result.probs.tolist(), "captured_ns": result.frame.t_capture_ns,
                "saved_ns": now_ns()}, indent=2))
        self.statusBar().showMessage(f"Saved {base.with_suffix('.png')}", 5000)

    def closeEvent(self, event) -> None:
        if self.collect.protocol:
            self.stop_protocol()
        self._close_recorder()
        self.pipeline.stop()
        if self.pipeline.publisher:
            self.pipeline.publisher.close()
        self.phone.stop()
        self.train.job.stop()
        self.bench.job.stop()
        event.accept()
