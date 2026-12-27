"""Edit paths, vision, smoothing, streaming, recording and appearance."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from ..config import AppConfig
from ..models.runtime import available_providers
from .widgets import panel

CHOICES = {"method": ["ema", "majority", "hysteresis"], "delegate": ["cpu", "gpu"]}
GROUPS = (("vision", "Hand detection"), ("smoothing", "Temporal smoothing"), ("streaming", "Streaming outputs"),
          ("recording", "Recording"), ("ui", "Appearance"), ("paths", "Paths"))


class SettingsTab(QWidget):
    applied = Signal()

    def __init__(self, config: AppConfig) -> None:
        super().__init__(objectName="page")
        self.config = config
        self.editors: dict[tuple[str, str], QWidget] = {}
        grid = QGridLayout()
        for i, (group, title) in enumerate(GROUPS):
            model = getattr(config, group)
            form = QFormLayout()
            for name in type(model).model_fields:
                editor = self._editor(name, getattr(model, name))
                self.editors[(group, name)] = editor
                form.addRow(name.replace("_", " "), editor)
            box = panel(QLabel(f"<b>{title}</b>"))
            box.layout().addLayout(form)
            box.layout().addStretch()
            grid.addWidget(box, i // 3, i % 3)

        self.provider = QComboBox()
        self.provider.addItems(["auto", *available_providers()])
        self.provider.setCurrentText(config.provider)
        self.port = QSpinBox(minimum=1024, maximum=65535, value=config.server_port)
        self.https = QCheckBox("Self-signed HTTPS", checked=config.server_https)
        other = QFormLayout()
        other.addRow("ONNX provider", self.provider)
        other.addRow("Phone server port", self.port)
        other.addRow(self.https)
        box = panel(QLabel("<b>Runtime</b>"))
        box.layout().addLayout(other)
        grid.addWidget(box, 2, 0)

        inner = QWidget(objectName="page")
        inner.setLayout(grid)
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.NoFrame)
        scroll.setWidget(inner)
        apply = QPushButton("Apply && save")
        apply.clicked.connect(self.apply)
        self.status = QLabel("")
        layout = QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.status)
        layout.addWidget(apply)

    @staticmethod
    def _editor(name: str, value) -> QWidget:
        if name in CHOICES:
            editor = QComboBox()
            editor.addItems(CHOICES[name])
            editor.setCurrentText(value)
        elif isinstance(value, bool):
            editor = QCheckBox(checked=value)
        elif isinstance(value, int):
            editor = QSpinBox(minimum=0, maximum=65535, value=value)
        elif isinstance(value, float):
            editor = QDoubleSpinBox(minimum=0, maximum=10, singleStep=0.05, decimals=2, value=value)
        else:
            editor = QLineEdit(str(value))
        return editor

    def apply(self) -> None:
        data = self.config.model_dump()
        for (group, name), editor in self.editors.items():
            if isinstance(editor, QComboBox):
                value = editor.currentText()
            elif isinstance(editor, QCheckBox):
                value = editor.isChecked()
            elif isinstance(editor, QLineEdit):
                value = editor.text()
            else:
                value = editor.value()
            data[group][name] = value
        data.update(provider=self.provider.currentText(), server_port=self.port.value(),
                    server_https=self.https.isChecked())
        try:
            validated = AppConfig.model_validate(data)
        except ValueError as error:
            self.status.setText(f"Not saved: {error}")
            return
        # Update sub-objects in place: the pipeline and smoother hold references to them.
        for group, _ in GROUPS:
            target, source = getattr(self.config, group), getattr(validated, group)
            for name in type(source).model_fields:
                setattr(target, name, getattr(source, name))
        for name in ("provider", "server_port", "server_https"):
            setattr(self.config, name, getattr(validated, name))
        self.config.save()
        self.status.setText("Saved to user_settings.yaml")
        self.applied.emit()
