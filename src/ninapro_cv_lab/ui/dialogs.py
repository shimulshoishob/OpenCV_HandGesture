"""Phone QR, stream URL and custom-profile dialogs."""

from __future__ import annotations

from io import BytesIO

import qrcode
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPushButton, QVBoxLayout)

from ..capture import adb
from ..capture.web_server import PhoneServer
from ..config import AppConfig, ProfileLibrary, StreamPreset
from .widgets import muted


def qr_pixmap(text: str, size: int = 300) -> QPixmap:
    buffer = BytesIO()
    qrcode.make(text, border=2).save(buffer, format="PNG")
    pixmap = QPixmap()
    pixmap.loadFromData(buffer.getvalue())
    return pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.FastTransformation)


class PhoneDialog(QDialog):
    def __init__(self, server: PhoneServer, parent=None) -> None:
        super().__init__(parent)
        self.server = server
        self.setWindowTitle("Wireless phone camera")
        layout = QVBoxLayout(self)
        code = QLabel(alignment=Qt.AlignCenter)
        code.setPixmap(qr_pixmap(server.url()))
        link = QLineEdit(server.url(), readOnly=True)
        layout.addWidget(code)
        layout.addWidget(link)
        layout.addWidget(muted(
            "1. Put the phone on the same Wi-Fi as this computer.\n"
            "2. Scan the code with iPhone Camera (Safari) or Android (Chrome).\n"
            + ("3. Accept the certificate warning (self-signed): Safari 'Show Details > visit this website', "
               "Chrome 'Advanced > Proceed'.\n" if server.https else
               "3. HTTP mode: phone browsers block the camera except over adb (button below).\n")
            + "4. Tap Start camera and keep the screen on.\n"
            "The link contains a one-session access token; do not share it."))
        usb = QPushButton("Android over USB (adb reverse)")
        usb.setEnabled(adb.find_adb() is not None)
        usb.clicked.connect(lambda: self._reverse(link))
        layout.addWidget(usb)
        self.status = muted("Waiting for phone…")
        layout.addWidget(self.status)
        timer = QTimer(self)
        timer.timeout.connect(lambda: self.status.setText(
            "Phone connected ✓" if server.clients else self.status.text()))
        timer.start(500)

    def _reverse(self, link: QLineEdit) -> None:
        try:
            host = adb.reverse(self.server.port)
            link.setText(self.server.url(host))
            self.status.setText("Open the link above in Chrome on the phone.")
        except Exception as error:
            self.status.setText(str(error))


class StreamDialog(QDialog):
    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Network stream")
        self.setMinimumWidth(480)
        form = QFormLayout(self)
        presets = QComboBox()
        presets.addItems([p.name for p in config.stream_presets])
        self.name = QLineEdit()
        self.url = QLineEdit()
        self.url.setPlaceholderText("rtsp://…  or  http://…/video  or  …/index.m3u8")
        presets.currentIndexChanged.connect(self._fill)
        self._fill(0)
        form.addRow("Preset", presets)
        form.addRow("Name", self.name)
        form.addRow("URL", self.url)
        save = QPushButton("Save as preset")
        save.clicked.connect(self._save)
        form.addRow(save)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _fill(self, index: int) -> None:
        if 0 <= index < len(self.config.stream_presets):
            preset = self.config.stream_presets[index]
            self.name.setText(preset.name)
            self.url.setText(preset.url)

    def _save(self) -> None:
        name, url = self.name.text().strip(), self.url.text().strip()
        if name and url:
            self.config.stream_presets = [p for p in self.config.stream_presets if p.name != name]
            self.config.stream_presets.append(StreamPreset(name=name, url=url))
            self.config.save()


class ProfileDialog(QDialog):
    def __init__(self, library: ProfileLibrary, parent=None) -> None:
        super().__init__(parent)
        self.library = library
        self.key = ""
        self.setWindowTitle("Custom profile (Rest is always included)")
        self.resize(420, 560)
        layout = QVBoxLayout(self)
        self.title = QLineEdit("My subset")
        layout.addWidget(self.title)
        self.items = QListWidget()
        for key, item in library.catalog.items():
            row = QListWidgetItem(f"{item['exercise']}{item['number']:>3}  {item['name']}")
            row.setData(Qt.UserRole, key)
            row.setCheckState(Qt.Unchecked)
            self.items.addItem(row)
        layout.addWidget(self.items)
        layout.addWidget(muted("Custom profiles use DB1 numbering unless no Exercise A movement is "
                               "selected, in which case DB2 numbering is used."))
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _save(self) -> None:
        rows = [self.items.item(i) for i in range(self.items.count())]
        chosen = [r.data(Qt.UserRole) for r in rows if r.checkState() == Qt.Checked]
        title = self.title.text().strip()
        if not chosen or not title:
            return
        self.key = "custom_" + "".join(c if c.isalnum() else "_" for c in title.lower())
        numbering = "db1" if any(self.library.catalog[k]["exercise"] == "A" for k in chosen) else "db2"
        self.library.save_custom(self.key, title, chosen, numbering)
        self.accept()
