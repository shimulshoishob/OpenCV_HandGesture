"""Run ``ninapro_cv_lab.jobs`` in a child process and stream its output."""

from __future__ import annotations

import json
import sys

from PySide6.QtCore import QObject, QProcess, Signal


class Job(QObject):
    line = Signal(str)
    done = Signal(str)        # result path, or "" on failure

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self._buffer = ""
        self._result = ""

    @property
    def running(self) -> bool:
        return self.process.state() != QProcess.NotRunning

    def start(self, command: str, args: dict) -> None:
        self._buffer = self._result = ""
        self.process.start(sys.executable, ["-m", "ninapro_cv_lab.jobs", command, json.dumps(args)])

    def stop(self) -> None:
        if self.running:
            self.process.kill()
            self.process.waitForFinished(2000)

    def _read(self) -> None:
        self._buffer += bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        *lines, self._buffer = self._buffer.split("\n")
        for text in lines:
            if text.startswith("RESULT "):
                self._result = text[7:]
            else:
                self.line.emit(text)

    def _finished(self, code: int, _status) -> None:
        self._read()
        self.done.emit(self._result if code == 0 else "")
