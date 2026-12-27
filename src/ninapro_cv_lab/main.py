"""Application entry point."""

from __future__ import annotations

import argparse
import logging
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Ninapro CV Lab")
    parser.add_argument("--demo-synthetic", action="store_true", help="start with the synthetic camera")
    parser.add_argument("--guided-check", action="store_true",
                        help="start the camera and record one guided pass of every gesture, without clicking")
    args = parser.parse_args()
    os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .capture.devices import request_camera_permission
    from .config import AppConfig
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Ninapro CV Lab")
    app.setStyle("Fusion")
    request_camera_permission()
    window = MainWindow(AppConfig.load())
    window.show()
    if args.demo_synthetic:
        def start_demo() -> None:
            window.source.setCurrentIndex(window.source.findText("Synthetic demo (no camera)"))
            window.select_source()
            window.start_button.setChecked(True)
        QTimer.singleShot(0, start_demo)
    if args.guided_check:
        def start_when_live() -> None:
            window.start_button.setChecked(True)
            if window.camera.status != "live":
                QTimer.singleShot(500, start_when_live)
                return
            window.collect.subject.setText("check")
            window.collect.spins["repetitions"].setValue(1)
            window.collect.spins["countdown_s"].setValue(10)     # time to get in position
            window.tabs.setCurrentWidget(window.collect)
            window.raise_()
            window.activateWindow()
            window.start_protocol()
        QTimer.singleShot(1000, start_when_live)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
