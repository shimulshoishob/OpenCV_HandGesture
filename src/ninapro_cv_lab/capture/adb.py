"""Android over USB via adb."""

from __future__ import annotations

import shutil
import subprocess


def find_adb() -> str | None:
    return shutil.which("adb")


def _run(*args: str) -> str:
    adb = find_adb()
    if adb is None:
        raise RuntimeError("adb not found. Install Android platform-tools.")
    result = subprocess.run([adb, *args], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def parse_devices(output: str) -> list[tuple[str, str]]:
    rows = [line.split() for line in output.splitlines()[1:] if line.strip()]
    return [(r[0], r[1]) for r in rows if len(r) >= 2]


def devices() -> list[tuple[str, str]]:
    return parse_devices(_run("devices"))


def _ready_serial() -> str:
    found = devices()
    ready = [serial for serial, state in found if state == "device"]
    if not ready:
        hint = "Accept the USB debugging prompt on the phone." if found else "Enable USB debugging and plug it in."
        raise RuntimeError(f"No authorised Android device. {hint}")
    return ready[0]


def forward(port: int = 8080) -> str:
    """Forward a phone-side stream server (e.g. IP Webcam) to localhost."""
    _run("-s", _ready_serial(), "forward", f"tcp:{port}", f"tcp:{port}")
    return f"http://127.0.0.1:{port}/video"


def reverse(port: int) -> str:
    """Expose the companion server to the phone as localhost (a secure context)."""
    _run("-s", _ready_serial(), "reverse", f"tcp:{port}", f"tcp:{port}")
    return f"localhost:{port}"
