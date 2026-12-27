"""Enumerate local cameras by name, and macOS camera permission."""

from __future__ import annotations

import logging
import sys

log = logging.getLogger(__name__)


def _mac_devices() -> list[str]:
    import AVFoundation as av
    devices = list(av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeVideo))
    devices += list(av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeMuxed))
    # OpenCV's AVFoundation backend indexes devices sorted by unique ID.
    devices.sort(key=lambda d: str(d.uniqueID()))
    return [str(d.localizedName()) for d in devices]


def list_cameras() -> list[tuple[int, str]]:
    """Return ``(opencv_index, human_readable_name)`` pairs."""
    try:
        if sys.platform == "darwin":
            return list(enumerate(_mac_devices()))
        if sys.platform == "win32":
            from pygrabber.dshow_graph import FilterGraph
            return list(enumerate(FilterGraph().get_input_devices()))
        from pathlib import Path
        nodes = sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:]))
        return [(int(p.name[5:]), (p / "name").read_text().strip()) for p in nodes]
    except Exception as error:
        log.warning("camera enumeration failed: %s", error)
        return [(0, "Camera 0")]


def camera_blocked() -> bool:
    """True when macOS has not granted this process camera access."""
    if sys.platform != "darwin":
        return False
    try:
        import AVFoundation as av
        return av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo) != 3
    except Exception:
        return False


def request_camera_permission() -> None:
    """Trigger the macOS permission prompt from the main thread."""
    if sys.platform != "darwin":
        return
    try:
        import AVFoundation as av
        if av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo) == 0:
            av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(av.AVMediaTypeVideo, lambda ok: None)
    except Exception as error:
        log.warning("could not request camera access: %s", error)
