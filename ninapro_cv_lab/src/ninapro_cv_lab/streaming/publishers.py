"""Optional low-overhead publishers: UDP, WebSocket, OSC and LSL.

Publishing happens on its own thread behind a drop-oldest queue so a slow
consumer can never stall inference.
"""

from __future__ import annotations

import json
import logging
import socket
import threading

import numpy as np

from ..config import Profile, StreamingConfig
from ..core.events import ResultPacket
from ..core.queues import LatestQueue

log = logging.getLogger(__name__)


def build_message(result: ResultPacket, profile: Profile) -> dict:
    valid = 0 <= result.class_index < len(profile.gestures)
    gesture = profile.gestures[result.class_index] if valid else None
    hand = result.hands[0] if result.hands else None
    return {
        "frame_id": result.frame.frame_id,
        "t_capture_ns": result.frame.t_capture_ns,
        "gesture": gesture.name if gesture else "Unknown",
        "ninapro_id": gesture.id if gesture else -1,
        "confidence": round(result.confidence, 4),
        "handedness": hand.handedness if hand else None,
        "landmarks": np.round(hand.world, 5).tolist() if hand else None,
    }


class UDPPublisher:
    def __init__(self, host: str, port: int) -> None:
        self.address = (host, port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, message: dict) -> None:
        self.socket.sendto(json.dumps(message).encode(), self.address)

    def close(self) -> None:
        self.socket.close()


class OSCPublisher:
    def __init__(self, host: str, port: int) -> None:
        from pythonosc.udp_client import SimpleUDPClient
        self.client = SimpleUDPClient(host, port)

    def send(self, message: dict) -> None:
        self.client.send_message("/ninapro/gesture",
                                 [message["ninapro_id"], message["gesture"], message["confidence"]])
        if message["landmarks"]:
            self.client.send_message("/ninapro/landmarks", [v for p in message["landmarks"] for v in p])

    def close(self) -> None:
        pass


class WebSocketPublisher:
    """Broadcast server; clients connect to ``ws://host:port``."""

    def __init__(self, host: str, port: int) -> None:
        from websockets.sync.server import serve
        self.clients: set = set()
        self.server = serve(self._handle, host, port)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _handle(self, connection) -> None:
        self.clients.add(connection)
        try:
            for _ in connection:
                pass
        finally:
            self.clients.discard(connection)

    def send(self, message: dict) -> None:
        payload = json.dumps(message)
        for client in list(self.clients):
            try:
                client.send(payload)
            except Exception:
                self.clients.discard(client)

    def close(self) -> None:
        self.server.shutdown()


class LSLPublisher:
    """One numeric stream: [ninapro_id, confidence, 63 world coordinates].

    Samples carry the capture time translated into the LSL clock.
    """

    def __init__(self, name: str) -> None:
        import pylsl
        import time
        self._pylsl = pylsl
        info = pylsl.StreamInfo(name, "Gesture", 65, 0, "float32", f"{name}-ninapro-cv")
        self.outlet = pylsl.StreamOutlet(info)
        self._offset = pylsl.local_clock() - time.perf_counter_ns() / 1e9

    def send(self, message: dict) -> None:
        flat = [v for p in message["landmarks"] for v in p] if message["landmarks"] else [float("nan")] * 63
        self.outlet.push_sample([float(message["ninapro_id"]), message["confidence"], *flat],
                                message["t_capture_ns"] / 1e9 + self._offset)

    def close(self) -> None:
        del self.outlet


class PublisherHub:
    def __init__(self, config: StreamingConfig) -> None:
        self.publishers: list = []
        self.errors: list[str] = []
        factories = (
            (config.udp_enabled, "UDP", lambda: UDPPublisher(config.udp_host, config.udp_port)),
            (config.ws_enabled, "WebSocket", lambda: WebSocketPublisher(config.ws_host, config.ws_port)),
            (config.osc_enabled, "OSC", lambda: OSCPublisher(config.osc_host, config.osc_port)),
            (config.lsl_enabled, "LSL", lambda: LSLPublisher(config.lsl_name)),
        )
        for enabled, name, factory in factories:
            if enabled:
                try:
                    self.publishers.append(factory())
                except Exception as error:
                    self.errors.append(f"{name}: {error}")
        self._queue: LatestQueue = LatestQueue(maxsize=2)
        self._running = bool(self.publishers)
        self._thread = threading.Thread(target=self._run, name="publisher", daemon=True)
        self._thread.start()

    def publish(self, result: ResultPacket, profile: Profile) -> None:
        if self._running:
            self._queue.put((result, profile))

    def _run(self) -> None:
        while self._running:
            item = self._queue.get(timeout=0.2)
            if item is None:
                continue
            message = build_message(*item)
            for publisher in self.publishers:
                try:
                    publisher.send(message)
                except Exception as error:
                    log.warning("publish failed: %s", error)

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1)
        for publisher in self.publishers:
            publisher.close()
