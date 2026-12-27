"""Zero-install wireless camera: a LAN web page that streams JPEG frames back.

The phone sends at most two frames ahead of the server's acknowledgements, so a
slow network lowers frame rate instead of building up latency.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import secrets
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response

from ..config import ROOT
from ..core.clock import now_ns
from ..core.queues import LatestQueue
from .sources import CameraSource, Grab

log = logging.getLogger(__name__)
MAX_FRAME_BYTES = 4_000_000


def lan_ip() -> str:
    """Address of the interface used for outbound traffic (no packets are sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def ensure_certificate(folder: Path, ip: str) -> tuple[Path, Path]:
    """Create (or reuse) a self-signed certificate valid for ``ip``."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    folder.mkdir(parents=True, exist_ok=True)
    cert_path = folder / f"cert_{ip.replace('.', '_')}.pem"
    key_path = cert_path.with_suffix(".key")
    if cert_path.exists() and key_path.exists() and time.time() - cert_path.stat().st_mtime < 300 * 86400:
        return cert_path, key_path
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Ninapro CV Lab")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([
                x509.IPAddress(ipaddress.ip_address(ip)), x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                x509.DNSName("localhost")]), critical=False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.touch(mode=0o600)
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    return cert_path, key_path


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Ninapro camera</title><style>
body{margin:0;background:#0f1216;color:#e6e9ee;font:16px system-ui;text-align:center}
video{width:100%;max-height:70vh;background:#000}
button{font:inherit;margin:8px;padding:14px 22px;border-radius:10px;border:0;background:#4cc2ff;color:#06121a}
#s{padding:8px;color:#9aa4b2}</style></head><body>
<video id="v" playsinline muted autoplay></video>
<div><button id="go">Start camera</button><button id="flip">Flip camera</button></div>
<div id="s">Tap Start and allow camera access.</div>
<script>
const token = new URLSearchParams(location.search).get('t') || '';
const v = document.getElementById('v'), s = document.getElementById('s');
const c = document.createElement('canvas');
let facing = 'environment', stream = null, ws = null, inflight = 0, sent = 0, running = false, useHttp = false, lastAck = 0;
async function camera(){
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({audio:false,
    video:{facingMode:facing, width:{ideal:640}, height:{ideal:480}, frameRate:{ideal:30}}});
  v.srcObject = stream; await v.play();
}
function connect(){
  let opened = false;
  ws = new WebSocket((location.protocol==='https:'?'wss://':'ws://') + location.host + '/ws?t=' + token);
  ws.onopen = () => { opened = true; inflight = 0; };
  ws.onmessage = () => { inflight = Math.max(0, inflight-1); sent++; };
  ws.onclose = () => { if (!opened) useHttp = true; else if (running) setTimeout(connect, 1000); };
}
function pump(){
  if (!running) return;
  requestAnimationFrame(pump);
  if (inflight && performance.now() - lastAck > 3000) inflight = 0;
  const open = ws && ws.readyState === 1;
  if ((!open && !useHttp) || inflight >= 2 || !v.videoWidth) return;
  const k = Math.min(1, 960 / Math.max(v.videoWidth, v.videoHeight));
  c.width = Math.round(v.videoWidth*k); c.height = Math.round(v.videoHeight*k);
  c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
  inflight++; lastAck = performance.now();
  c.toBlob(b => {
    if (!b) { inflight--; return; }
    if (useHttp) fetch('/frame?t=' + token, {method:'POST', body:b})
      .then(r => { if (r.ok) sent++; }).finally(() => inflight--);
    else ws.send(b);
  }, 'image/jpeg', 0.7);
}
setInterval(() => { if (running) { s.textContent = 'Streaming ' + c.width + 'x' + c.height + ' @ ' + sent + ' fps' + (useHttp?' (HTTP)':''); sent = 0; } }, 1000);
document.getElementById('go').onclick = async () => {
  if (!navigator.mediaDevices) { s.textContent = 'Camera needs HTTPS (or localhost). Use the https link.'; return; }
  try { await camera(); } catch (e) { s.textContent = 'Camera error: ' + e.message; return; }
  if (!running) { running = true; connect(); pump(); }
  if (navigator.wakeLock) navigator.wakeLock.request('screen').catch(()=>{});
};
document.getElementById('flip').onclick = async () => {
  facing = facing === 'environment' ? 'user' : 'environment';
  if (running) await camera();
};
</script></body></html>"""


def create_app(server: "PhoneServer") -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def allowed(token: str) -> bool:
        return secrets.compare_digest(token.encode(), server.token.encode())

    @app.get("/")
    async def index(t: str = "") -> Response:
        return HTMLResponse(PAGE) if allowed(t) else Response("Scan the QR code in the app.", 403)

    @app.post("/frame")
    async def frame(request: Request, t: str = "") -> Response:
        if not allowed(t):
            return Response(status_code=403)
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_FRAME_BYTES:
                return Response(status_code=413)
        server.push(bytes(data))
        return Response(status_code=204)

    async def socket_endpoint(websocket: WebSocket) -> None:
        if not allowed(websocket.query_params.get("t", "")):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        server.clients += 1
        try:
            while True:
                server.push(await websocket.receive_bytes())
                await websocket.send_text("ok")
        except (WebSocketDisconnect, KeyError, RuntimeError):
            pass
        finally:
            server.clients -= 1

    app.add_api_websocket_route("/ws", socket_endpoint)
    return app


class PhoneServer:
    """Run the companion web app in a background thread."""

    def __init__(self, port: int = 8443, https: bool = True) -> None:
        self.port = port
        self.https = https
        self.token = secrets.token_urlsafe(9)
        self.frames: LatestQueue[tuple[bytes, int]] = LatestQueue(1)
        self.clients = 0
        self._server = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def url(self, host: str | None = None) -> str:
        scheme = "https" if self.https else "http"
        return f"{scheme}://{host or f'{lan_ip()}:{self.port}'}/?t={self.token}"

    def push(self, data: bytes) -> None:
        if len(data) <= MAX_FRAME_BYTES:
            self.frames.put((data, now_ns()))

    def start(self) -> None:
        if self.running:
            return
        import uvicorn

        options: dict = {}
        if self.https:
            cert, key = ensure_certificate(ROOT / ".certs", lan_ip())
            options = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
        # access_log off: request lines would contain the access token.
        config = uvicorn.Config(create_app(self), host="0.0.0.0", port=self.port, log_level="error",
                                access_log=False, ws_max_size=MAX_FRAME_BYTES, **options)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="phone-server", daemon=True)
        self._thread.start()
        deadline = time.time() + 5
        while not self._server.started:
            if not self._thread.is_alive() or time.time() > deadline:
                raise RuntimeError(f"Phone server failed to start (is port {self.port} in use?)")
            time.sleep(0.02)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._server = self._thread = None


class PhoneSource(CameraSource):
    def __init__(self, server: PhoneServer) -> None:
        self.server = server

    def open(self) -> bool:
        self.server.start()
        self.server.frames.clear()
        return True

    def read(self) -> Grab | None:
        item = self.server.frames.get(timeout=0.1)
        if item is None:
            return None
        data, stamp = item
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        return Grab(image, stamp, (now_ns() - stamp) / 1e6)
