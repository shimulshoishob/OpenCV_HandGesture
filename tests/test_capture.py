import time

import cv2
import numpy as np

from ninapro_cv_lab.capture.adb import parse_devices
from ninapro_cv_lab.capture.manager import CameraManager, Transforms, apply_transforms, transform_points
from ninapro_cv_lab.capture.web_server import PhoneServer, create_app
from ninapro_cv_lab.config import AppConfig
from ninapro_cv_lab.core.pipeline import Pipeline


def test_point_transforms_match_image_transforms():
    for rotation in (0, 90, 180, 270):
        for mirror in (False, True):
            t = Transforms(mirror=mirror, rotation=rotation)
            image = np.zeros((60, 80, 3), np.uint8)
            image[10, 20] = 255
            out = apply_transforms(image, t)
            y, x = np.argwhere(out[:, :, 0])[0]
            point = transform_points(np.array([[20.5 / 80, 10.5 / 60, 0]]), t)[0]
            assert (int(point[0] * out.shape[1]), int(point[1] * out.shape[0])) == (x, y)


def test_adb_parsing():
    text = "List of devices attached\nabc123\tdevice\nzzz\tunauthorized\n"
    assert parse_devices(text) == [("abc123", "device"), ("zzz", "unauthorized")]


def test_phone_server_requires_token():
    from fastapi.testclient import TestClient

    server = PhoneServer(https=False)
    client = TestClient(create_app(server))
    jpeg = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    assert client.get("/?t=wrong").status_code == 403
    assert client.post("/frame?t=wrong", content=jpeg).status_code == 403
    assert client.get(f"/?t={server.token}").status_code == 200
    assert client.post(f"/frame?t={server.token}", content=jpeg).status_code == 204
    with client.websocket_connect(f"/ws?t={server.token}") as socket:
        socket.send_bytes(jpeg)
        assert socket.receive_text() == "ok"
    assert server.frames.get(0)[0] == jpeg


def test_pipeline_end_to_end_with_synthetic_source(quick):
    pipeline = Pipeline(AppConfig(), quick, CameraManager())
    pipeline.set_model("demo", quick)
    pipeline.start()
    results = []
    end = time.time() + 1.5
    while time.time() < end:
        if result := pipeline.output.get(0.2):
            results.append(result)
    pipeline.stop()
    assert len(results) > 20 and pipeline.error is None
    assert all(r.hands for r in results)
    assert {"capture", "landmark", "inference"} <= set(pipeline.profiler.summary())
