import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ninapro_cv_lab.core.events import Hand
from ninapro_cv_lab.models.classifiers import BundleClassifier, DemoBaselineClassifier
from ninapro_cv_lab.protocol.replay import Session
from ninapro_cv_lab.vision.synthetic import POSES, make_hand, to_image_coords


def hand_for(key):
    world = make_hand(POSES[key])
    return Hand(to_image_coords(world), world, "Right", "Right")


def test_demo_baseline_recognises_quick_set(quick):
    classifier = DemoBaselineClassifier(quick)
    image = np.zeros((480, 640, 3), np.uint8)
    for i, gesture in enumerate(quick.gestures):
        probs = classifier.predict(hand_for(gesture.key), image, 0.0)
        assert probs.argmax() == i, (gesture.key, probs.round(2))
        assert probs.sum() == pytest.approx(1, abs=1e-5)


def test_session_is_lossless(synthetic_sessions, quick):
    session = Session(synthetic_sessions[0])
    total = 5 * len(quick.gestures) * 12
    assert len(session) == total == session.manifest["frames"]
    assert len(session.results) == total
    image, info, row = session.frame(total - 1)
    assert image is not None and info["video_index"] == total - 1 and len(row["world"]) == 63
    assert (synthetic_sessions[0] / "landmarks.csv").exists()
    session.close()


@pytest.mark.parametrize("kind,split", [("mlp", "repetition"), ("lightgbm", "loso"), ("tcn", "subject"),
                                        ("cnn1d", "session")])
def test_train_export_and_infer(kind, split, synthetic_sessions, quick, tmp_path):
    needed = {"lightgbm": "lightgbm", "tcn": "torch", "cnn1d": "torch"}.get(kind)
    if needed and importlib.util.find_spec(needed) is None:     # find_spec does not load it
        pytest.skip(f"{needed} not installed")
    # One process per framework: PyTorch and LightGBM bundle separate OpenMP
    # runtimes that deadlock when both train in the same process (macOS).
    script = ("import sys, pathlib; from ninapro_cv_lab.config import ProfileLibrary;"
              "from ninapro_cv_lab.evaluation.trainer import TrainConfig, train;"
              "kind, split, root, *s = sys.argv[1:];"
              "print(train([pathlib.Path(p) for p in s], ProfileLibrary(user_path=None).get('quick'),"
              "TrainConfig(kind=kind, split=split, epochs=4), pathlib.Path(root), log=lambda _: None))")
    done = subprocess.run([sys.executable, "-c", script, kind, split, str(tmp_path),
                           *map(str, synthetic_sessions)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    out = Path(done.stdout.strip().splitlines()[-1])
    assert (out / "model.onnx").exists() and (out / "figures" / "confusion_matrix.pdf").exists()
    classifier = BundleClassifier(out, quick, "CPUExecutionProvider")
    probs = classifier.predict(hand_for("fist"), np.zeros((480, 640, 3), np.uint8), 1.0)
    assert quick.gestures[int(probs.argmax())].key == "fist"


def test_demo_baseline_recognises_every_supported_pose(library):
    profile = library.get("exercise_b")
    classifier = DemoBaselineClassifier(profile)
    image = np.zeros((480, 640, 3), np.uint8)
    for key in classifier.covered:
        if key == "rest":
            continue
        probs = classifier.predict(hand_for(key), image, 0.0)
        assert profile.gestures[int(probs.argmax())].key == key, key
