import numpy as np
import pytest

from ninapro_cv_lab.config import ProfileLibrary
from ninapro_cv_lab.core.events import FramePacket, Hand, Label, ResultPacket
from ninapro_cv_lab.protocol.recorder import SessionRecorder
from ninapro_cv_lab.vision.features import canonical
from ninapro_cv_lab.vision.synthetic import POSES, jitter, make_hand, to_image_coords


@pytest.fixture(scope="session")
def library():
    return ProfileLibrary(user_path=None)


@pytest.fixture(scope="session")
def quick(library):
    return library.get("quick")


@pytest.fixture(scope="session")
def synthetic_sessions(tmp_path_factory, quick):
    """Two subjects, five repetitions each, of jittered synthetic poses."""
    root = tmp_path_factory.mktemp("sessions")
    folders = []
    for s, subject in enumerate(("S01", "S02")):
        rng = np.random.default_rng(s)
        recorder = SessionRecorder(root, subject, quick, {"camera": {"fps": 30}}, also_csv=(s == 0),
                                   queue_size=10_000)  # fed far faster than a camera
        frame_id = 0
        for rep in range(1, 6):
            for gesture in quick.gestures:
                for _ in range(12):
                    world = make_hand(jitter(POSES[gesture.key], rng), rng, 0.001)
                    hand = Hand(to_image_coords(world), world, "Right", "Right")
                    frame = FramePacket(frame_id, np.zeros((120, 160, 3), np.uint8),
                                        1_000_000_000 + frame_id * 33_000_000,
                                        label=Label(gesture.id, rep, "hold"))
                    recorder.add_frame(frame)
                    recorder.add_result(ResultPacket(frame, [hand]), [canonical(world)])
                    frame_id += 1
        folders.append(recorder.close())
    return folders
