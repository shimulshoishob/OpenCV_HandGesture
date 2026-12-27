import numpy as np
import pytest

from ninapro_cv_lab.vision.features import FeatureConfig, FeatureExtractor, static_features
from ninapro_cv_lab.vision.synthetic import POSES, make_hand


def rotation(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.deg2rad(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


@pytest.mark.parametrize("config", [FeatureConfig(), FeatureConfig(use_orientation=False, use_temporal=True)])
def test_feature_size(config):
    vector = FeatureExtractor(config)(make_hand(POSES["fist"]), "Right", 0.0)
    assert vector.shape == (config.size,)
    assert np.isfinite(vector).all()


def test_scale_and_translation_invariant():
    hand = make_hand(POSES["open_hand"])
    np.testing.assert_allclose(static_features(hand), static_features(hand * 2.7 + [0.3, -1.0, 0.5]), atol=1e-4)


def test_rotation_invariant_when_orientation_dropped():
    hand = make_hand(POSES["tip_pinch"])
    config = FeatureConfig(use_orientation=False)
    rotated = hand @ rotation([1, 2, 3], 50).T
    np.testing.assert_allclose(static_features(hand, config=config), static_features(rotated, config=config),
                               atol=1e-4)


def test_orientation_separates_wrist_movements():
    up = static_features(make_hand(POSES["wrist_extension"]))
    down = static_features(make_hand(POSES["wrist_flexion"]))
    assert np.abs(up[-6:] - down[-6:]).max() > 0.5
    np.testing.assert_allclose(up[:-6], down[:-6], atol=1e-4)      # same hand shape


def test_left_hand_mirrors_to_right():
    hand = make_hand(POSES["thumb_up"])
    left = hand * [-1, 1, 1]
    np.testing.assert_allclose(static_features(hand, "Right"), static_features(left, "Left"), atol=1e-5)
