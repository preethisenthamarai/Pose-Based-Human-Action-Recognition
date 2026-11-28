import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose_action import config
from pose_action.features import mirror_windows, normalize


def _fake_skeleton(seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((33, 3)).astype(np.float32)


def test_normalize_shape():
    assert normalize(_fake_skeleton()).shape == (config.FEATURES,)


def test_normalize_translation_invariant():
    lm = _fake_skeleton()
    shifted = lm + np.array([0.3, -0.2, 0.1], dtype=np.float32)
    assert np.allclose(normalize(lm), normalize(shifted), atol=1e-4)


def test_normalize_scale_invariant():
    lm = _fake_skeleton()
    assert np.allclose(normalize(lm), normalize(lm * 2.5), atol=1e-4)


def test_hip_center_is_origin():
    out = normalize(_fake_skeleton()).reshape(33, 3)
    assert np.allclose((out[23] + out[24]) / 2, 0, atol=1e-5)


def test_mirror_twice_is_identity():
    X = np.random.default_rng(1).random((4, config.WINDOW, config.FEATURES)).astype(np.float32)
    assert np.allclose(mirror_windows(mirror_windows(X)), X)


def test_mirror_swaps_left_right_shoulders():
    X = np.zeros((1, 1, config.FEATURES), np.float32).reshape(1, 1, 33, 3)
    X[0, 0, 11] = [1, 2, 3]
    out = mirror_windows(X.reshape(1, 1, -1)).reshape(1, 1, 33, 3)
    assert np.allclose(out[0, 0, 12], [-1, 2, 3])
