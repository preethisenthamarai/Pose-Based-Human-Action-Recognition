"""Keypoint feature engineering: normalisation and mirror augmentation."""
import numpy as np

from .config import NUM_LANDMARKS

# MediaPipe Pose landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24

# Left/right landmark pairs, used when mirroring a skeleton horizontally.
_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
          (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
          (27, 28), (29, 30), (31, 32)]
_SWAP = np.arange(NUM_LANDMARKS)
for _a, _b in _PAIRS:
    _SWAP[_a], _SWAP[_b] = _b, _a


def normalize(landmarks: np.ndarray) -> np.ndarray:
    """Make a skeleton independent of position in the image and distance to camera.

    1. Subtract the hip centre   -> position invariance
    2. Divide by shoulder width  -> scale invariance

    Args:
        landmarks: array of shape (33, 3) with MediaPipe x, y, z values.
    Returns:
        Flat float32 array of 99 numbers.
    """
    lm = np.asarray(landmarks, dtype=np.float32)
    hip_center = (lm[L_HIP] + lm[R_HIP]) / 2.0
    shoulder_width = np.linalg.norm(lm[L_SHOULDER][:2] - lm[R_SHOULDER][:2])
    shoulder_width = max(float(shoulder_width), 1e-3)
    return ((lm - hip_center) / shoulder_width).astype(np.float32).reshape(-1)


def results_to_array(pose_landmarks) -> np.ndarray:
    """Convert a MediaPipe `pose_landmarks` object to a (33, 3) array."""
    return np.array([[p.x, p.y, p.z] for p in pose_landmarks.landmark], dtype=np.float32)


def results_to_visibility(pose_landmarks) -> np.ndarray:
    """Return MediaPipe visibility for each landmark in a detected frame."""
    return np.array([p.visibility for p in pose_landmarks.landmark], dtype=np.float32)


def mirror_windows(X: np.ndarray) -> np.ndarray:
    """Horizontally mirror windows of shape (N, T, 99).

    Flips the sign of x and swaps left/right landmarks, producing a physically
    plausible skeleton of the same action seen in a mirror.
    """
    n, t, _ = X.shape
    out = X.reshape(n, t, NUM_LANDMARKS, 3).copy()
    out[..., 0] *= -1.0
    out = out[:, :, _SWAP, :]
    return out.reshape(n, t, NUM_LANDMARKS * 3)
