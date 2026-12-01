import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose_action import config
from pose_action.analysis import _augment, _metric_pack
from pose_action.features import mirror_windows
from pose_action.models import Conv1DNet, LinearWindowNet, load_checkpoint, save_checkpoint


def test_augmentation_ablation_keeps_original_and_adds_one_copy():
    X = np.random.default_rng(4).normal(
        size=(3, config.WINDOW, config.FEATURES)).astype(np.float32)
    labels = np.array([0, 1, 2])

    for kind in ("flip", "rotation", "scaling", "noise"):
        augmented, augmented_labels = _augment(X, labels, kind, seed=7)
        assert augmented.shape == (2 * len(X), config.WINDOW, config.FEATURES)
        assert augmented_labels.tolist() == labels.tolist() * 2
        assert np.array_equal(augmented[:len(X)], X)
        assert np.isfinite(augmented).all()


def test_flip_ablation_uses_left_right_aware_mirroring():
    X = np.random.default_rng(9).normal(
        size=(2, config.WINDOW, config.FEATURES)).astype(np.float32)
    augmented, _ = _augment(X, np.array([0, 1]), "flip", seed=1)

    assert np.allclose(augmented[len(X):], mirror_windows(X))


def test_rotation_and_scaling_ablations_are_reproducible():
    X = np.ones((2, config.WINDOW, config.FEATURES), dtype=np.float32)
    labels = np.array([0, 1])

    for kind in ("rotation", "scaling", "noise"):
        first, _ = _augment(X, labels, kind, seed=11)
        second, _ = _augment(X, labels, kind, seed=11)
        assert np.array_equal(first, second)


def test_demo_checkpoint_loader_supports_cnn_and_logistic_models(tmp_path):
    examples = torch.zeros((2, config.WINDOW, config.FEATURES))

    cnn_path = tmp_path / "cnn.pt"
    save_checkpoint(Conv1DNet(), path=cnn_path, model_type="cnn")
    cnn, _ = load_checkpoint(cnn_path, device=torch.device("cpu"))
    assert cnn(examples).shape == (2, len(config.ACTIONS))

    feature_count = config.WINDOW * config.FEATURES
    linear_path = tmp_path / "linear.pt"
    extra = {
        "mean": np.zeros(feature_count).tolist(),
        "scale": np.ones(feature_count).tolist(),
        "coefficients": np.zeros((len(config.ACTIONS), feature_count)).tolist(),
        "intercept": np.zeros(len(config.ACTIONS)).tolist(),
    }
    save_checkpoint(
        LinearWindowNet(extra["mean"], extra["scale"], extra["coefficients"],
                        extra["intercept"]),
        path=linear_path, model_type="linear", extra=extra)
    linear, _ = load_checkpoint(linear_path, device=torch.device("cpu"))
    assert linear(examples).shape == (2, len(config.ACTIONS))


def test_save_checkpoint_uses_current_configured_path(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "configured.pt"
    monkeypatch.setattr(config, "MODEL_PATH", checkpoint_path)

    save_checkpoint(Conv1DNet(), model_type="cnn")

    assert checkpoint_path.exists()


def test_source_macro_f1_ignores_classes_without_test_support():
    labels = np.array([0, 1])
    metrics = _metric_pack(labels, labels)

    assert metrics["macro_f1"] == 1.0
    absent = metrics["per_class"]["punching_kicking"]
    assert absent["support"] == 0
    assert absent["precision"] is None
    assert absent["recall"] is None
    assert absent["f1-score"] is None
