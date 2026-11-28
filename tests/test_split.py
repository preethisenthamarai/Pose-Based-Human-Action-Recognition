import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose_action import config, data


def test_no_video_in_two_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_KEYPOINTS", tmp_path)
    rng = np.random.default_rng(0)
    for a in config.ACTIONS:
        for i in range(10):
            np.save(tmp_path / f"{a}__p{i % 3 + 1}_{i:02d}.npy",
                    rng.random((60, config.FEATURES)).astype(np.float32))
    train, val, test, stats = data.load_splits()
    assert train[0].shape[1:] == (config.WINDOW, config.FEATURES)
    assert sum(stats["videos_split"].values()) == stats["videos_total"] == 10 * len(config.ACTIONS)
    assert min(len(train[0]), len(val[0]), len(test[0])) > 0


def test_same_source_never_split(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_KEYPOINTS", tmp_path)
    rng = np.random.default_rng(0)
    for a in config.ACTIONS:
        for src in range(1, 13):                  # 12 source videos, 3 clips each
            for k in range(3):
                np.save(tmp_path / f"{a}__src{src:04d}_{k:02d}.npy",
                        rng.random((60, config.FEATURES)).astype(np.float32))
    files = data.list_keypoint_files()
    labels = [config.ACTIONS.index(data.parse_name(f)[0]) for f in files]
    groups = [data.group_of(f) for f in files]
    parts = data.split_by_group(files, labels, groups)
    gsets = [{data.group_of(f) for f in p[0]} for p in parts]
    assert not (gsets[0] & gsets[1] or gsets[0] & gsets[2] or gsets[1] & gsets[2])
    assert all(len(p[0]) > 0 for p in parts)
