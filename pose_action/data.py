"""Dataset utilities: leakage-free splitting and sliding-window creation."""
import re

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import config


def list_keypoint_files():
    return sorted(config.DATA_KEYPOINTS.glob("*.npy"))


def parse_name(path):
    """'waving__p1_03.npy' -> ('waving', 'p1', 'p1_03')."""
    action, clip = path.stem.split("__", 1)
    return action, re.split(r"[_\-]", clip)[0], clip


def is_public_clip(path):
    """Clips imported from HMDB51 are named src<id>_<n> (see hmdb51.py)."""
    return parse_name(path)[2].startswith("src")


def public_dataset(path):
    """'HMDB51', 'UTD-MHAD' or None (own recording), from the src id in the file name."""
    m = re.match(r"src(\d+)_", parse_name(path)[2])
    if not m:
        return None
    return "UTD-MHAD" if int(m.group(1)) >= 9000 else "HMDB51"


def group_of(path):
    """Clips that must never be split apart.

    * Own recordings: every video is its own group (split by video).
    * HMDB51 clips: all clips cut from the same source video share a group, so
      near-identical footage can never sit in both train and test.
    """
    action, _, clip = parse_name(path)
    m = re.match(r"(src\d+)_", clip)
    return f"{action}:{m.group(1)}" if m else f"{action}:{clip}"


def make_windows(files, labels, size=config.WINDOW, stride=config.STRIDE):
    """Cut each clip into overlapping windows of `size` frames -> (N, size, 99)."""
    X, y = [], []
    for f, lab in zip(files, labels):
        arr = np.load(f)
        for s in range(0, len(arr) - size + 1, stride):
            X.append(arr[s:s + size])
            y.append(lab)
    if not X:
        return np.zeros((0, size, config.FEATURES), np.float32), np.zeros((0,), np.int64)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def window_sources(files, size=config.WINDOW, stride=config.STRIDE):
    """Data source ('own', 'HMDB51', 'UTD-MHAD') of every window, in make_windows order."""
    out = []
    for f in files:
        n = len(np.load(f, mmap_mode="r"))
        out += [public_dataset(f) or "own"] * len(range(0, n - size + 1, stride))
    return out


def _groups_per_class(labels, groups):
    return min(len({g for g, l in zip(groups, labels) if l == c}) for c in set(labels))


def split_by_group(files, labels, groups, seed=config.SEED):
    """Stratified train/val/test split of whole groups (about 71 / 14 / 14 %)."""
    files = np.array(files, dtype=object)
    labels, groups = np.array(labels), np.array(groups)
    for idx, action in enumerate(config.ACTIONS):
        n = len(set(groups[labels == idx]))
        if n < 6:
            raise SystemExit(
                f"\nNot enough videos for '{action}': found {n}, need at least 6 "
                f"(30+ recommended).\nAdd clips, then run:  python main.py extract\n")

    n_test = int(np.clip(_groups_per_class(labels, groups), 2, 7))
    rest, test = next(StratifiedGroupKFold(n_test, shuffle=True, random_state=seed)
                      .split(files, labels, groups))
    n_val = int(np.clip(_groups_per_class(labels[rest], groups[rest]), 2, 6))
    tr, va = next(StratifiedGroupKFold(n_val, shuffle=True, random_state=seed)
                  .split(files[rest], labels[rest], groups[rest]))
    tr, va = rest[tr], rest[va]
    return [(list(files[i]), list(labels[i])) for i in (tr, va, test)]


def load_splits():
    """Returns ((Xtr,ytr),(Xva,yva),(Xte,yte)), plus a dict of dataset statistics."""
    files = list_keypoint_files()
    if not files:
        raise SystemExit("\nNo keypoint files found in data/keypoints.\n"
                         "Run:  python main.py extract\n")
    labels = [config.ACTIONS.index(parse_name(f)[0]) for f in files]
    groups = [group_of(f) for f in files]
    (tr_f, tr_y), (va_f, va_y), (te_f, te_y) = split_by_group(files, labels, groups)

    # Safety checks: no video and no group may appear in two splits
    sets = [set(tr_f), set(va_f), set(te_f)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), \
        "Data leakage: a video appears in more than one split"
    gsets = [{group_of(f) for f in s} for s in sets]
    assert not (gsets[0] & gsets[1] or gsets[0] & gsets[2] or gsets[1] & gsets[2]), \
        "Data leakage: a source video appears in more than one split"

    train, val, test = make_windows(tr_f, tr_y), make_windows(va_f, va_y), make_windows(te_f, te_y)

    kinds = [public_dataset(f) for f in files]
    own = [f for f, k in zip(files, kinds) if k is None]
    stats = {
        "videos_total": len(files),
        "videos_own": len(own),
        "videos_hmdb51": kinds.count("HMDB51"),
        "videos_utd": kinds.count("UTD-MHAD"),
        "people": sorted({parse_name(f)[1] for f in own}),
        "videos_per_action": {a: int(sum(1 for l in labels if l == i))
                              for i, a in enumerate(config.ACTIONS)},
        "videos_split": {"train": len(tr_f), "val": len(va_f), "test": len(te_f)},
        "windows_split": {"train": int(len(train[0])), "val": int(len(val[0])),
                          "test": int(len(test[0]))},
        "test_window_sources": window_sources(te_f),
    }
    return train, val, test, stats
