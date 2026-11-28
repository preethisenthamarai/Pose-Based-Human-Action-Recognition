"""Step 2: run MediaPipe Pose on every raw video and save normalised keypoints."""
import json

import cv2
import numpy as np

from . import config
from .features import normalize, results_to_array


def _import_mediapipe():
    try:
        import mediapipe as mp
        return mp.solutions.pose
    except (ImportError, AttributeError) as e:
        raise SystemExit(
            "\nMediaPipe is missing or the wrong version is installed.\n"
            "Fix:  pip install mediapipe==0.10.14\n"
            f"(details: {e})\n")


def list_videos():
    vids = []
    for action in config.ACTIONS:
        folder = config.DATA_RAW / action
        if folder.exists():
            vids += [(action, p) for p in sorted(folder.iterdir())
                     if p.suffix.lower() in config.VIDEO_EXTS]
    return vids


def extract_video(path, pose):
    """Returns (array of shape (n_detected, 99), total_frames)."""
    cap = cv2.VideoCapture(str(path))
    frames, total = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        total += 1
        h, w = img.shape[:2]
        scale = config.MAX_SIDE / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            frames.append(normalize(results_to_array(res.pose_landmarks)))
    cap.release()
    return (np.array(frames, dtype=np.float32) if frames
            else np.zeros((0, config.FEATURES), np.float32)), total


def run(force=False):
    mp_pose = _import_mediapipe()
    videos = list_videos()
    if not videos:
        raise SystemExit(
            "\nNo videos found in data/raw/<action>/.\n"
            "Record clips first:  python main.py record --action standing --person p1\n"
            "(or copy phone videos into the folders - see START_HERE.md)\n")

    config.DATA_KEYPOINTS.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary, skipped = [], []
    print(f"Found {len(videos)} videos. Extracting keypoints...\n")

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        for i, (action, path) in enumerate(videos, 1):
            out = config.DATA_KEYPOINTS / f"{action}__{path.stem}.npy"
            if out.exists() and not force:
                print(f"[{i}/{len(videos)}] {action}/{path.name}: already done, skipping")
                continue
            pose.reset() if hasattr(pose, "reset") else None   # fresh tracking per clip
            arr, total = extract_video(path, pose)
            rate = len(arr) / total if total else 0.0
            if len(arr) < config.WINDOW:
                print(f"[{i}/{len(videos)}] {action}/{path.name}: SKIPPED "
                      f"(only {len(arr)} usable frames - body not visible?)")
                skipped.append(str(path.relative_to(config.ROOT)))
                continue
            np.save(out, arr)
            summary.append({"video": f"{action}/{path.name}", "frames": total,
                            "detected": int(len(arr)), "detection_rate": round(rate, 3)})
            print(f"[{i}/{len(videos)}] {action}/{path.name}: {len(arr)}/{total} frames "
                  f"({rate:.0%} detected)")

    (config.RESULTS_DIR / "extraction_summary.json").write_text(
        json.dumps({"processed": summary, "skipped": skipped}, indent=2))
    print(f"\nDone. Processed {len(summary)} videos, skipped {len(skipped)}.")
    if skipped:
        print("Skipped videos (re-record these with your full body visible):")
        for s in skipped:
            print("  -", s)
    print("\nNext step:  python main.py train")
