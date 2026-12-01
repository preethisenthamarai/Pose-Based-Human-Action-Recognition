"""Step 2: run MediaPipe Pose on every raw video and save normalised keypoints."""
import json
import re

import cv2
import numpy as np

from . import config
from .features import (
    L_SHOULDER, R_SHOULDER, normalize, results_to_array, results_to_visibility,
)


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
    """Return pose features, frame count, and detection-quality metadata."""
    cap = cv2.VideoCapture(str(path))
    frames, visibility, shoulder_widths, total = [], [], [], 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
            landmarks = results_to_array(res.pose_landmarks)
            frames.append(normalize(landmarks))
            visibility.append(results_to_visibility(res.pose_landmarks))
            shoulder_widths.append(float(np.linalg.norm(
                landmarks[L_SHOULDER][:2] - landmarks[R_SHOULDER][:2])))
    cap.release()
    detected = len(frames)
    low_confidence = int(np.count_nonzero(np.asarray(visibility) < 0.5))
    observations = detected * config.NUM_LANDMARKS
    quality = {
        "fps": float(fps) if fps > 0 else None,
        "width": width or None,
        "height": height or None,
        "duration_seconds": total / fps if fps > 0 else None,
        "low_confidence_landmarks": low_confidence,
        "landmark_observations": observations,
        "low_confidence_landmark_rate": (
            low_confidence / observations if observations else None),
        "median_shoulder_width_fraction": (
            float(np.median(shoulder_widths)) if shoulder_widths else None),
    }
    array = (np.array(frames, dtype=np.float32) if frames
             else np.zeros((0, config.FEATURES), np.float32))
    return array, total, quality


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
    summary, quality_summary, skipped = [], [], []
    summary_path = config.RESULTS_DIR / "extraction_summary.json"
    previous_processed, previous_quality = {}, {}
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        for record in previous.get("processed", []):
            previous_processed[_video_key(record.get("video", ""))] = record
        for record in previous.get("quality", previous.get("processed", [])):
            previous_quality[_video_key(record.get("video", ""))] = record
    print(f"Found {len(videos)} videos. Extracting keypoints...\n")

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        for i, (action, path) in enumerate(videos, 1):
            out = config.DATA_KEYPOINTS / f"{action}__{path.stem}.npy"
            if out.exists() and not force:
                print(f"[{i}/{len(videos)}] {action}/{path.name}: already done, skipping")
                key = _video_key(f"{action}/{path.name}")
                record = previous_quality.get(key)
                if record:
                    quality_summary.append(record)
                processed_record = previous_processed.get(key)
                if processed_record:
                    summary.append(processed_record)
                continue
            pose.reset() if hasattr(pose, "reset") else None   # fresh tracking per clip
            arr, total, quality = extract_video(path, pose)
            rate = len(arr) / total if total else 0.0
            record = {"video": f"{action}/{path.name}", "frames": total,
                      "detected": int(len(arr)), "detection_rate": round(rate, 3),
                      "usable": len(arr) >= config.WINDOW, **quality}
            quality_summary.append(record)
            if len(arr) < config.WINDOW:
                print(f"[{i}/{len(videos)}] {action}/{path.name}: SKIPPED "
                      f"(only {len(arr)} usable frames - body not visible?)")
                skipped.append(str(path.relative_to(config.ROOT)))
                continue
            np.save(out, arr)
            summary.append(record)
            print(f"[{i}/{len(videos)}] {action}/{path.name}: {len(arr)}/{total} frames "
                  f"({rate:.0%} detected)")

    summary_path.write_text(
        json.dumps({"processed": summary, "quality": quality_summary,
                    "skipped": skipped}, indent=2))
    print(f"\nDone. Processed {len(summary)} videos, skipped {len(skipped)}.")
    if skipped:
        print("Skipped videos (re-record these with your full body visible):")
        for s in skipped:
            print("  -", s)
    print("\nNext step:  python main.py train")


def _video_key(video):
    return re.sub(r"[\\/]+", "/", str(video)).lower()
