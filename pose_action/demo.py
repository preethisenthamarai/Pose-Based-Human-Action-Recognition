"""Step 7: live inference - webcam (or a video file) with skeleton + predicted label."""
import time
from collections import deque

import cv2
import numpy as np
import torch

from . import config
from .features import normalize, results_to_array
from .models import get_device, load_checkpoint

PALETTE = [(80, 200, 80), (255, 160, 40), (60, 200, 255), (200, 90, 220), (70, 70, 235),
           (235, 210, 70), (130, 235, 200), (210, 130, 130), (150, 150, 255)]


def _color(name, actions):
    return PALETTE[actions.index(name) % len(PALETTE)] if name in actions else (255, 255, 255)


def _privacy_canvas(frame):
    """Plain dark background of the same size: hides the person, face and room."""
    return np.full_like(frame, 20)


def _pretty(name):
    return name.replace("_", " ")


def _panel(frame, label, conf, probs, actions, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 24 * len(actions) - 14), (250, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    color = _color(label, actions)
    name = _pretty(label).upper()
    text = name if conf is None else f"{name}  {conf:.0%}"
    cv2.putText(frame, text, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    cv2.putText(frame, f"{fps:.0f} FPS", (w - 110, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (220, 220, 220), 2)
    if probs is not None:
        for i, a in enumerate(actions):
            y = h - 24 * (len(actions) - i) - 2
            cv2.putText(frame, _pretty(a)[:14], (10, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.rectangle(frame, (115, y + 3), (115 + int(120 * probs[i]), y + 15),
                          _color(a, actions), -1)
    return frame


def run(video=None, save=None, camera=0, no_mirror=False, skeleton_only=False):
    try:
        import mediapipe as mp
        mp_pose, mp_draw = mp.solutions.pose, mp.solutions.drawing_utils
    except (ImportError, AttributeError) as e:
        raise SystemExit("MediaPipe problem. Fix:  pip install mediapipe==0.10.14\n" + str(e))

    device = get_device()
    model, actions = load_checkpoint(device=device)
    cap = cv2.VideoCapture(video if video else camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the video source. For the webcam, close other apps "
                         "using it or try  --camera 1")
    is_webcam = video is None
    mirror = is_webcam and not no_mirror          # mirror the DISPLAY only, never the model input

    writer = None
    if save:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        save = save if "/" in save or "\\" in save else str(config.OUTPUT_DIR / save)

    buf = deque(maxlen=config.WINDOW)
    recent = deque(maxlen=config.SMOOTHING)
    missing, last_t, fps = 0, time.time(), 0.0
    print("Demo running. Press ESC or Q in the video window to quit.")

    with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if skeleton_only:                    # privacy mode: keep only the drawn skeleton
                frame = _privacy_canvas(frame)
            label, conf, probs = "collecting...", None, None

            if res.pose_landmarks:
                missing = 0
                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                buf.append(normalize(results_to_array(res.pose_landmarks)))
                if len(buf) == config.WINDOW:
                    x = torch.from_numpy(np.array(buf, dtype=np.float32)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        recent.append(torch.softmax(model(x), dim=1)[0].cpu().numpy())
                    probs = np.mean(recent, axis=0)
                    k = int(probs.argmax())
                    label, conf = actions[k], float(probs[k])
            else:
                missing += 1
                label = "no person detected"
                if missing > 15:
                    buf.clear(); recent.clear()

            if mirror:
                frame = cv2.flip(frame, 1)       # flip BEFORE drawing text so text isn't reversed
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-6)) if fps else 15.0
            last_t = now
            frame = _panel(frame, label, conf, probs, actions, fps)

            if save and writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
            if writer is not None:
                writer.write(frame)

            cv2.imshow("Action Recognition  (ESC / Q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved demo video to {save}")
    cv2.destroyAllWindows()
