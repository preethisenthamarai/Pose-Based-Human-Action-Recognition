"""Record training clips straight from your webcam (no phone transfer needed)."""
import time

import cv2

from . import config


def _next_index(folder, person):
    existing = [p for p in folder.iterdir()
                if p.stem.startswith(f"{person}_")] if folder.exists() else []
    return len(existing) + 1


def run(action, person="p1", clips=30, seconds=4.0, camera=0):
    if action not in config.ACTIONS:
        raise SystemExit(f"Unknown action '{action}'. Choose one of: {', '.join(config.ACTIONS)}")
    folder = config.DATA_RAW / action
    folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Close other apps using it, "
                         "or try  --camera 1")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 10 <= fps <= 60 else 30.0

    idx = _next_index(folder, person)
    done = 0
    print(f"\nRecording '{action}' clips for person '{person}'.")
    print("Window controls:  SPACE = record one clip   |   Q or ESC = finish\n")

    while done < clips:
        # ---- live preview, wait for SPACE ----
        key = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            view = cv2.flip(frame, 1)                       # mirror preview (more natural)
            cv2.putText(view, f"{action.upper()}  clip {done + 1}/{clips}  ({person})",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(view, "SPACE = record   Q = quit", (15, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Record clips", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (32, ord("q"), 27):
                break
        if key != 32:
            break

        # ---- 3-2-1 countdown ----
        t0 = time.time()
        while time.time() - t0 < 3:
            ok, frame = cap.read()
            if not ok:
                break
            view = cv2.flip(frame, 1)
            n = 3 - int(time.time() - t0)
            cv2.putText(view, str(n), (w // 2 - 30, h // 2 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 8)
            cv2.imshow("Record clips", view)
            cv2.waitKey(1)

        # ---- record (raw, un-mirrored frames are saved) ----
        path = folder / f"{person}_{idx:02d}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        t0 = time.time()
        while time.time() - t0 < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            view = cv2.flip(frame, 1)
            cv2.circle(view, (w - 30, 30), 12, (0, 0, 255), -1)
            cv2.putText(view, f"REC {seconds - (time.time() - t0):.1f}s", (w - 170, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Record clips", view)
            cv2.waitKey(1)
        writer.release()
        print(f"saved {path.relative_to(config.ROOT)}")
        idx += 1
        done += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinished: {done} new clip(s) for '{action}'.")


def run_all(person="p1", clips=30, seconds=4.0, camera=0):
    """Record every action one after another for one person."""
    print(f"\nRecording ALL {len(config.ACTIONS)} actions for person '{person}' "
          f"({clips} clips each).")
    for i, action in enumerate(config.ACTIONS, 1):
        print(f"\n=== Action {i}/{len(config.ACTIONS)}: {action.upper()} ===")
        input("Get ready, then press ENTER here in the terminal to open the camera... ")
        run(action, person, clips, seconds, camera)
    print("\nAll actions recorded. Next:  python main.py check")
