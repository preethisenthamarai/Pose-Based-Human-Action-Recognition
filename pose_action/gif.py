"""Convert a demo video (mp4) into a small GIF for the README."""
import cv2
from PIL import Image

from . import config


def run(src=None, dst=None, width=480, fps=10, max_seconds=30):
    src = src or str(config.OUTPUT_DIR / "demo.mp4")
    dst = dst or str(config.DOCS_DIR / "demo.gif")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {src}.\nCreate a demo video first, e.g.:\n"
                         "  python main.py demo --save demo.mp4")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    step = max(int(round(src_fps / fps)), 1)
    frames, i = [], 0
    while len(frames) < fps * max_seconds:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = f.shape[:2]
            f = cv2.resize(f, (width, int(h * width / w)))
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        i += 1
    cap.release()
    if not frames:
        raise SystemExit("The video had no frames.")
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    frames[0].save(dst, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0, optimize=True)
    print(f"Saved GIF with {len(frames)} frames to {dst}")
    print("Next step:  python main.py report")
