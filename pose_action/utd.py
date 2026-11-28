"""Import matching actions from the public UTD-MHAD dataset into data/raw/.

UTD-MHAD (Chen, Jafari, Kehtarnavaz, ICIP 2015): 8 subjects x 27 actions x 4 trials,
recorded with a Kinect camera in a fixed indoor setting. Only the RGB videos are used
(RGB.zip, ~1.15 GB). Files are named  a<action>_s<subject>_t<trial>_color.avi.

Actions used here:
    a3  right hand wave     -> waving
    a4  two hand front clap -> clapping
    a13 front boxing        -> punching_kicking
    a23 walking in place    -> walking     (note: in place, not across the room)

Clips of the same subject and action share one group id (src90<subject>), so the
four trials of a person are never split between train and test.
"""
import re
import shutil
from collections import defaultdict
from pathlib import Path

from . import config

ACTION_MAP = {3: "waving", 4: "clapping", 13: "punching_kicking", 23: "walking"}
NAME = re.compile(r"a(\d+)_s(\d+)_t(\d+)", re.I)
UTD_ID_BASE = 9000          # src ids >= 9000 mean UTD-MHAD (HMDB51 ids stay below)


def run(src):
    src = Path(src)
    if not src.exists():
        raise SystemExit(f"\nFolder not found: {src}\n"
                         "Point --src at the folder where you extracted RGB.zip "
                         "(it contains files like a3_s1_t1_color.avi).\n")
    found = {}
    for f in src.rglob("*"):
        if f.suffix.lower() not in (".avi", ".mp4") or "depth" in f.name.lower():
            continue
        m = NAME.search(f.name)
        if m and int(m[1]) in ACTION_MAP:
            found[(int(m[1]), int(m[2]), int(m[3]))] = f      # de-duplicates repeats
    if not found:
        raise SystemExit("\nNo UTD-MHAD RGB videos found (files like a3_s1_t1_color.avi).\n"
                         "Extract RGB.zip first, then pass that folder to --src.\n")

    copied = defaultdict(int)
    for (a, s, t), f in sorted(found.items()):
        action = ACTION_MAP[a]
        out = config.DATA_RAW / action
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out / f"src{UTD_ID_BASE + s:04d}_{t:02d}{f.suffix.lower()}")
        copied[action] += 1
    print("Imported UTD-MHAD clips:")
    for action in config.ACTIONS:
        if copied[action]:
            print(f"  {action:<18} {copied[action]} clips")
    print(f"\nDone. {sum(copied.values())} clips copied into data/raw/.")
    print("Next:  python main.py check")
