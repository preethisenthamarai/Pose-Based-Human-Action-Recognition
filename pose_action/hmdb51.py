"""Import the matching actions from the public HMDB51 dataset into data/raw/.

HMDB51 (Kuehne et al., ICCV 2011) has ~7,000 labelled clips in 51 classes, organised
as  <root>/<class>/<clip>.avi.  Only the classes that match this project are used:

    stand -> standing      sit  -> sitting     wave -> waving     walk -> walking
    clap  -> clapping      jump -> jumping     punch + kick -> punching_kicking

File names carry metadata, e.g.  <source>_clap_u_nm_np1_fr_goo_0.avi :
    body part   h=head u=upper body l=lower body f=full body
    camera      cm=moving   nm=static
    people      np1 / np2 / np3
    quality     bad / med / goo
Clips are filtered with these tags (full body, one person, static camera, not bad
quality), relaxing the filter step by step if a class would end up too small.
Clips cut from the same source video get the same group id, so the train/test split
keeps them together (see data.group_of).
"""
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import config

CLASS_MAP = {
    "stand": "standing", "sit": "sitting", "wave": "waving", "walk": "walking",
    "clap": "clapping", "jump": "jumping", "punch": "punching_kicking",
    "kick": "punching_kicking",
}

TAIL = re.compile(r"_(?P<body>[hulf])_(?P<cam>cm|nm)_(?P<np>np\d)_(?P<view>fr|ba|le|ri)"
                  r"_(?P<q>bad|med|goo)_(?P<n>\d+)$", re.I)

# progressively looser filters:
# (allowed body parts, require static camera, require 1 person, allow bad quality)
LEVELS = [("f", True, True, False), ("f", False, True, False), ("f", False, False, False),
          ("fu", False, False, False), ("fu", False, False, True)]


def parse_clip(path, cls):
    """Returns dict(meta) or None. `source` identifies the original video."""
    stem = path.stem
    m = TAIL.search(stem)
    if m:
        body, cam, npeople, q = (m["body"].lower(), m["cam"].lower(), m["np"].lower(),
                                 m["q"].lower())
        rest = stem[:m.start()]
    else:                                   # unknown naming -> no filtering possible
        body, cam, npeople, q, rest = "f", "nm", "np1", "med", stem
    rest = re.sub(rf"_{re.escape(cls)}$", "", rest, flags=re.I) if rest.lower().endswith(
        "_" + cls) else rest.rsplit("_", 1)[0] if "_" in rest else rest
    return {"path": path, "body": body, "cam": cam, "np": npeople, "q": q,
            "source": re.sub(r"[^a-z0-9]+", "", rest.lower()) or "unknown"}


def _passes(meta, level):
    bodies, need_static, need_one, allow_bad = LEVELS[level]
    return ((allow_bad or meta["q"] != "bad") and meta["body"] in bodies
            and (not need_static or meta["cam"] == "nm")
            and (not need_one or meta["np"] == "np1"))


def _clean_previous_import():
    """Remove clips/keypoints of an earlier HMDB51 import so re-running never duplicates."""
    pat = re.compile(r"src(\d+)_")
    for action in config.ACTIONS:
        d = config.DATA_RAW / action
        if d.exists():
            for f in d.iterdir():
                m = pat.match(f.name)
                if m and int(m.group(1)) < 9000:
                    f.unlink()
    if config.DATA_KEYPOINTS.exists():
        for f in config.DATA_KEYPOINTS.glob("*.npy"):
            m = pat.match(f.stem.split("__", 1)[-1])
            if m and int(m.group(1)) < 9000:
                f.unlink()


def run(src, per_class=100, seed=config.SEED):
    src = Path(src)
    if not src.exists():
        raise SystemExit(f"\nFolder not found: {src}\n"
                         "Point --src at the extracted HMDB51 folder (it contains folders "
                         "like clap/, jump/, walk/ ...).\n")
    clips, seen = defaultdict(list), set()        # project action -> list of meta dicts
    for cls in CLASS_MAP:
        for d in sorted(src.rglob(cls)):
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.suffix.lower() not in (".avi", ".mp4", ".mov"):
                    continue
                key = (cls, f.name.lower())       # the same video found twice is used once
                if key in seen:
                    continue
                seen.add(key)
                meta = parse_clip(f, cls)
                meta["cls"] = cls
                clips[CLASS_MAP[cls]].append(meta)
    if not clips:
        raise SystemExit(
            "\nNo HMDB51 class folders found (clap, jump, kick, punch, sit, stand, walk, wave).\n"
            "Make sure the archive is fully extracted: if you see .rar files such as "
            "clap.rar, extract those too.\n")

    _clean_previous_import()
    rng = random.Random(seed)
    source_ids, copied = {}, defaultdict(int)
    print(f"Selecting up to {per_class} clips per action from {src}\n")
    for action in config.ACTIONS:
        pool = clips.get(action, [])
        if not pool:
            print(f"{action:<18} not in HMDB51 - record this one yourself.")
            continue
        chosen, level = [], 0
        for level in range(len(LEVELS)):           # strictest filter that gives enough clips
            chosen = [m for m in pool if _passes(m, level)]
            if len(chosen) >= per_class:
                break
        rng.shuffle(chosen)
        chosen = chosen[:per_class]
        out_dir = config.DATA_RAW / action
        out_dir.mkdir(parents=True, exist_ok=True)
        counters = defaultdict(int)
        for m in chosen:
            sid = source_ids.setdefault(m["source"], len(source_ids) + 1)
            assert sid < 9000, "too many HMDB51 source ids"
            counters[sid] += 1
            dst = out_dir / f"src{sid:04d}_{counters[sid]:02d}{m['path'].suffix.lower()}"
            shutil.copy2(m["path"], dst)
            copied[action] += 1
        print(f"{action:<18} copied {len(chosen):>3} of {len(pool):>3} unique clips "
              f"(filter level {level + 1}/{len(LEVELS)})")
        if len(chosen) < per_class:
            body = Counter(m["body"] for m in pool)
            print(f"   note: only {len(chosen)} usable. In this class: full body {body['f']}, "
                  f"upper body {body['u']}, lower body {body['l']}, head only {body['h']}; "
                  f"bad quality {sum(m['q'] == 'bad' for m in pool)}. "
                  f"Record some of your own clips for this action.")

    print(f"\nDone. {sum(copied.values())} clips copied into data/raw/.")
    print("Next steps:\n  1) record a few clips of your own (see START_HERE.md)\n"
          "  2) python main.py check\n  3) python main.py all")
