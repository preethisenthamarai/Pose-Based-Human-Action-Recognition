"""Sanity-check the recorded dataset before extraction/training."""
from collections import defaultdict

from . import config


def run():
    print("\nDataset check (data/raw)\n" + "-" * 44)
    total, people = 0, set()
    problems = []
    per_action_people = {}
    for action in config.ACTIONS:
        folder = config.DATA_RAW / action
        vids = [p for p in folder.iterdir()
                if p.suffix.lower() in config.VIDEO_EXTS] if folder.exists() else []
        by_person = defaultdict(int)
        for v in vids:
            key = v.stem.replace("-", "_").split("_")[0]
            by_person[("utd-mhad" if key[3:].isdigit() and int(key[3:]) >= 9000 else "hmdb51")
                      if key.startswith("src") else key] += 1
        people |= set(by_person)
        per_action_people[action] = by_person
        total += len(vids)
        detail = ", ".join(f"{p}: {n}" for p, n in sorted(by_person.items())) or "none"
        print(f"{action:<18} {len(vids):>3} clips   ({detail})")
        if len(vids) < 6:
            problems.append(f"'{action}' has only {len(vids)} clips (minimum 6, aim for 30+).")
        elif len(vids) < 30:
            problems.append(f"'{action}' has {len(vids)} clips - 30+ recommended for stable results.")
    print("-" * 44)
    print(f"Total clips: {total}   People: {len(people)} ({', '.join(sorted(people)) or '-'})")
    own_people = people - {"hmdb51", "utd-mhad"}
    if len(own_people) < 2 and not (people & {"hmdb51", "utd-mhad"}):
        problems.append("Only one person found. Ask a friend to record a few clips too "
                        "(or state this limitation in the README).")
    if (people & {"hmdb51", "utd-mhad"}) and not own_people:
        problems.append("No clips of your own yet. Record 10-15 webcam clips of each action "
                        "(especially standing and sitting) so the live demo works well.")
    if problems:
        print("\nWarnings:")
        for p in problems:
            print("  !", p)
    else:
        print("\nLooks good. Next step:  python main.py extract")
    print()
