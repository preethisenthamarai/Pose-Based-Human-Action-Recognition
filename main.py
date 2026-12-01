"""Command-line entry point.

Usage:
    python main.py prepare-hmdb51 --src <folder> # import public HMDB51 clips
    python main.py prepare-utd --src <folder>    # import public UTD-MHAD clips
    python main.py check                         # inspect recorded data
    python main.py record --action waving --person p1
    python main.py record --action all --person p1   # every action in turn
    python main.py extract                       # videos -> keypoints
    python main.py train                         # baseline + LSTM + evaluation
    python main.py analyze                      # PoseShift model/augmentation comparison
    python main.py report                        # fill README with your results
    python main.py demo                          # live webcam inference
    python main.py gif                           # outputs/demo.mp4 -> docs/demo.gif
    python main.py all                           # extract + train + report
"""
import argparse

from pose_action import config


def main():
    p = argparse.ArgumentParser(description="Pose-based human action recognition")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="count recorded clips per action/person")

    u = sub.add_parser("prepare-utd", help="import matching actions from the UTD-MHAD dataset")
    u.add_argument("--src", required=True, help="folder where RGB.zip was extracted")

    h = sub.add_parser("prepare-hmdb51", help="import matching actions from the HMDB51 dataset")
    h.add_argument("--src", required=True, help="folder containing the extracted HMDB51 classes")
    h.add_argument("--per-class", type=int, default=100, help="max clips per action (default 100)")

    r = sub.add_parser("record", help="record training clips with the webcam")
    r.add_argument("--action", required=True, choices=config.ACTIONS + ["all"],
                   help="one action, or 'all' to go through every action")
    r.add_argument("--person", default="p1", help="person id, e.g. p1, p2 (default p1)")
    r.add_argument("--clips", type=int, default=30, help="how many clips (default 30)")
    r.add_argument("--seconds", type=float, default=4.0, help="clip length (default 4)")
    r.add_argument("--camera", type=int, default=0)

    e = sub.add_parser("extract", help="extract + normalise MediaPipe keypoints")
    e.add_argument("--force", action="store_true", help="re-extract existing files")

    t = sub.add_parser("train", help="train baseline + LSTM and evaluate")
    t.add_argument("--epochs", type=int, default=config.EPOCHS)

    experiment = sub.add_parser("analyze", help="run the reproducible PoseShift comparison")
    experiment.add_argument("--epochs", type=int, default=config.EPOCHS,
                            help=f"maximum neural-model epochs (default {config.EPOCHS})")

    sub.add_parser("report", help="write dataset/results/demo into README.md")

    d = sub.add_parser("demo", help="live inference with skeleton + label")
    d.add_argument("--video", help="run on a video file instead of the webcam")
    d.add_argument("--save", help="save the annotated output, e.g. demo.mp4")
    d.add_argument("--camera", type=int, default=0)
    d.add_argument("--no-mirror", action="store_true", help="do not mirror the webcam view")
    d.add_argument("--skeleton-only", action="store_true",
                   help="draw the skeleton on a plain background (hides your face and room)")

    g = sub.add_parser("gif", help="convert outputs/demo.mp4 to docs/demo.gif")
    g.add_argument("--input")
    g.add_argument("--output")

    sub.add_parser("all", help="extract + train + report")

    a = p.parse_args()

    # Imports are lazy so that e.g. `check` works even before heavy libraries load.
    if a.cmd == "check":
        from pose_action import check; check.run()
    elif a.cmd == "prepare-utd":
        from pose_action import utd; utd.run(a.src)
    elif a.cmd == "prepare-hmdb51":
        from pose_action import hmdb51; hmdb51.run(a.src, a.per_class)
    elif a.cmd == "record":
        from pose_action import record
        if a.action == "all":
            record.run_all(a.person, a.clips, a.seconds, a.camera)
        else:
            record.run(a.action, a.person, a.clips, a.seconds, a.camera)
    elif a.cmd == "extract":
        from pose_action import extract; extract.run(force=a.force)
    elif a.cmd == "train":
        from pose_action import train; train.run(epochs=a.epochs)
    elif a.cmd == "analyze":
        from pose_action import analysis; analysis.run(epochs=a.epochs)
    elif a.cmd == "report":
        from pose_action import report; report.run()
    elif a.cmd == "demo":
        from pose_action import demo
        demo.run(video=a.video, save=a.save, camera=a.camera, no_mirror=a.no_mirror,
                 skeleton_only=a.skeleton_only)
    elif a.cmd == "gif":
        from pose_action import gif; gif.run(a.input, a.output)
    elif a.cmd == "all":
        from pose_action import extract, train, report
        extract.run(); train.run(); report.run()


if __name__ == "__main__":
    main()
