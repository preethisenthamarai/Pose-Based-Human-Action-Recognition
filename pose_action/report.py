"""Fill the README results/demo sections automatically from results/metrics.json."""
import json
import re

from . import config

README = config.ROOT / "README.md"


def _replace(text, tag, body):
    pat = re.compile(rf"(<!-- {tag}:START -->)(.*?)(<!-- {tag}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"README.md is missing the <!-- {tag}:START/END --> markers.")
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def _conf_lines(model_name, confs):
    if not confs:
        return f"- **{model_name}:** no misclassifications on the test set."
    items = "; ".join(f"*{c['true']}* predicted as *{c['predicted']}* ({c['count']}x)"
                      for c in confs)
    return f"- **{model_name}:** {items}"


def run():
    mpath = config.RESULTS_DIR / "metrics.json"
    if not mpath.exists():
        raise SystemExit("No results yet. Run training first:  python main.py train")
    m = json.loads(mpath.read_text())
    d, b, l, s = m["dataset"], m["baseline"], m["lstm"], m["settings"]

    per_action = ", ".join(f"{a}: {n}" for a, n in d["videos_per_action"].items())
    data_md = (
        f"- **Clips:** {d['videos_total']} total ({per_action})\n"
        f"- **Sources:** {d['videos_hmdb51']} clips from HMDB51, "
        f"{d.get('videos_utd', 0)} from UTD-MHAD, "
        f"{d['videos_own']} own recordings"
        f" ({len(d['people'])} people: {', '.join(d['people']) or 'none'})\n"
        f"- **Split (by video / source video):** train {d['videos_split']['train']} / "
        f"val {d['videos_split']['val']} / test {d['videos_split']['test']} videos\n"
        f"- **Windows ({s['window']} frames, stride {s['stride']}):** "
        f"train {d['windows_split']['train']} / val {d['windows_split']['val']} / "
        f"test {d['windows_split']['test']}"
    )

    rows = "\n".join(
        f"| {a} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1-score']:.2f} | {int(v['support'])} |"
        for a, v in l["per_class"].items())
    results_md = (
        "Evaluated on held-out **test videos** that were never seen in training or model selection. "
        "This historical `train` run mirrors training windows before fitting both models; "
        "the separate PoseShift ablation below reports its own no-augmentation condition.\n\n"
        "| Model | Test accuracy | Macro-F1 |\n|---|---|---|\n"
        f"| Baseline: logistic regression (flattened window) | {b['accuracy']:.1%} | {b['macro_f1']:.3f} |\n"
        f"| **LSTM** (2 layers, hidden {s['hidden']}, dropout {s['dropout']}) | "
        f"**{l['accuracy']:.1%}** | **{l['macro_f1']:.3f}** |\n\n"
        "Per-class results for the LSTM:\n\n"
        "| Action | Precision | Recall | F1 | Test windows |\n|---|---|---|---|---|\n"
        f"{rows}\n\n"
        "Confusion matrices:\n\n"
        "| Baseline | LSTM |\n|---|---|\n"
        "| ![baseline](results/confusion_matrix_baseline.png) | "
        "![lstm](results/confusion_matrix_lstm.png) |\n\n"
        "**Most confused action pairs**\n\n"
        f"{_conf_lines('LSTM', l['top_confusions'])}\n"
        f"{_conf_lines('Baseline', b['top_confusions'])}\n\n"
        "![training curves](results/training_curves.png)"
    )

    bs = l.get("by_source", {})
    src_md = ""
    if bs:
        src_rows = "\n".join(f"| {k} | {v['windows']} | {v['accuracy']:.1%} |"
                             for k, v in bs.items())
        src_md = ("LSTM accuracy by data source (test windows; small groups are noisy):\n\n"
                  "| Source | Windows | Accuracy |\n|---|---|---|\n" + src_rows + "\n\n")
    results_md = results_md.replace("Confusion matrices:", src_md + "Confusion matrices:")

    gif = config.DOCS_DIR / "demo.gif"
    demo_md = ("![Live demo](docs/demo.gif)" if gif.exists() else
               "_Demo GIF not generated yet._")

    text = README.read_text(encoding="utf-8")
    text = _replace(text, "DATA", data_md)
    text = _replace(text, "RESULTS", results_md)
    text = _replace(text, "DEMO", demo_md)
    README.write_text(text, encoding="utf-8")
    print("README.md updated with your dataset statistics, results and demo.")
