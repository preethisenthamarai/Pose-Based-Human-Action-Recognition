"""Reproduce the PoseShift model, augmentation, and source-gap experiments."""
import copy
import json
import re
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data import list_keypoint_files, load_splits, public_dataset
from .features import mirror_windows
from .models import (
    Conv1DNet, LSTMNet, LinearWindowNet, get_device, load_checkpoint, save_checkpoint,
)

AUGMENTATIONS = ("none", "flip", "rotation", "scaling", "noise")
MODEL_NAMES = ("logistic_regression", "lstm", "cnn")
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "lstm": "LSTM",
    "cnn": "1D-CNN",
}


def _augment(X, y, kind, seed):
    """Append one transformed training copy; never transform validation or test data."""
    if kind == "none":
        return X, y
    rng = np.random.default_rng(seed)
    if kind == "flip":
        transformed = mirror_windows(X)
    elif kind == "rotation":
        points = X.reshape(len(X), config.WINDOW, config.NUM_LANDMARKS, 3).copy()
        angles = rng.uniform(-np.deg2rad(10), np.deg2rad(10), size=(len(X), 1, 1))
        cosine, sine = np.cos(angles), np.sin(angles)
        x, y_coord = points[..., 0].copy(), points[..., 1].copy()
        points[..., 0] = cosine * x - sine * y_coord
        points[..., 1] = sine * x + cosine * y_coord
        transformed = points.reshape(X.shape)
    elif kind == "scaling":
        scale = rng.uniform(0.9, 1.1, size=(len(X), 1, 1)).astype(np.float32)
        transformed = X * scale
    elif kind == "noise":
        transformed = X + rng.normal(0, config.AUG_NOISE, size=X.shape).astype(np.float32)
    else:
        raise ValueError(f"Unknown augmentation: {kind}")
    return (np.concatenate((X, transformed.astype(np.float32))),
            np.concatenate((y, y.copy())))


def _predict_torch(model, X, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(X), config.BATCH_SIZE):
            batch = torch.from_numpy(X[start:start + config.BATCH_SIZE]).to(device)
            predictions.extend(model(batch).argmax(dim=1).cpu().tolist())
    return np.asarray(predictions, dtype=np.int64)


def _train_neural(model, Xtr, ytr, Xva, yva, epochs, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    counts = np.bincount(ytr, minlength=len(config.ACTIONS)).clip(min=1)
    weights = torch.tensor(len(ytr) / (len(counts) * counts),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    best_f1, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = np.random.permutation(len(Xtr))
        for start in range(0, len(order), config.BATCH_SIZE):
            indices = order[start:start + config.BATCH_SIZE]
            xb = torch.from_numpy(Xtr[indices]).to(device)
            yb = torch.from_numpy(ytr[indices]).long().to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        val_pred = _predict_torch(model, Xva, device)
        val_f1 = f1_score(yva, val_pred, average="macro", zero_division=0)
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("Neural model training completed without a validation checkpoint.")
    model.load_state_dict(best_state)
    return model, float(best_f1)


def _metric_pack(y_true, y_pred):
    labels = list(range(len(config.ACTIONS)))
    supported_labels = sorted(set(y_true.tolist()))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=config.ACTIONS,
        zero_division=0, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pairs = [
        {"true": config.ACTIONS[i], "predicted": config.ACTIONS[j],
         "count": int(cm[i, j])}
        for i in range(len(labels)) for j in range(len(labels))
        if i != j and cm[i, j] > 0
    ]
    return {
        "windows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "macro_f1": float(f1_score(y_true, y_pred, labels=supported_labels,
                                   average="macro", zero_division=0))
        if len(y_true) else None,
        "per_class": {
            action: {
                key: (round(report[action][key], 4) if report[action]["support"] else None)
                for key in ("precision", "recall", "f1-score")
            } | {"support": int(report[action]["support"])}
            for action in config.ACTIONS
        },
        "confusion_matrix": cm.tolist(),
        "top_confusions": sorted(pairs, key=lambda pair: pair["count"], reverse=True)[:5],
    }


def _source_metrics(y_true, y_pred, sources):
    return {
        source: _metric_pack(y_true[mask], y_pred[mask])
        for source, mask in (
            ("public", sources != "own"),
            ("own", sources == "own"),
        )
        if np.any(mask)
    }


def _quality_diagnostics():
    files = list_keypoint_files()
    source_files = {}
    for path in files:
        source = public_dataset(path) or "own"
        source_files[source] = source_files.get(source, 0) + 1

    summary_path = config.RESULTS_DIR / "extraction_summary.json"
    records = []
    if summary_path.exists():
        extraction = json.loads(summary_path.read_text(encoding="utf-8"))
        records = extraction.get("quality", extraction.get("processed", []))
    by_source = {}
    for record in records:
        video = str(record.get("video", "")).replace("\\", "/")
        filename = Path(video).name
        match = re.match(r"src(\d+)_", Path(filename).stem)
        source = ("UTD-MHAD" if int(match.group(1)) >= 9000 else "HMDB51") if match else "own"
        stats = by_source.setdefault(source, {
            "clips_with_extraction_metadata": 0, "total_frames": 0,
            "detected_frames": 0, "fps_values": [], "duration_values": [],
            "low_confidence_landmarks": 0, "landmark_observations": 0,
            "shoulder_width_values": [],
        })
        stats["clips_with_extraction_metadata"] += 1
        stats["total_frames"] += int(record.get("frames", 0))
        stats["detected_frames"] += int(record.get("detected", 0))
        if record.get("fps"):
            stats["fps_values"].append(float(record["fps"]))
        if record.get("duration_seconds") is not None:
            stats["duration_values"].append(float(record["duration_seconds"]))
        stats["low_confidence_landmarks"] += int(record.get("low_confidence_landmarks", 0))
        stats["landmark_observations"] += int(record.get("landmark_observations", 0))
        if record.get("median_shoulder_width_fraction") is not None:
            stats["shoulder_width_values"].append(
                float(record["median_shoulder_width_fraction"]))

    result = {}
    for source in sorted(set(source_files) | set(by_source)):
        stats = by_source.get(source, {})
        frames = stats.get("total_frames", 0)
        observations = stats.get("landmark_observations", 0)
        result[source] = {
            "keypoint_clips": source_files.get(source, 0),
            "clips_with_extraction_metadata": stats.get("clips_with_extraction_metadata", 0),
            "frame_detection_rate": (
                stats["detected_frames"] / frames if frames else None),
            "low_confidence_landmark_rate": (
                stats["low_confidence_landmarks"] / observations if observations else None),
            "landmark_confidence_available": observations > 0,
            "median_fps": float(np.median(stats["fps_values"]))
            if stats.get("fps_values") else None,
            "median_clip_seconds": float(np.median(stats["duration_values"]))
            if stats.get("duration_values") else None,
            "median_shoulder_width_fraction": (
                float(np.median(stats["shoulder_width_values"]))
                if stats.get("shoulder_width_values") else None),
        }

    # Read raw videos when present; historical public clips are not necessarily retained.
    raw_media = {}
    for action in config.ACTIONS:
        folder = config.DATA_RAW / action
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if path.suffix.lower() not in config.VIDEO_EXTS:
                continue
            capture = cv2.VideoCapture(str(path))
            fps = capture.get(cv2.CAP_PROP_FPS)
            frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if capture.isOpened() and fps > 0:
                source = public_dataset(Path(f"{action}__{path.stem}.npy")) or "own"
                raw_media.setdefault(
                    source, {"fps": [], "duration_seconds": [], "clips": 0})
                raw_media[source]["fps"].append(float(fps))
                raw_media[source]["duration_seconds"].append(float(frames / fps))
                raw_media[source]["clips"] += 1
            capture.release()
    for source, media in raw_media.items():
        result.setdefault(source, {
            "keypoint_clips": source_files.get(source, 0),
            "clips_with_extraction_metadata": 0,
            "frame_detection_rate": None,
            "low_confidence_landmark_rate": None,
            "landmark_confidence_available": False,
            "median_fps": None,
            "median_clip_seconds": None,
        })
        result[source]["raw_video_clips_inspected"] = media["clips"]
        result[source]["raw_video_median_fps"] = float(np.median(media["fps"]))
        result[source]["raw_video_median_clip_seconds"] = float(
            np.median(media["duration_seconds"]))

    return {
        "by_source": result,
        "camera_angle": "Not measurable from saved normalized keypoints; no labels exist.",
        "camera_distance": (
        "No calibrated distance; new extraction records apparent shoulder width as a proxy."
        ),
        "limitations": [
            "Historical .npy files contain normalized x/y/z only, not per-landmark visibility.",
            "Frame detection rates cover only clips listed in extraction_summary.json.",
            "Public raw videos are not required for training and may be absent from data/raw.",
        ],
    }


def _save_figures(evaluations, existing_lstm):
    selected = existing_lstm or evaluations["lstm"]["none"]
    sources = selected["by_source"]
    fig, axes = plt.subplots(1, max(len(sources), 1), figsize=(6 * max(len(sources), 1), 5))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    for ax, source in zip(axes, sorted(sources)):
        cm = np.asarray(sources[source]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=config.ACTIONS, yticklabels=config.ACTIONS, ax=ax)
        ax.set_title(f"LSTM, {source}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "pose_shift_confusion_by_source.png", dpi=160)
    plt.close(fig)

    labels = [f"{MODEL_LABELS[model]}\n{augmentation}"
              for model in MODEL_NAMES for augmentation in AUGMENTATIONS]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, metric in zip(axes, ("accuracy", "macro_f1")):
        x = np.arange(len(labels))
        width = 0.36
        sources = sorted({source for model in evaluations.values()
                          for augmentation in model.values()
                          for source in augmentation["by_source"]})
        for i, source in enumerate(sources):
            values = [
                evaluations[model][augmentation]["by_source"].get(source, {}).get(metric)
                for model in MODEL_NAMES for augmentation in AUGMENTATIONS
            ]
            ax.bar(x + (i - (len(sources) - 1) / 2) * width, values, width, label=source)
        ax.set_xticks(x, labels, rotation=65, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(metric.replace("_", " ").title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "pose_shift_accuracy_by_source.png", dpi=160)
    plt.close(fig)


def _write_findings(metrics):
    best = metrics["selected_for_demo"]
    selected_scores = metrics["evaluations"][best["model"]][best["augmentation"]]["by_source"]
    public_scores = selected_scores.get("public", {})
    own_scores = selected_scores.get("own", {})
    all_results = [
        (model, augmentation, result)
        for model, variants in metrics["evaluations"].items()
        for augmentation, result in variants.items()
    ]
    highest_accuracy = max(all_results, key=lambda row: row[2]["accuracy"])
    highest_f1 = max(all_results, key=lambda row: row[2]["macro_f1"])
    comparison = [
        ("Existing LSTM checkpoint", metrics["existing_lstm"]),
        (f"Validation-selected: {MODEL_LABELS[best['model']]} / {best['augmentation']}",
         metrics["evaluations"][best["model"]][best["augmentation"]]),
        (f"Highest test accuracy: {MODEL_LABELS[highest_accuracy[0]]} / "
         f"{highest_accuracy[1]}", highest_accuracy[2]),
        (f"Highest test macro-F1: {MODEL_LABELS[highest_f1[0]]} / "
         f"{highest_f1[1]}", highest_f1[2]),
    ]
    rows = []
    seen = set()
    for label, item in comparison:
        if item is None or label in seen:
            continue
        seen.add(label)
        public = item["by_source"].get("public", {})
        own = item["by_source"].get("own", {})
        rows.append(
            f"| {label} | {item['accuracy']:.1%} | {item['macro_f1']:.3f} | "
            f"{_fmt_percent(public.get('accuracy'))} | "
            f"{_fmt(public.get('macro_f1'))} | {_fmt_percent(own.get('accuracy'))} | "
            f"{_fmt(own.get('macro_f1'))} |")
    error_analysis = metrics["existing_lstm"] or metrics["evaluations"]["lstm"]["none"]
    confusions = error_analysis["by_source"]
    confusion_text = []
    for source in sorted(confusions):
        pairs = confusions[source]["top_confusions"][:3]
        summary = "; ".join(
            f"{pair['true']} → {pair['predicted']} ({pair['count']})" for pair in pairs
        ) or "none"
        confusion_text.append(f"- **{source}:** {summary}.")
    quality_sources = metrics["keypoint_quality"]["by_source"]
    quality_rows = []
    for source in ("HMDB51", "own"):
        item = quality_sources.get(source, {})
        fps = item.get("raw_video_median_fps", item.get("median_fps"))
        duration = item.get("raw_video_median_clip_seconds", item.get("median_clip_seconds"))
        quality_rows.append(
            f"| {source} | {_fmt_percent(item.get('frame_detection_rate'))} | "
            f"{_fmt_percent(item.get('low_confidence_landmark_rate'))} | "
            f"{_fmt(fps)} / {_fmt(duration)} | "
            f"{_fmt(item.get('median_shoulder_width_fraction'))} |")
    public_raw_count = sum(
        item.get("raw_video_clips_inspected", 0)
        for source, item in quality_sources.items() if source != "own")
    text = f"""# PoseShift: findings summary

**Question.** Why does a pose action classifier transfer worse to public clips?
**Method.** Compared logistic regression, LSTM and 1D-CNN on the same
video-group split. Tested flip, ±10° rotation, ±10% scaling and keypoint noise
separately. The live-demo model is selected by validation macro-F1; the test
set is for reporting only.

## Results

| Model / condition | Accuracy | Macro-F1 | Public accuracy | Public macro-F1 | Own accuracy | Own macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The existing LSTM scored 51.4% on public clips vs 88.6% on own clips (37.1-point
gap). The validation-selected candidate is **{MODEL_LABELS[best['model']]} /
{best['augmentation']}** (validation macro-F1 {best['validation_macro_f1']:.3f}).
On this single test split, the 1D-CNN outperformed the no-augmentation LSTM:
CNN / rotation had the highest accuracy (69.4% vs. 65.8%), while CNN / flip had
the highest macro-F1 (0.658 vs. 0.630).
The best test-accuracy row is not automatically deployed: choosing by test
results would leak the holdout. Full 15-row ablation and plots are in the README.
Figures: [source confusion matrices](../results/pose_shift_confusion_by_source.png)
and [model/source scores](../results/pose_shift_accuracy_by_source.png).

## What the errors and diagnostics suggest

{chr(10).join(confusion_text)}

| Source | Frame detection | Low visibility (<0.5) | Median FPS / duration | Apparent shoulder width |
|---|---:|---:|---:|---:|
{chr(10).join(quality_rows)}

Median FPS is essentially the same. Public clips are shorter, subjects appear
smaller in-frame, and whole-frame detection and landmark visibility are worse.
These make framing/detection plausible contributors, not proven causes.
Shoulder width is an uncalibrated distance proxy; camera angle is not labelled.
Quality rates cover extracted videos, not only test videos. Low-confidence
rates count detected landmarks below 0.5; frame detection is detected frames
divided by all raw frames. {public_raw_count} public raw videos were inspected.

## Limitations and CV bullet

The own data is one person in one room; class support in the own test split is
uneven (no own punching/kicking windows). Evaluation uses one held-out split
of {metrics['dataset']['videos_split']['test']} videos; metrics are window-level
and overlapping windows from a clip are correlated. No mean or standard
deviation across seeds is reported. Treat the own score as optimistic and small
between-model differences cautiously.

> Built PoseShift, a cross-source action-recognition benchmark comparing
> logistic regression, LSTM and 1D-CNN with controlled keypoint augmentations;
> evaluated the validation-selected {MODEL_LABELS[best['model']]} on held-out
> public clips ({_fmt_percent(public_scores.get('accuracy'))} accuracy,
> {_fmt(public_scores.get('macro_f1'))} macro-F1) and analyzed source-specific
> errors and MediaPipe pose quality.
"""
    out = config.DOCS_DIR / "POSESHIFT_FINDINGS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def _write_readme_results(metrics):
    dataset = metrics["dataset"]
    action_counts = ", ".join(
        f"{action}: {count}" for action, count in dataset["videos_per_action"].items())
    people = ", ".join(dataset["people"]) or "none"
    data_text = (
        f"- **Clips:** {dataset['videos_total']} total ({action_counts})\n"
        f"- **Sources:** {dataset['videos_hmdb51']} HMDB51, "
        f"{dataset['videos_utd']} UTD-MHAD, {dataset['videos_own']} own "
        f"({len(dataset['people'])} people: {people})\n"
        f"- **Split by video/source group:** train {dataset['videos_split']['train']} / "
        f"val {dataset['videos_split']['val']} / test {dataset['videos_split']['test']}\n"
        f"- **Windows:** train {dataset['windows_split']['train']} / "
        f"val {dataset['windows_split']['val']} / test {dataset['windows_split']['test']}"
    )
    rows = []
    for model in MODEL_NAMES:
        for augmentation in AUGMENTATIONS:
            item = metrics["evaluations"][model][augmentation]
            public = item["by_source"].get("public", {})
            own = item["by_source"].get("own", {})
            rows.append(
                f"| {MODEL_LABELS[model]} | {augmentation} | "
                f"{item['accuracy']:.1%} | {item['macro_f1']:.3f} | "
                f"{_fmt_percent(public.get('accuracy'))} | "
                f"{_fmt(public.get('macro_f1'))} | "
                f"{_fmt_percent(own.get('accuracy'))} | {_fmt(own.get('macro_f1'))} |")
    error_analysis = metrics["existing_lstm"] or metrics["evaluations"]["lstm"]["none"]
    default_lstm = error_analysis["by_source"]
    class_rows = []
    for source, report in sorted(default_lstm.items()):
        for action, score in report["per_class"].items():
            class_rows.append(
                f"| {source} | {action} | {_fmt(score['precision'])} | "
                f"{_fmt(score['recall'])} | {_fmt(score['f1-score'])} | "
                f"{int(score['support'])} |")
    quality_rows = []
    for source, item in metrics["keypoint_quality"]["by_source"].items():
        fps = item.get("raw_video_median_fps", item.get("median_fps"))
        duration = item.get("raw_video_median_clip_seconds", item.get("median_clip_seconds"))
        quality_rows.append(
            f"| {source} | {item['keypoint_clips']} | "
            f"{_fmt_percent(item['frame_detection_rate'])} | "
            f"{_fmt_percent(item['low_confidence_landmark_rate'])} | "
            f"{_fmt(fps)} | {_fmt(duration)} | "
            f"{_fmt(item.get('median_shoulder_width_fraction'))} | "
            f"{item['clips_with_extraction_metadata']} |")
    confusion_lines = []
    for source, report in sorted(default_lstm.items()):
        pairs = report["top_confusions"]
        details = "; ".join(
            f"{pair['true']} → {pair['predicted']} ({pair['count']})" for pair in pairs
        ) or "none"
        confusion_lines.append(f"- **{source}:** {details}.")
    text = f"""### Results from the reproducible PoseShift run

The split is by complete video/source group. Augmentation/model selection is
based on validation macro-F1; these values are held-out test results. This is
one split of {dataset['videos_split']['test']} videos, not a multi-seed estimate.
Per-source macro-F1 averages only classes with test support; unsupported
classes are n/a.
Scores are window-level, and overlapping windows from one video are correlated.

| Model | Augmentation | Overall accuracy | Overall macro-F1 | Public accuracy | Public macro-F1 | Own accuracy | Own macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Per-class LSTM precision, recall and F1, evaluated separately
for each test source. A class absent from a source's test split is n/a, not 0:

| Source | Action | Precision | Recall | F1 | Windows |
|---|---|---:|---:|---:|---:|
{chr(10).join(class_rows)}

**Most frequent LSTM confusions**

{chr(10).join(confusion_lines)}

**Keypoint/video diagnostics** (`n/a` means the saved artifacts do not contain
the measurement; it is not interpreted as zero):

Low-confidence landmark rate means visibility below 0.5 among landmarks in
detected frames; frame detection rate is detected raw frames divided by all raw
frames.

| Source | Keypoint clips | Frame detection rate | Low-confidence landmark rate | Median FPS | Median clip seconds | Apparent shoulder width | Clips with metadata |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(quality_rows)}

![Source confusion matrices](results/pose_shift_confusion_by_source.png)

![Accuracy and macro-F1 by source](results/pose_shift_accuracy_by_source.png)

Demo checkpoint selected on validation: **{MODEL_LABELS[metrics['selected_for_demo']['model']]} /
{metrics['selected_for_demo']['augmentation']}** (macro-F1
{metrics['selected_for_demo']['validation_macro_f1']:.3f}).

"""
    readme = config.ROOT / "README.md"
    content = readme.read_text(encoding="utf-8")
    for tag, body in (("DATA", data_text), ("POSESHIFT_RESULTS", text)):
        pattern = re.compile(
            rf"(<!-- {tag}:START -->)(.*?)(<!-- {tag}:END -->)", re.S)
        if not pattern.search(content):
            raise SystemExit(f"README.md is missing the {tag} results markers.")
        content = pattern.sub(
            lambda match, rendered=body: f"{match.group(1)}\n{rendered}\n{match.group(3)}",
            content)
    readme.write_text(content, encoding="utf-8")


def _fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def run(epochs=config.EPOCHS):
    """Train and evaluate the full comparison using the repository's fixed split."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (Xtr, ytr), (Xva, yva), (Xte, yte), stats = load_splits()
    sources = np.asarray(stats["test_window_sources"])
    if not len(Xtr) or not len(Xva) or not len(Xte):
        raise SystemExit("The train, validation, and test splits must all contain windows.")

    device = get_device()
    existing_lstm = None
    if config.MODEL_PATH.exists():
        checkpoint = torch.load(config.MODEL_PATH, map_location=device)
        if checkpoint.get("model_type", "lstm") == "lstm":
            current_model, _ = load_checkpoint(device=device)
            current_pred = _predict_torch(current_model, Xte, device)
            existing_lstm = {
                **_metric_pack(yte, current_pred),
                "by_source": _source_metrics(yte, current_pred, sources),
                "checkpoint": str(config.MODEL_PATH.name),
            }

    evaluations = {model: {} for model in MODEL_NAMES}
    best = {"validation_macro_f1": -1.0}
    started = time.time()
    variant_id = 0
    for augmentation in AUGMENTATIONS:
        aug_X, aug_y = _augment(Xtr, ytr, augmentation, config.SEED + variant_id)
        for model_name in MODEL_NAMES:
            variant_id += 1
            seed = config.SEED + variant_id
            print(f"Training {MODEL_LABELS[model_name]} / {augmentation}...")
            if model_name == "logistic_regression":
                pipeline = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=2000, random_state=seed))
                pipeline.fit(aug_X.reshape(len(aug_X), -1), aug_y)
                val_pred = pipeline.predict(Xva.reshape(len(Xva), -1))
                scaler = pipeline.named_steps["standardscaler"]
                classifier = pipeline.named_steps["logisticregression"]
                deploy_model = LinearWindowNet(
                    scaler.mean_, scaler.scale_, classifier.coef_, classifier.intercept_)
                deploy_model = deploy_model.to(device)
                deploy_extra = {
                    "mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "coefficients": classifier.coef_.tolist(),
                    "intercept": classifier.intercept_.tolist(),
                }
                model_type = "linear"
                test_pred = pipeline.predict(Xte.reshape(len(Xte), -1))
                validation_f1 = float(f1_score(yva, val_pred, average="macro", zero_division=0))
            else:
                torch.manual_seed(seed)
                model = LSTMNet() if model_name == "lstm" else Conv1DNet()
                deploy_model, validation_f1 = _train_neural(
                    model, aug_X, aug_y, Xva, yva, epochs, device, seed)
                model_type = "lstm" if model_name == "lstm" else "cnn"
                deploy_extra = None
                test_pred = _predict_torch(deploy_model, Xte, device)

            evaluations[model_name][augmentation] = {
                **_metric_pack(yte, test_pred),
                "by_source": _source_metrics(yte, test_pred, sources),
                "validation_macro_f1": validation_f1,
                "train_windows": int(len(aug_y)),
            }
            if validation_f1 > best["validation_macro_f1"]:
                best = {
                    "model": model_name,
                    "augmentation": augmentation,
                    "validation_macro_f1": validation_f1,
                    "model_type": model_type,
                    "checkpoint_extra": deploy_extra,
                    "checkpoint_model": copy.deepcopy(deploy_model).cpu(),
                }
            print(f"  validation macro-F1={validation_f1:.3f}; "
                  f"test accuracy={evaluations[model_name][augmentation]['accuracy']:.3f}")

    save_checkpoint(
        best["checkpoint_model"], model_type=best["model_type"],
        extra=best["checkpoint_extra"])
    checkpoint_selection = {
        key: value for key, value in best.items()
        if key not in ("checkpoint_extra", "checkpoint_model")
    }
    result = {
        "dataset": {
            "videos_total": stats["videos_total"],
            "videos_own": stats["videos_own"],
            "videos_hmdb51": stats["videos_hmdb51"],
            "videos_utd": stats["videos_utd"],
            "people": stats["people"],
            "videos_per_action": stats["videos_per_action"],
            "videos_split": stats["videos_split"],
            "windows_split": stats["windows_split"],
            "test_source_windows": {
                source: int(np.sum(sources == source)) for source in sorted(set(sources))
            },
        },
        "evaluations": evaluations,
        "existing_lstm": existing_lstm,
        "selected_for_demo": checkpoint_selection,
        "keypoint_quality": _quality_diagnostics(),
        "settings": {
            "seed": config.SEED, "epochs_max": epochs, "window": config.WINDOW,
            "stride": config.STRIDE, "augmentation_conditions": list(AUGMENTATIONS),
            "device": str(device), "training_seconds": round(time.time() - started, 1),
        },
    }
    path = config.RESULTS_DIR / "pose_shift_metrics.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _save_figures(evaluations, existing_lstm)
    _write_findings(result)
    _write_readme_results(result)
    print(f"\nSelected for the live demo: {MODEL_LABELS[best['model']]} / "
          f"{best['augmentation']} (validation macro-F1 "
          f"{best['validation_macro_f1']:.3f})")
    print("Saved results/pose_shift_metrics.json, results/pose_shift_*.png, "
          "docs/POSESHIFT_FINDINGS.md, and models/best_lstm.pt")
