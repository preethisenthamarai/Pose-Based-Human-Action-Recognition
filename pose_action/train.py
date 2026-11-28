"""Steps 3-6: build windows, train baseline + LSTM, evaluate, save results."""
import json
import time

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
from .data import load_splits
from .features import mirror_windows
from .models import LSTMNet, get_device, load_checkpoint, save_checkpoint


def _plot_cm(y_true, y_pred, title, path):
    labels = list(range(len(config.ACTIONS)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=config.ACTIONS, yticklabels=config.ACTIONS)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return cm


def _top_confusions(cm, k=3):
    pairs = [(int(cm[i, j]), config.ACTIONS[i], config.ACTIONS[j])
             for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    return [{"true": t, "predicted": p, "count": n}
            for n, t, p in sorted(pairs, reverse=True)[:k]]


def _batches(X, y, device, bs=config.BATCH_SIZE, shuffle=True, augment=False):
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        xb = torch.from_numpy(X[j]).to(device)
        if augment:                                  # training only: random scale + jitter
            xb = xb * (1 + config.AUG_SCALE * (2 * torch.rand(len(xb), 1, 1, device=device) - 1))
            xb = xb + config.AUG_NOISE * torch.randn_like(xb)
        yield xb, torch.from_numpy(y[j]).long().to(device)


def _predict(model, X, y, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(xb).argmax(1).cpu()
                          for xb, _ in _batches(X, y, device, shuffle=False)]).numpy()


def run(epochs=config.EPOCHS):
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (Xtr, ytr), (Xva, yva), (Xte, yte), stats = load_splits()
    test_sources = np.array(stats.pop("test_window_sources"))
    if min(len(Xtr), len(Xva), len(Xte)) == 0:
        raise SystemExit("\nA split ended up with zero windows - your clips are too short "
                         "or too few. Record more/longer clips and run extract again.\n")
    print("Videos per split :", stats["videos_split"])
    print("Windows per split:", stats["windows_split"])

    if config.AUGMENT_MIRROR:                        # augment the TRAIN set only
        Xtr = np.concatenate([Xtr, mirror_windows(Xtr)])
        ytr = np.concatenate([ytr, ytr])
        print("Train windows after mirror augmentation:", len(Xtr))

    # ---------------- Baseline: standardise + logistic regression ----------------
    print("\n[1/2] Training baseline (logistic regression)...")
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    baseline.fit(Xtr.reshape(len(Xtr), -1), ytr)
    base_pred = baseline.predict(Xte.reshape(len(Xte), -1))
    base_acc = accuracy_score(yte, base_pred)
    base_f1 = f1_score(yte, base_pred, average="macro", zero_division=0)
    base_cm = _plot_cm(yte, base_pred, "Baseline: Logistic Regression",
                       config.RESULTS_DIR / "confusion_matrix_baseline.png")
    print(f"      baseline test accuracy: {base_acc:.3f}")

    # ---------------- Main model: 2-layer LSTM ----------------
    print("\n[2/2] Training LSTM...")
    device = get_device()
    print("      device:", device)
    model = LSTMNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                           weight_decay=config.WEIGHT_DECAY)
    weight = None
    if config.CLASS_WEIGHTS:                         # rarer classes count more in the loss
        counts = np.bincount(ytr, minlength=len(config.ACTIONS)).clip(min=1)
        weight = torch.tensor(len(ytr) / (len(counts) * counts), dtype=torch.float32,
                              device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    history = {"train_loss": [], "val_acc": []}
    best_f1, best_val, since_best, t0 = -1.0, -1.0, 0, time.time()

    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in _batches(Xtr, ytr, device, augment=True):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        val_pred = _predict(model, Xva, yva, device)
        val_acc = accuracy_score(yva, val_pred)
        val_f1 = f1_score(yva, val_pred, average="macro", zero_division=0)
        history["train_loss"].append(total / n)
        history["val_acc"].append(val_acc)
        if val_f1 >= best_f1:                         # keep the best epoch by validation macro-F1
            best_f1, best_val, since_best = val_f1, val_acc, 0
            save_checkpoint(model)
        else:
            since_best += 1
        print(f"      epoch {ep:2d}/{epochs}  loss {total / n:.4f}  "
              f"val acc {val_acc:.3f}  val F1 {val_f1:.3f}")
        if since_best >= config.PATIENCE:
            print(f"      early stop: no validation improvement for {config.PATIENCE} epochs")
            break

    # ---------------- Final evaluation (test set touched ONCE) ----------------
    model, _ = load_checkpoint(device=device)
    lstm_pred = _predict(model, Xte, yte, device)
    lstm_acc = accuracy_score(yte, lstm_pred)
    lstm_f1 = f1_score(yte, lstm_pred, average="macro", zero_division=0)
    lstm_cm = _plot_cm(yte, lstm_pred, "LSTM (2 layers, hidden 64)",
                       config.RESULTS_DIR / "confusion_matrix_lstm.png")
    by_source = {}
    for k in sorted(set(test_sources)):
        m = test_sources == k
        by_source[k] = {"windows": int(m.sum()),
                        "accuracy": float(accuracy_score(yte[m], lstm_pred[m]))}
    report = classification_report(yte, lstm_pred, labels=list(range(len(config.ACTIONS))),
                                   target_names=config.ACTIONS, zero_division=0, output_dict=True)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(history["train_loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(history["val_acc"]); ax[1].set_title("Validation accuracy"); ax[1].set_xlabel("epoch")
    ax[1].set_ylim(0, 1.02)
    plt.tight_layout(); plt.savefig(config.RESULTS_DIR / "training_curves.png", dpi=150); plt.close()

    metrics = {
        "dataset": stats,
        "baseline": {"accuracy": base_acc, "macro_f1": base_f1,
                     "top_confusions": _top_confusions(base_cm)},
        "lstm": {"accuracy": lstm_acc, "macro_f1": lstm_f1, "best_val_accuracy": best_val, "by_source": by_source,
                 "top_confusions": _top_confusions(lstm_cm),
                 "per_class": {a: {k: round(report[a][k], 3)
                                   for k in ("precision", "recall", "f1-score", "support")}
                               for a in config.ACTIONS}},
        "settings": {"window": config.WINDOW, "stride": config.STRIDE, "epochs": epochs,
                     "hidden": config.HIDDEN_SIZE, "layers": config.NUM_LAYERS,
                     "dropout": config.DROPOUT, "mirror_augmentation": config.AUGMENT_MIRROR,
                     "weight_decay": config.WEIGHT_DECAY, "class_weights": config.CLASS_WEIGHTS,
                     "train_seconds": round(time.time() - t0, 1)},
    }
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n================ RESULTS (test set) ================")
    print(f"Baseline (logistic regression): accuracy {base_acc:.3f} | macro-F1 {base_f1:.3f}")
    print(f"LSTM                          : accuracy {lstm_acc:.3f} | macro-F1 {lstm_f1:.3f}")
    print("\nLSTM per-class report:")
    print(classification_report(yte, lstm_pred, labels=list(range(len(config.ACTIONS))),
                                target_names=config.ACTIONS, zero_division=0))
    print("LSTM accuracy by data source (test windows):")
    for k, v in by_source.items():
        print(f"  {k:<9} {v['accuracy']:.3f}  ({v['windows']} windows)")
    if metrics["lstm"]["top_confusions"]:
        print("Most confused (LSTM):")
        for c in metrics["lstm"]["top_confusions"]:
            print(f"  true '{c['true']}' predicted as '{c['predicted']}': {c['count']} windows")
    if lstm_acc >= 0.99:
        print("\nNOTE: near-perfect accuracy usually means little variety in the data "
              "(same person/room). Add clips from other people, angles and rooms, and "
              "mention this in the README.")
    print("\nSaved: models/best_lstm.pt, results/metrics.json, results/*.png")
    print("Next steps:  python main.py report   then   python main.py demo")
