"""Metrics, plots and experiment bookkeeping shared by all entry points."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import config as C


def classification_metrics(y_true, y_pred, probs=None) -> dict:
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)

    labels = list(range(len(C.EMOTION_IDS)))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class_acc = np.divide(np.diag(cm), cm.sum(axis=1), out=np.zeros(len(labels)),
                              where=cm.sum(axis=1) > 0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "uar": float(per_class_acc.mean()),
        "per_class": {
            C.EMOTION_EN[i]: {
                "precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in labels
        },
        "confusion_matrix": cm.tolist(),
    }
    if probs is not None:
        from sklearn.metrics import log_loss, roc_auc_score

        probs = np.asarray(probs, dtype=float)
        probs = probs / probs.sum(axis=1, keepdims=True)
        out["log_loss"] = float(log_loss(y_true, probs, labels=labels))
        try:
            out["roc_auc_ovr"] = float(roc_auc_score(
                y_true, probs, multi_class="ovr", average="macro", labels=labels
            ))
        except ValueError:
            out["roc_auc_ovr"] = None
    return out


def environment_info(extra: dict | None = None) -> dict:
    import sklearn
    import torch

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        info.update(extra)
    return info


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_confusion(cm, path: Path, title: str, normalize: bool = True) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                xticklabels=C.EMOTION_KZ, yticklabels=C.EMOTION_KZ,
                cbar_kws={"label": "үлес" if normalize else "саны"}, ax=ax)
    ax.set_xlabel("Болжамдалған сынып")
    ax.set_ylabel("Нақты сынып")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_history(history: dict, path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="оқыту")
    axes[0].plot(epochs, history["val_loss"], label="валидация")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Жоғалту (Cross-Entropy)")
    axes[0].set_title("Жоғалту динамикасы")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, history["val_f1"], label="валидация macro-F1", color="tab:green")
    axes[1].plot(epochs, history["val_uar"], label="валидация UAR", color="tab:orange")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Метрика мәні")
    axes[1].set_title("Валидация метрикалары")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
