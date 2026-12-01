"""Figures and tables used in the report (all numbers come from real runs)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C
from .data import build_manifest, load_features, make_datasets
from .model import build_model, count_parameters
from .utils import plot_confusion

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.grid": False,
    "figure.dpi": 120,
})

# Final configurations reported in the figures (see outputs/tables/experiments.csv).
CNN_RUN = "cnn_aug1e3_s42"
CRNN_RUN = "crnn_aug_s42"


def _save(fig, name: str) -> Path:
    path = C.FIGURE_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def load_results() -> dict:
    out = {}
    for path in sorted(C.RUN_DIR.glob("*/result.json")):
        out[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return out


# ---------------------------------------------------------------- dataset
def fig_dataset() -> None:
    df = build_manifest()
    order = C.EMOTION_EN
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    width = 0.27
    x = np.arange(len(order))
    for k, split in enumerate(["train", "val", "test"]):
        counts = [((df["split"] == split) & (df["emotion"] == e)).sum() for e in order]
        axes[0].bar(x + (k - 1) * width, counts, width, label=split)
    axes[0].set_xticks(x, C.EMOTION_KZ, rotation=25, ha="right")
    axes[0].set_ylabel("Аудиожазба саны")
    axes[0].legend(title="Ішкі жиын")
    axes[0].set_title("Сыныптар бойынша үлестіру")

    gender = df.drop_duplicates("path").groupby(["gender", "emotion"]).size().unstack().reindex(columns=order)
    gender.T.plot(kind="bar", ax=axes[1], color=["tab:orange", "tab:blue"], width=0.75)
    axes[1].set_xticklabels(C.EMOTION_KZ, rotation=25, ha="right")
    axes[1].set_ylabel("Саны")
    axes[1].set_xlabel("")
    axes[1].set_title("Жыныс бойынша теңгерім")
    axes[1].legend(title="")
    _save(fig, "fig_dataset.png")


def fig_wave_mel() -> None:
    from .data import _fix_length, _load_audio, logmel

    df = build_manifest()
    row = df[(df["emotion"] == "angry") & (df["split"] == "train")].iloc[0]
    import librosa

    y = _fix_length(_load_audio(row["path"]))
    db = logmel(y)
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.6), gridspec_kw={"height_ratios": [1, 1.8]})
    t = np.arange(len(y)) / C.SAMPLE_RATE
    axes[0].plot(t, y, linewidth=0.6, color="tab:blue")
    axes[0].set_xlabel("Уақыт, с")
    axes[0].set_ylabel("Амплитуда")
    axes[0].set_title("Толқын пішіні (ашу эмоциясы)")
    im = axes[1].imshow(db, origin="lower", aspect="auto", cmap="magma",
                        extent=[0, C.DURATION, 0, C.N_MELS])
    axes[1].set_xlabel("Уақыт, с")
    axes[1].set_ylabel("Мел-жиілік арнасы")
    axes[1].set_title("Логарифмдік мел-спектрограмма")
    fig.colorbar(im, ax=axes[1], label="дБ")
    _save(fig, "fig_wave_mel.png")


def fig_examples() -> None:
    from .data import _load_audio, logmel

    df = build_manifest()
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.4), sharex=True, sharey=True)
    for ax, emotion in zip(axes.ravel(), C.EMOTION_EN):
        row = df[(df["emotion"] == emotion) & (df["split"] == "train")].iloc[0]
        db = logmel(_load_audio(row["path"]))
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(C.EMOTIONS[row["emotion_id"]][1], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("RAVDESS: әр эмоцияның лог-мел спектрограммасы", fontsize=10)
    _save(fig, "fig_examples.png")


# ------------------------------------------------------------ architecture
def _box(ax, x, y, w, h, text, color="#dbeafe", fontsize=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=0.9, edgecolor="#1f2937", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.8, color="#374151"))


def fig_architecture_cnn() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.5))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    blocks = [
        ("Кіріс\n64×130", 0.15, "#e5e7eb"),
        ("Conv 3×3×24\nBN + ReLU\n×2 → MaxPool", 1.35, "#dbeafe"),
        ("Conv 3×3×48\nBN + ReLU\n×2 → MaxPool", 3.05, "#dbeafe"),
        ("Conv 3×3×96\nBN + ReLU\n×2 → MaxPool", 4.75, "#dbeafe"),
        ("Conv 3×3×96\nBN + ReLU", 6.45, "#dbeafe"),
        ("GAP\n→ 96", 8.05, "#fde68a"),
        ("FC 128\nDropout 0,4", 8.9, "#fbcfe8"),
    ]
    for text, x, color in blocks:
        _box(ax, x, 0.85, 1.25, 0.9, text, color)
    for x in (1.32, 3.02, 4.72, 6.42, 8.02, 8.87):
        _arrow(ax, x, 1.3, x + 0.03, 1.3)
    _box(ax, 9.55, 0.85, 0.8, 0.9, "Softmax\n8", "#bbf7d0")
    _arrow(ax, 10.15, 1.3, 9.55, 1.3)
    ax.text(5.25, 2.1, f"CNN архитектурасы ({count_parameters(build_model('cnn', width=16)):,} параметр)".replace(",", " "), ha="center", fontsize=9)
    _save(fig, "fig_arch_cnn.png")


def fig_architecture_crnn() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.9)
    ax.axis("off")
    blocks = [
        ("Кіріс\n64×130", 0.1, "#e5e7eb"),
        ("Conv 3×3×16\nBN+ReLU ×2\nMaxPool 2×2", 1.2, "#dbeafe"),
        ("Conv 3×3×32\nBN+ReLU ×2\nMaxPool 2×2", 2.75, "#dbeafe"),
        ("Conv 3×3×64\nBN+ReLU ×2\nMaxPool 2×1", 4.3, "#dbeafe"),
        ("Орташалау\n(жиілік осі)\n32×64", 5.95, "#fde68a"),
        ("BiLSTM\n2×128", 7.4, "#fbcfe8"),
        ("Attention\npooling", 8.7, "#c7d2fe"),
    ]
    for text, x, color in blocks:
        _box(ax, x, 1.0, 1.35, 1.0, text, color, fontsize=7.0)
    for x in (1.42, 2.97, 4.52, 6.17, 7.62, 8.92):
        _arrow(ax, x, 1.5, x + 0.03, 1.5)
    _box(ax, 9.95, 1.0, 0.5, 1.0, "FC\n8", "#bbf7d0", fontsize=7.0)
    _arrow(ax, 10.0, 1.5, 9.95, 1.5)
    ax.text(5.25, 2.5, f"CNN–BiLSTM (CRNN) архитектурасы ({count_parameters(build_model('crnn', width=16)):,} параметр)".replace(",", " "), ha="center", fontsize=9)
    _save(fig, "fig_arch_crnn.png")


# --------------------------------------------------------------- results
def _mean_std(results: dict, prefix: str, key: str) -> tuple[float, float]:
    vals = [r["metrics"][key] for name, r in results.items() if name.startswith(prefix)]
    return float(np.mean(vals)), float(np.std(vals))


def fig_curves(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, run, title in zip(axes, [CNN_RUN, CRNN_RUN],
                              ["CNN (спектрограмма + аугментация)", "CNN–BiLSTM (аугментация)"]):
        hist = json.loads((C.RUN_DIR / run / "history.json").read_text(encoding="utf-8"))
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(ep, hist["train_loss"], label="оқыту жоғалтуы", color="tab:blue")
        ax.plot(ep, hist["val_loss"], label="валидация жоғалтуы", color="tab:red")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("Cross-Entropy")
        ax2 = ax.twinx()
        ax2.plot(ep, hist["val_f1"], label="валидация macro-F1", color="tab:green", linestyle="--")
        ax2.set_ylabel("macro-F1")
        ax2.set_ylim(0, 0.8)
        ax.set_title(title, fontsize=9)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.5)
    _save(fig, "fig_curves.png")


def fig_confusions(results: dict) -> None:
    for run, fname, title in [
        (CNN_RUN, "fig_confusion_cnn.png", "CNN (аугментация), тест жиыны"),
        (CRNN_RUN, "fig_confusion_crnn.png", "CNN–BiLSTM (аугментация), тест жиыны"),
    ]:
        plot_confusion(results[run]["metrics"]["confusion_matrix"],
                       C.FIGURE_DIR / fname, title)


def fig_per_class(results: dict) -> None:
    runs = [("SVM (MFCC)", "baseline_svm_mfcc"), ("CNN", CNN_RUN), ("CRNN", CRNN_RUN)]
    x = np.arange(len(C.EMOTION_EN))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    for k, (label, run) in enumerate(runs):
        vals = [results[run]["metrics"]["per_class"][e]["f1"] for e in C.EMOTION_EN]
        ax.bar(x + (k - 1) * width, vals, width, label=label)
    ax.set_xticks(x, C.EMOTION_KZ, rotation=20, ha="right")
    ax.set_ylabel("F1-өлшем")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Сыныптар бойынша F1-өлшем")
    _save(fig, "fig_per_class_f1.png")


def fig_tsne(results: dict) -> None:
    from sklearn.manifold import TSNE

    feat = load_features()
    split = feat["split"]
    test_idx = np.where(split == "test")[0]
    X = feat["X"][test_idx]
    y = feat["y"][test_idx]
    mean, std = float(feat["mean"]), float(feat["std"])
    xb = torch.from_numpy(((X - mean) / std)[:, None]).float()

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, run, title in zip(axes, [CNN_RUN, CRNN_RUN], ["CNN", "CRNN"]):
        model = build_model(run.split("_")[0], width=16)
        model.load_state_dict(torch.load(C.RUN_DIR / run / "best.pt", map_location="cpu"))
        model.eval()
        with torch.no_grad():
            emb = model.embed(xb).numpy()
        proj = TSNE(n_components=2, perplexity=25, init="pca", random_state=42).fit_transform(emb)
        for i, (name, kz) in enumerate(zip(C.EMOTION_EN, C.EMOTION_KZ)):
            m = y == i
            ax.scatter(proj[m, 0], proj[m, 1], s=12, label=kz, alpha=0.85)
        ax.set_title(f"{title} эмбеддингтерінің t-SNE проекциясы", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1].legend(fontsize=7, loc="best", markerscale=1.2, ncol=1)
    _save(fig, "fig_tsne.png")


def fig_errors(results: dict) -> None:
    from .data import _load_audio, logmel

    run = CNN_RUN
    pred = pd.read_csv(C.RUN_DIR / run / "predictions.csv")
    err = pred[~pred["correct"]].sort_values("confidence", ascending=False).head(6)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.6))
    for ax, (_, row) in zip(axes.ravel(), err.iterrows()):
        db = logmel(_load_audio(row["path"]))
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"нақты: {row['emotion_kz']} → болжам: {C.EMOTIONS[row['pred_id']][1]}\n"
                     f"сенімділік {row['confidence']:.2f}", fontsize=8)
    _save(fig, "fig_errors.png")


def model_comparison_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, label in [("baseline_majority", "Majority baseline"),
                        ("baseline_svm_mfcc", "SVM (MFCC)"),
                        ("cnn_noaug_s42", "CNN, аугментациясыз"),
                        ("cnn_aug_s42", "CNN, аугм., lr 5·10⁻⁴"),
                        (CNN_RUN, "CNN, аугм., lr 1·10⁻³"),
                        (CRNN_RUN, "CRNN, аугментациямен")]:
        m = results[name]["metrics"]
        rows.append({
            "Модель": label,
            "Дәлдік": round(m["accuracy"], 4),
            "Macro-P": round(m["macro_precision"], 4),
            "Macro-R": round(m["macro_recall"], 4),
            "Macro-F1": round(m["macro_f1"], 4),
            "UAR": round(m["uar"], 4),
        })
    df = pd.DataFrame(rows)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / "model_comparison.csv", index=False, encoding="utf-8")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "dataset", "arch", "results"])
    args = ap.parse_args()
    C.ensure_dirs()
    results = load_results()

    if args.stage in ("all", "dataset"):
        fig_dataset()
        fig_wave_mel()
        fig_examples()
        print("dataset figures done")
    if args.stage in ("all", "arch"):
        fig_architecture_cnn()
        fig_architecture_crnn()
        print("architecture figures done")
    if args.stage in ("all", "results"):
        missing = {"baseline_majority", "baseline_svm_mfcc", "cnn_aug_s42",
                   "crnn_aug_s42", "cnn_noaug_s42"} - set(results)
        if missing:
            print("missing runs:", missing)
        else:
            fig_curves(results)
            fig_confusions(results)
            fig_per_class(results)
            fig_tsne(results)
            fig_errors(results)
            print(model_comparison_table(results).to_string(index=False))
            print("result figures done")


if __name__ == "__main__":
    main()
