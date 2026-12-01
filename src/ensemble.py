"""Average test probabilities of several independently trained runs.

The combination rule is fixed in advance (uniform mean of softmax outputs), so no
hyperparameter is tuned on the test split.

    python -m src.ensemble --runs cnn_aug1e3_s42 cnn_aug1e3_s43 cnn_aug1e3_s44 \
        --name ensemble_cnn_aug1e3
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from .utils import classification_metrics, plot_confusion, save_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    ys, ps, members = [], [], []
    for run in args.runs:
        data = np.load(C.RUN_DIR / run / "test_probs.npz")
        ys.append(data["y_true"])
        ps.append(data["probs"])
        members.append(json.loads((C.RUN_DIR / run / "result.json").read_text(encoding="utf-8")))

    y_true = ys[0]
    for other in ys[1:]:
        if not np.array_equal(y_true, other):
            raise SystemExit("test predictions are not aligned across runs")

    probs = np.mean(ps, axis=0)
    pred = probs.argmax(1)
    metrics = classification_metrics(y_true, pred, probs)

    run_dir = C.RUN_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "test_probs.npz", y_true=y_true, probs=probs)

    df = pd.read_csv(C.MANIFEST_PATH)
    test_df = (df[df["split"] == "test"]
               .sort_values(["actor", "emotion_id", "path"]).reset_index(drop=True))
    test_df["pred_id"] = pred + 1
    test_df["pred_emotion"] = [C.EMOTIONS[i + 1][0] for i in pred]
    test_df["confidence"] = probs.max(1)
    test_df["correct"] = pred == y_true
    test_df.to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8")

    result = {
        "run": args.name,
        "model": "ensemble",
        "members": args.runs,
        "seeds": [m["seed"] for m in members],
        "augmentation": all(bool(m["augmentation"]) for m in members),
        "params": int(sum(m["params"] for m in members)),
        "best_epoch": None,
        "epochs_run": None,
        "train_time_sec": round(sum(m["train_time_sec"] for m in members), 1),
        "mean_epoch_sec": None,
        "metrics": metrics,
    }
    save_json(run_dir / "result.json", result)
    plot_confusion(metrics["confusion_matrix"], run_dir / "confusion.png",
                   f"Ансамбль: {args.name}")

    print(f"ensemble of {len(args.runs)} runs: accuracy {metrics['accuracy']:.4f} | "
          f"macro-F1 {metrics['macro_f1']:.4f} | UAR {metrics['uar']:.4f}")
    print("saved ->", run_dir)


if __name__ == "__main__":
    main()
