"""Classical baselines: majority vote and MFCC statistics + SVM."""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from . import config as C
from .data import build_manifest, load_features
from .utils import classification_metrics, environment_info, save_json

N_MFCC = 40


def mfcc_stats(path: str) -> np.ndarray:
    import librosa

    from .data import _fix_length, _load_audio

    y = _fix_length(_load_audio(path))
    mfcc = librosa.feature.mfcc(y=y, sr=C.SAMPLE_RATE, n_mfcc=N_MFCC,
                                n_fft=C.N_FFT, hop_length=C.HOP_LENGTH, fmin=C.FMIN)
    delta = librosa.feature.delta(mfcc)
    feats = [mfcc.mean(1), mfcc.std(1), delta.mean(1), delta.std(1)]
    return np.concatenate(feats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    C.ensure_dirs()

    df = build_manifest()
    feat = load_features()
    # feature cache order == manifest order (both sorted the same way)
    assert len(df) == len(feat["y"])

    cache_path = C.FEATURE_PATH.parent / "mfcc_stats.npy"
    if cache_path.exists():
        X = np.load(cache_path)
    else:
        X = np.stack([mfcc_stats(p) for p in df["path"]])
        np.save(cache_path, X)

    split = df["split"].to_numpy()
    y = df["emotion_id"].to_numpy() - 1

    results = {}
    # --- majority baseline
    maj = Counter(y[split == "train"]).most_common(1)[0][0]
    y_pred = np.full((split == "test").sum(), maj)
    results["majority"] = {
        "run": "baseline_majority", "model": "Majority", "seed": args.seed,
        "metrics": classification_metrics(y[split == "test"], y_pred),
        **environment_info(),
    }

    # --- SVM on MFCC statistics
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    Xtr, ytr = X[split == "train"], y[split == "train"]
    Xva, yva = X[split == "val"], y[split == "val"]
    Xte, yte = X[split == "test"], y[split == "test"]

    best = None
    for Cc in (1.0, 10.0, 100.0):
        clf = make_pipeline(StandardScaler(), SVC(C=Cc, kernel="rbf", gamma="scale",
                                                  probability=True, random_state=args.seed))
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)
        m = classification_metrics(yva, p.argmax(1), p)
        print(f"SVM C={Cc}: val macro-F1={m['macro_f1']:.4f}")
        if best is None or m["macro_f1"] > best[0]:
            best = (m["macro_f1"], Cc, clf)

    _, best_C, clf = best
    probs = clf.predict_proba(Xte)
    metrics = classification_metrics(yte, probs.argmax(1), probs)
    results["svm"] = {
        "run": "baseline_svm_mfcc", "model": "SVM-RBF (MFCC)", "seed": args.seed,
        "C": best_C, "features": "MFCC40 + delta (mean/std) = 160 dims",
        "metrics": metrics, **environment_info(),
    }

    # predictions for the error analysis
    pred_df = df[split == "test"].copy()
    pred_df["pred_id"] = probs.argmax(1) + 1
    pred_df["pred_emotion"] = [C.EMOTIONS[i + 1][0] for i in probs.argmax(1)]
    pred_df["confidence"] = probs.max(1)
    pred_df["correct"] = pred_df["pred_id"].to_numpy() == pred_df["emotion_id"].to_numpy()
    out_dir = C.RUN_DIR / "baseline_svm_mfcc"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    np.savez_compressed(out_dir / "test_probs.npz", y_true=yte, probs=probs)
    save_json(out_dir / "result.json", results["svm"])
    save_json(out_dir / "config.json", {
        "model": "SVM-RBF", "C": best_C, "kernel": "rbf", "gamma": "scale",
        "features": "MFCC(40) + delta, mean/std per coefficient",
        "train_size": len(ytr), "val_size": len(yva), "test_size": len(yte),
        "seed": args.seed, **environment_info(),
    })
    save_json(C.RUN_DIR / "baseline_majority" / "result.json", results["majority"])
    print("majority acc:", results["majority"]["metrics"]["accuracy"])
    print("svm acc:", metrics["accuracy"], "macro-F1:", metrics["macro_f1"])


if __name__ == "__main__":
    main()
