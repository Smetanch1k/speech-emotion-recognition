"""Train one SER model and evaluate it on the speaker-independent test set.

Example:
    python -m src.train --model cnn --aug --seed 42 --name cnn_aug
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config as C
from .data import make_datasets
from .model import build_model, count_parameters
from .utils import (classification_metrics, environment_info, plot_confusion,
                    plot_history, save_json)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def subsample(X, y, fraction: float, seed: int):
    if fraction >= 1.0:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))[: max(8, int(len(y) * fraction))]
    return X[idx], y[idx]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all, y_all = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        logits_all.append(logits.cpu())
        y_all.append(yb)
    logits = torch.cat(logits_all)
    probs = torch.softmax(logits, dim=1).numpy()
    return torch.cat(y_all).numpy(), probs


def evaluate_metrics(y_true, probs) -> dict:
    return classification_metrics(y_true, probs.argmax(1), probs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "crnn"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--aug", action="store_true", help="enable spectrogram augmentation")
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.set_defaults(aug=True)
    ap.add_argument("--mixup", type=float, default=0.0,
                    help="Beta(alpha, alpha) mixup on spectrograms; 0 disables")
    ap.add_argument("--train-fraction", type=float, default=1.0,
                    help="use only a share of the training set (learning-curve runs)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    C.ensure_dirs()

    run_name = args.name or f"{args.model}{'_aug' if args.aug else '_noaug'}_s{args.seed}"
    run_dir = C.RUN_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = make_datasets(seed=args.seed, augment=args.aug)
    if args.train_fraction < 1.0:
        X = train_ds.X
        y = train_ds.y
        X, y = subsample(X, y, args.train_fraction, args.seed)
        from .data import SERDataset

        train_ds = SERDataset(X, y, train_ds.mean, train_ds.std, args.aug, args.seed)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, drop_last=False, generator=g)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, width=args.width, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    mix_rng = np.random.default_rng(args.seed + 7919)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )

    config = {
        "model": args.model,
        "params": count_parameters(model),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "mixup_alpha": args.mixup,
        "width": args.width,
        "dropout": args.dropout,
        "augmentation": args.aug,
        "train_fraction": args.train_fraction,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "input_shape": list(train_ds[0][0].shape),
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
        "train_actors": C.TRAIN_ACTORS,
        "val_actors": C.VAL_ACTORS,
        "test_actors": C.TEST_ACTORS,
        **environment_info(),
    }
    save_json(run_dir / "config.json", config)
    print(json.dumps({k: config[k] for k in ("model", "params", "train_size", "device")}, ensure_ascii=False))

    history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_uar": [], "val_acc": [],
               "lr": [], "epoch_time": []}
    best_f1, best_epoch, bad_epochs = -1.0, -1, 0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.mixup > 0.0:
                lam = float(mix_rng.beta(args.mixup, args.mixup))
                perm = torch.randperm(xb.size(0), device=device)
                out = model(lam * xb + (1.0 - lam) * xb[perm])
                loss = lam * criterion(out, yb) + (1.0 - lam) * criterion(out, yb[perm])
            else:
                loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item() * len(yb)
            seen += len(yb)

        val_true, val_probs = predict(model, val_loader, device)
        val_metrics = evaluate_metrics(val_true, val_probs)
        val_loss = float(nn.functional.cross_entropy(
            torch.log(torch.from_numpy(val_probs).clamp_min(1e-8)),
            torch.from_numpy(val_true), label_smoothing=args.label_smoothing).item())

        history["train_loss"].append(running / max(seen, 1))
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_metrics["macro_f1"])
        history["val_uar"].append(val_metrics["uar"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["epoch_time"].append(time.time() - t0)

        scheduler.step(val_metrics["macro_f1"])
        improved = val_metrics["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad_epochs = val_metrics["macro_f1"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad_epochs += 1

        print(f"epoch {epoch:02d} | loss {history['train_loss'][-1]:.4f} | "
              f"val_loss {val_loss:.4f} | f1 {val_metrics['macro_f1']:.4f} | "
              f"uar {val_metrics['uar']:.4f} | {time.time() - t0:.1f}s", flush=True)
        save_json(run_dir / "history.json", history)
        if bad_epochs >= args.patience:
            print(f"early stopping at epoch {epoch}")
            break

    total_train_time = time.time() - train_start
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    y_true, probs = predict(model, test_loader, device)
    metrics = evaluate_metrics(y_true, probs)

    df = pd.read_csv(C.MANIFEST_PATH)
    test_df = df[df["split"] == "test"].sort_values(["actor", "emotion_id", "path"]).reset_index(drop=True)
    # dataset order follows the manifest order for the test subset
    pred = probs.argmax(1)
    test_df["pred_id"] = pred + 1
    test_df["pred_emotion"] = [C.EMOTIONS[i + 1][0] for i in pred]
    test_df["confidence"] = probs.max(1)
    test_df["correct"] = (pred == y_true)
    test_df.to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8")
    np.savez_compressed(run_dir / "test_probs.npz", y_true=y_true, probs=probs)

    result = {
        "run": run_name,
        "model": args.model,
        "seed": args.seed,
        "augmentation": args.aug,
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "train_time_sec": round(total_train_time, 1),
        "mean_epoch_sec": round(float(np.mean(history["epoch_time"])), 2),
        "metrics": metrics,
        **environment_info(),
    }
    save_json(run_dir / "result.json", result)
    save_json(run_dir / "config.json", config)

    plot_history(history, run_dir / "history.png", f"{run_name}")
    plot_confusion(metrics["confusion_matrix"], run_dir / "confusion.png",
                   f"Шатасу матрицасы: {run_name}")

    print("\n=== TEST ===")
    print(f"accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f} | "
          f"UAR {metrics['uar']:.4f} | weighted-F1 {metrics['weighted_f1']:.4f}")
    print(f"best epoch {best_epoch} | time {total_train_time:.1f}s")
    print("saved ->", run_dir)


if __name__ == "__main__":
    main()
