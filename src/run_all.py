"""Sequential experiment suite (reproduces every table in the report).

Usage:
    python -m src.run_all            # all experiments
    python -m src.run_all --only E04 # one experiment id
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from . import config as C

# (id, name, model, seed, epochs, aug, width, extra args)
EXPERIMENTS = [
    ("E00a", "tune_lr_2p5e-4", "cnn", 42, 15, True, 16, ["--lr", "0.00025"]),
    ("E00b", "tune_lr_5e-4", "cnn", 42, 15, True, 16, ["--lr", "0.0005"]),
    ("E00c", "tune_lr_1e-3", "cnn", 42, 15, True, 16, ["--lr", "0.001"]),
    ("E03a", "cnn_noaug_s42", "cnn", 42, 30, False, 16, []),
    ("E03b", "cnn_noaug_s43", "cnn", 43, 30, False, 16, []),
    ("E03c", "cnn_noaug_s44", "cnn", 44, 30, False, 16, []),
    ("E04a", "cnn_aug_s42", "cnn", 42, 30, True, 16, []),
    ("E04b", "cnn_aug_s43", "cnn", 43, 30, True, 16, []),
    ("E04c", "cnn_aug_s44", "cnn", 44, 30, True, 16, []),
    ("E05a", "crnn_aug_s42", "crnn", 42, 30, True, 16, []),
    ("E05b", "crnn_aug_s43", "crnn", 43, 30, True, 16, []),
    ("E05c", "crnn_aug_s44", "crnn", 44, 30, True, 16, []),
    ("E06a", "cnn_aug1e3_s42", "cnn", 42, 30, True, 16, ["--lr", "0.001"]),
    ("E06b", "cnn_aug1e3_s43", "cnn", 43, 30, True, 16, ["--lr", "0.001"]),
    ("E06c", "cnn_aug1e3_s44", "cnn", 44, 30, True, 16, ["--lr", "0.001"]),
    ("E07a", "cnn_aug1e3_mixup02_s42", "cnn", 42, 30, True, 16,
     ["--lr", "0.001", "--mixup", "0.2"]),
    ("E07b", "cnn_wide32_aug_s42", "cnn", 42, 30, True, 32, ["--lr", "0.001"]),
]


def run_one(exp_id: str, name: str, model: str, seed: int, epochs: int, aug: bool,
            width: int, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "src.train", "--model", model, "--seed", str(seed),
           "--epochs", str(epochs), "--width", str(width), "--name", name,
           "--threads", "10"]
    cmd += ["--aug"] if aug else ["--no-aug"]
    cmd += extra
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"\n[{exp_id}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env, cwd=str(C.ROOT))
    print(f"[{exp_id}] done in {time.time() - t0:.1f}s", flush=True)


def collect() -> pd.DataFrame:
    rows = []
    for exp_id, name, model, seed, epochs, aug, width, extra in EXPERIMENTS:
        res_path = C.RUN_DIR / name / "result.json"
        if not res_path.exists():
            continue
        import json

        res = json.loads(res_path.read_text(encoding="utf-8"))
        m = res["metrics"]
        rows.append({
            "ID": exp_id, "run": name, "model": model, "seed": seed,
            "epochs": res["epochs_run"], "best_epoch": res["best_epoch"],
            "aug": int(aug), "width": width, "params": res["params"],
            "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"], "uar": m["uar"],
            "train_time_sec": res["train_time_sec"],
            "mean_epoch_sec": res["mean_epoch_sec"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    for exp in EXPERIMENTS:
        exp_id, name = exp[0], exp[1]
        if args.only and exp_id != args.only:
            continue
        if (C.RUN_DIR / name / "result.json").exists():
            print(f"[{exp_id}] {name} already done, skipping", flush=True)
            continue
        run_one(*exp)

    df = collect()
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = C.TABLE_DIR / "experiments.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print("saved ->", out)


if __name__ == "__main__":
    main()
