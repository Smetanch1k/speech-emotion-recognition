"""Print a compact summary of all finished runs (used to fill the report)."""
from __future__ import annotations

import json
import statistics

import pandas as pd

from . import config as C


def main() -> None:
    rows = []
    for path in sorted(C.RUN_DIR.glob("*/result.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        m = r["metrics"]
        rows.append({
            "run": r["run"], "model": r["model"], "aug": r.get("augmentation"),
            "seed": r.get("seed"), "epochs": r.get("epochs_run"), "best_epoch": r.get("best_epoch"),
            "params": r.get("params"), "acc": round(m["accuracy"], 4),
            "macro_f1": round(m["macro_f1"], 4), "uar": round(m["uar"], 4),
            "weighted_f1": round(m["weighted_f1"], 4), "time_s": round(r.get("train_time_sec", 0), 1),
        })
    df = pd.DataFrame(rows)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / "all_runs.csv", index=False, encoding="utf-8")
    print(df.to_string(index=False))

    print("\n--- aggregates (3 seeds) ---")
    for prefix, label in [("cnn_noaug_s", "CNN no-aug"), ("cnn_aug_s", "CNN aug"),
                          ("cnn_aug1e3_s", "CNN aug 1e-3"), ("crnn_aug_s", "CRNN aug")]:
        sub = df[df["run"].str.startswith(prefix)]
        if sub.empty:
            continue
        print(f"{label:12s} acc {sub['acc'].mean():.4f}±{sub['acc'].std():.4f}  "
              f"F1 {sub['macro_f1'].mean():.4f}±{sub['macro_f1'].std():.4f}  "
              f"UAR {sub['uar'].mean():.4f}±{sub['uar'].std():.4f}  n={len(sub)}")


if __name__ == "__main__":
    main()
