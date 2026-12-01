"""Prediction prototype: emotion of a single wav file.

    python -m src.predict path/to/audio.wav
    python -m src.predict audio.wav --model crnn --topk 3 --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import _load_audio, logmel
from .model import build_model

_MODEL_CACHE: dict[tuple[str, str], torch.nn.Module] = {}


def default_checkpoint(model_name: str) -> Path:
    local = C.MODEL_DIR / f"{model_name}.pt"
    if local.exists():
        return local
    return C.RUN_DIR / f"{model_name}_aug_s42" / "best.pt"


def load_model(model_name: str = "cnn", checkpoint: str | Path | None = None,
               width: int = 16) -> torch.nn.Module:
    ckpt = Path(checkpoint) if checkpoint else default_checkpoint(model_name)
    key = (str(ckpt), model_name)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    model = build_model(model_name, width=width)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def predict_file(path: str | Path, model_name: str = "cnn",
                 checkpoint: str | Path | None = None, topk: int = 3) -> dict:
    feat = np.load(C.FEATURE_PATH, allow_pickle=True)
    mean, std = float(feat["mean"]), float(feat["std"])
    x = (logmel(_load_audio(str(path))) - mean) / std
    model = load_model(model_name, checkpoint)
    with torch.no_grad():
        logits = model(torch.from_numpy(x)[None, None].float())
        probs = torch.softmax(logits, dim=1)[0].numpy()
    order = np.argsort(probs)[::-1][:topk]
    return {
        "file": str(path),
        "model": model_name,
        "prediction": C.EMOTIONS[int(order[0]) + 1][0],
        "prediction_kz": C.EMOTIONS[int(order[0]) + 1][1],
        "confidence": float(probs[order[0]]),
        "top": [
            {"emotion": C.EMOTIONS[int(i) + 1][0],
             "emotion_kz": C.EMOTIONS[int(i) + 1][1],
             "probability": float(probs[i])}
            for i in order
        ],
        "probabilities": {C.EMOTION_EN[i]: float(probs[i]) for i in range(len(C.EMOTION_EN))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--model", default="cnn", choices=["cnn", "crnn"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    out = [predict_file(p, args.model, args.checkpoint, args.topk) for p in args.audio]
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    for item in out:
        print(f"\n{item['file']}")
        print(f"  болжам: {item['prediction_kz']} ({item['prediction']}), "
              f"сенімділік {item['confidence']:.3f}")
        for t in item["top"]:
            print(f"    {t['emotion_kz']:<12} {t['probability']:.3f}")


if __name__ == "__main__":
    main()
