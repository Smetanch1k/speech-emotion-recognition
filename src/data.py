"""RAVDESS manifest, log-mel features and torch datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from . import config as C

# RAVDESS file name: modality-vocal_channel-emotion-intensity-statement-repetition-actor.wav
INTENSITY = {"01": "normal", "02": "strong"}
STATEMENT = {"01": "kids", "02": "dogs"}


def parse_name(path) -> dict | None:
    stem = path.stem
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    modality, vocal, emotion, intensity, statement, repetition, actor = parts
    if modality != "03":
        return None  # keep speech only, video files are skipped
    emotion = int(emotion)
    if emotion not in C.EMOTIONS:
        return None
    actor = int(actor)
    return {
        "path": Path(path).relative_to(C.ROOT).as_posix(),
        "emotion_id": emotion,
        "emotion": C.EMOTIONS[emotion][0],
        "emotion_kz": C.EMOTIONS[emotion][1],
        "intensity": INTENSITY.get(intensity, intensity),
        "statement": STATEMENT.get(statement, statement),
        "repetition": int(repetition),
        "actor": actor,
        "gender": "male" if actor % 2 == 0 else "female",
        "split": C.split_of(actor),
    }


def build_manifest(force: bool = False) -> pd.DataFrame:
    if C.MANIFEST_PATH.exists() and not force:
        return pd.read_csv(C.MANIFEST_PATH)
    rows = []
    for path in sorted(C.DATA_DIR.rglob("*.wav")):
        item = parse_name(path)
        if item is not None:
            rows.append(item)
    if not rows:
        raise FileNotFoundError(
            f"No RAVDESS wav files under {C.DATA_DIR}. Run `python -m src.download` first."
        )
    df = pd.DataFrame(rows).sort_values(["actor", "emotion_id", "path"]).reset_index(drop=True)
    C.DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.MANIFEST_PATH, index=False, encoding="utf-8")
    return df


def _load_audio(path: str) -> np.ndarray:
    y, sr = sf.read(C.resolve_path(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != C.SAMPLE_RATE:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=C.SAMPLE_RATE)
    return y


def _fix_length(y: np.ndarray) -> np.ndarray:
    n = int(round(C.SAMPLE_RATE * C.DURATION))
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    return np.pad(y, (0, n - len(y)))


def logmel(y: np.ndarray) -> np.ndarray:
    import librosa

    y = _fix_length(y)
    mel = librosa.feature.melspectrogram(
        y=y, sr=C.SAMPLE_RATE, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH,
        n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0,
    )
    db = librosa.power_to_db(mel, ref=np.max)
    return db.astype(np.float32)


def compute_features(force: bool = False) -> dict:
    """Cache one fixed-size log-mel patch per utterance."""
    if C.FEATURE_PATH.exists() and not force:
        cache = np.load(C.FEATURE_PATH, allow_pickle=True)
        return {k: cache[k] for k in cache.files}

    df = build_manifest()
    feats = []
    for i, path in enumerate(df["path"]):
        feats.append(logmel(_load_audio(path)))
        if (i + 1) % 200 == 0:
            print(f"  features {i + 1}/{len(df)}", flush=True)
    X = np.stack(feats)  # (N, n_mels, frames)
    y = df["emotion_id"].to_numpy(np.int64) - 1
    split = df["split"].to_numpy()
    actors = df["actor"].to_numpy(np.int64)

    train = split == "train"
    mean = float(X[train].mean())
    std = float(X[train].std())

    C.FEATURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        C.FEATURE_PATH, X=X, y=y, split=split, actors=actors,
        mean=np.float32(mean), std=np.float32(std),
        paths=df["path"].to_numpy(),
    )
    return {
        "X": X, "y": y, "split": split, "actors": actors,
        "mean": np.float32(mean), "std": np.float32(std),
        "paths": df["path"].to_numpy(),
    }


def load_features() -> dict:
    return compute_features()


class SERDataset(Dataset):
    """Log-mel patches with optional on-the-fly augmentation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mean: float,
        std: float,
        augment: bool = False,
        seed: int = 0,
    ):
        self.X = X
        self.y = y
        self.mean = float(mean)
        self.std = float(std)
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.y)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _augment(self, x: np.ndarray, idx: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed * 100_003 + self.epoch * 1_009 + idx)
        n_mels, n_frames = x.shape
        # random circular time shift (up to +-0.4 s)
        shift = int(rng.integers(-18, 19))
        x = np.roll(x, shift, axis=1)
        # random gain
        x = x + rng.uniform(-4.0, 4.0)
        # SpecAugment: frequency and time masking
        for _ in range(2):
            w = int(rng.integers(1, 7))
            f0 = int(rng.integers(0, n_mels - w))
            x[f0:f0 + w, :] = x.min()
        for _ in range(2):
            w = int(rng.integers(1, 19))
            t0 = int(rng.integers(0, n_frames - w))
            x[:, t0:t0 + w] = x.min()
        # light additive noise in the dB domain
        x = x + rng.normal(0.0, 0.4, size=x.shape).astype(np.float32)
        return x

    def __getitem__(self, idx: int):
        x = self.X[idx].astype(np.float32, copy=True)
        if self.augment:
            x = self._augment(x, idx)
        x = (x - self.mean) / self.std
        return torch.from_numpy(x).unsqueeze(0), int(self.y[idx])


def make_datasets(seed: int = 42, augment: bool = True):
    feat = load_features()
    X, y, split = feat["X"], feat["y"], feat["split"]
    mean, std = float(feat["mean"]), float(feat["std"])
    train = SERDataset(X[split == "train"], y[split == "train"], mean, std, augment, seed)
    val = SERDataset(X[split == "val"], y[split == "val"], mean, std, False, seed)
    test = SERDataset(X[split == "test"], y[split == "test"], mean, std, False, seed)
    return train, val, test


def split_arrays():
    feat = load_features()
    X, y, split = feat["X"], feat["y"], feat["split"]
    out = {}
    for name in ("train", "val", "test"):
        m = split == name
        out[name] = (X[m], y[m], feat["actors"][m])
    out["mean"] = float(feat["mean"])
    out["std"] = float(feat["std"])
    out["paths"] = feat["paths"]
    out["split"] = split
    return out
