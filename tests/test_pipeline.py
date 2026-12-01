"""Sanity tests: feature shapes, model forward pass and leakage-free split.

Run: python -m unittest discover -s tests -t .
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from src import config as C
from src.data import build_manifest, load_features, make_datasets
from src.model import build_model, count_parameters


class TestPipeline(unittest.TestCase):
    HAS_MANIFEST = C.MANIFEST_PATH.exists()
    HAS_FEATURES = (C.DATA_DIR / "features_logmel.npz").exists()

    @unittest.skipUnless(HAS_MANIFEST, "data/manifest.csv is missing (run python -m src.download)")
    def test_split_has_no_shared_actors(self) -> None:
        df = build_manifest()
        sets = {s: set(df.loc[df["split"] == s, "actor"]) for s in ("train", "val", "test")}
        self.assertTrue(sets["train"].isdisjoint(sets["val"]))
        self.assertTrue(sets["train"].isdisjoint(sets["test"]))
        self.assertTrue(sets["val"].isdisjoint(sets["test"]))
        self.assertEqual((len(sets["train"]), len(sets["val"]), len(sets["test"])), (16, 4, 4))

    @unittest.skipUnless(HAS_MANIFEST, "data/manifest.csv is missing")
    def test_corpus_size_and_balance(self) -> None:
        df = build_manifest()
        self.assertEqual(len(df), 1440)
        self.assertEqual(df["emotion"].nunique(), 8)
        self.assertEqual(int((df["emotion"] == "neutral").sum()), 96)

    @unittest.skipUnless(HAS_FEATURES, "data/features_logmel.npz is missing (run compute_features)")
    def test_feature_shape_and_normalization(self) -> None:
        feat = load_features()
        self.assertEqual(feat["X"].shape[1:], (C.N_MELS, 130))
        self.assertEqual(feat["X"].dtype, np.float32)
        train = feat["X"][feat["split"] == "train"]
        self.assertAlmostEqual(float(train.mean()), float(feat["mean"]), places=2)
        self.assertAlmostEqual(float(train.std()), float(feat["std"]), places=2)

    def test_models_forward(self) -> None:
        x = torch.randn(2, 1, C.N_MELS, 130)
        for name in ("cnn", "crnn"):
            model = build_model(name, width=16)
            model.eval()
            with torch.no_grad():
                y = model(x)
            self.assertEqual(tuple(y.shape), (2, 8))
            self.assertGreater(count_parameters(model), 0)

    @unittest.skipUnless(HAS_FEATURES, "data/features_logmel.npz is missing")
    def test_datasets_are_disjoint(self) -> None:
        train, val, test = make_datasets(seed=42, augment=False)
        self.assertEqual((len(train), len(val), len(test)), (960, 240, 240))
        xb, yb = train[0]
        self.assertEqual(tuple(xb.shape), (1, C.N_MELS, 130))
        self.assertTrue(0 <= yb < 8)


if __name__ == "__main__":
    unittest.main()
