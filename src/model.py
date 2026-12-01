"""Model zoo for speech emotion recognition on log-mel spectrograms."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, pool: tuple[int, int] | None = (2, 2), dropout: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(pool) if pool else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return self.drop(self.pool(self.body(x)))


class CNN(nn.Module):
    """Compact VGG-style CNN with global average pooling."""

    def __init__(self, n_classes: int = 8, width: int = 24, dropout: float = 0.4):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            ConvBlock(1, w),
            ConvBlock(w, w * 2),
            ConvBlock(w * 2, w * 4),
            ConvBlock(w * 4, w * 4, pool=None),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def embed(self, x):
        return self.head[:-1](self.features(x))

    def forward(self, x):
        return self.head(self.features(x))


class AttentionPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, h):                     # (B, T, D)
        w = torch.softmax(self.scorer(h), dim=1)
        return (w * h).sum(dim=1)


class CRNN(nn.Module):
    """CNN front-end + bidirectional LSTM + attention pooling."""

    def __init__(self, n_classes: int = 8, width: int = 24, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            ConvBlock(1, w, pool=(2, 2)),
            ConvBlock(w, w * 2, pool=(2, 2)),
            ConvBlock(w * 2, w * 4, pool=(2, 1)),
        )
        self.rnn = nn.LSTM(
            input_size=w * 4, hidden_size=hidden, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.2,
        )
        self.att = AttentionPooling(hidden * 2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, 128),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(128, n_classes))

    def embed(self, x):
        f = self.features(x)                  # (B, C, F, T)
        f = f.mean(dim=2).transpose(1, 2)     # (B, T, C)
        h, _ = self.rnn(f)
        return self.att(h)

    def forward(self, x):
        return self.head(self.embed(x))


def build_model(name: str, n_classes: int = 8, dropout: float | None = None,
                width: int = 24) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return CNN(n_classes=n_classes, width=width, dropout=0.4 if dropout is None else dropout)
    if name == "crnn":
        return CRNN(n_classes=n_classes, width=width, dropout=0.3 if dropout is None else dropout)
    raise ValueError(f"unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
