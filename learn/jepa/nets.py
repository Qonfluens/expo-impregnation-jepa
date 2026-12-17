"""Networks. Same context encoder E_theta for the JEPA and the supervised CNN.

E_theta(x): patch [B, C, 128, 128] (C = 6, or 7 with the substance channel) -> 3 x (Conv2d stride 2, BatchNorm, ReLU)
            -> [B, 32, 16, 16] -> AdaptiveAvgPool2d(1) -> [B, 32]
            optional coarse patch [B, 6, 64, 64] (512 m at 8 m) -> same CNN design
            (own weights) -> [B, 32]                                 (multi-scale)
            tabular [B, k] -> MLP -> [B, 16]
            concat [B, 48 or 80] -> MLP -> s_x [B, d]                (d = 8)
E_y(y):     trajectory [B, 8, T] -> Conv1d k = stride = 24 (one value per day)
            -> [B, 32, T/24] -> Conv1d k3 -> AdaptiveAvgPool1d(4) -> [B, 128] -> MLP -> s_y [B, d]
P_phi:      MLP d -> 32 -> d
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _cnn(c, n_in=6):
    return nn.Sequential(
        nn.Conv2d(n_in, c[0], 5, stride=2, padding=2), nn.BatchNorm2d(c[0]), nn.ReLU(),
        nn.Conv2d(c[0], c[1], 3, stride=2, padding=1), nn.BatchNorm2d(c[1]), nn.ReLU(),
        nn.Conv2d(c[1], c[2], 3, stride=2, padding=1), nn.BatchNorm2d(c[2]), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten())


class ContextEncoder(nn.Module):
    def __init__(self, n_tab, d=8, c=(16, 32, 32), coarse=False, n_in=6):
        super().__init__()
        self.cnn = _cnn(c, n_in)
        self.cnn_coarse = _cnn(c, n_in) if coarse else None
        self.tab = nn.Sequential(nn.Linear(n_tab, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(c[2] * (2 if coarse else 1) + 16, 32), nn.ReLU(), nn.Linear(32, d))

    def features(self, patch, tab):
        """Pre-head representation [B, c[2] (x2) + 16]: the pooled CNN features
        concatenated with the tabular branch. Exposed for the capacity
        diagnostics (learn/jepa/losses.py), which read the encoder's own
        representation and not only the latent it ends on."""
        if self.cnn_coarse is not None:
            fine, coarse = patch
            feats = [self.cnn(fine), self.cnn_coarse(coarse)]
        else:
            feats = [self.cnn(patch)]
        return torch.cat(feats + [self.tab(tab)], 1)

    def forward(self, patch, tab):
        return self.head(self.features(patch, tab))


class TargetEncoder(nn.Module):
    def __init__(self, n_ch=8, d=8, day=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, 32, day, stride=day), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, traj):
        return self.net(traj)


class Predictor(nn.Module):
    def __init__(self, d=8, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, s):
        return self.net(s)


class Supervised(nn.Module):
    """Same E_theta + linear head; log_sigma for the censored (Tobit) likelihood."""

    def __init__(self, n_tab, d=8, y_mean=0.0, y_sd=1.0, coarse=False, n_in=6):
        super().__init__()
        self.enc = ContextEncoder(n_tab, d, coarse=coarse, n_in=n_in)
        self.lin = nn.Linear(d, 1)
        self.log_sigma = nn.Parameter(torch.tensor(float(np.log(y_sd))))
        # the head predicts a standardised value (train mean and SD of the target)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_sd", torch.tensor(float(y_sd)))

    def forward(self, patch, tab):
        return self.y_mean + self.y_sd * self.lin(self.enc(patch, tab)).squeeze(1)
