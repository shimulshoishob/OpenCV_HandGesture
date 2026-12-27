"""Small temporal networks over feature sequences shaped (batch, features, time)."""

from __future__ import annotations

import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, features: int, classes: int, width: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(features, width, 3, padding=1), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1), nn.BatchNorm1d(width), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x).mean(dim=2))


class _CausalBlock(nn.Module):
    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.norm = nn.BatchNorm1d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.norm(self.conv(nn.functional.pad(x, (self.pad, 0)))))


class TCN(nn.Module):
    """Causal dilated network; the prediction uses only past and current frames."""

    def __init__(self, features: int, classes: int, width: int = 64) -> None:
        super().__init__()
        self.stem = nn.Conv1d(features, width, 1)
        self.blocks = nn.Sequential(*[_CausalBlock(width, d) for d in (1, 2, 4)])
        self.head = nn.Linear(width, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x))[:, :, -1])
