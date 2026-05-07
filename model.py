"""Lightweight multi-modal model for TaxiBoss action prediction."""

from __future__ import annotations

import torch
from torch import nn


class ConvBranch(nn.Module):
    def __init__(self, in_channels: int, out_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TaxiBossNet(nn.Module):
    """Static-shape-friendly model with two image branches and speed input."""

    def __init__(self) -> None:
        super().__init__()
        self.main_branch = ConvBranch(in_channels=4, out_features=64)
        self.minimap_branch = ConvBranch(in_channels=4, out_features=48)
        self.speed_branch = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 8),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 + 48 + 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(64, 4),
        )

    def forward(
        self, main: torch.Tensor, minimap: torch.Tensor, speed: torch.Tensor
    ) -> torch.Tensor:
        if main.ndim != 4 or minimap.ndim != 4 or speed.ndim != 2:
            raise ValueError(
                f"expected main/minimap [B,C,H,W] and speed [B,1], got "
                f"{tuple(main.shape)}, {tuple(minimap.shape)}, {tuple(speed.shape)}"
            )
        main_features = self.main_branch(main)
        minimap_features = self.minimap_branch(minimap)
        speed_features = self.speed_branch(speed)
        features = torch.cat([main_features, minimap_features, speed_features], dim=1)
        return self.classifier(features)


def build_model() -> TaxiBossNet:
    return TaxiBossNet()
