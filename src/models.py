"""
CNN architectures for CIFAR-10 cat/dog classification.

Two models:
  - SmallCNN: minimal baseline (2 conv blocks, GAP, 1 FC)
  - BetterCNN: improved model (3 conv blocks + BatchNorm, GAP, 2 FC + Dropout)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Minimal CNN baseline.

    Architecture:
        Conv2d(3→16, 3×3) → ReLU → MaxPool2d(2)
        Conv2d(16→32, 3×3) → ReLU → MaxPool2d(2)
        AdaptiveAvgPool2d(1) → Linear(32→2)
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.gap(x).squeeze(-1).squeeze(-1)
        return self.fc(x)


class BetterCNN(nn.Module):
    """Improved CNN with BatchNorm, deeper features, and Dropout.

    Architecture:
        Conv2d(3→32)  + BN + ReLU + MaxPool2d(2)
        Conv2d(32→64) + BN + ReLU + MaxPool2d(2)
        Conv2d(64→128)+ BN + ReLU + MaxPool2d(2)
        AdaptiveAvgPool2d(1)
        Linear(128→64) + ReLU + Dropout(0.5) + Linear(64→2)
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).squeeze(-1).squeeze(-1)
        return self.classifier(x)
