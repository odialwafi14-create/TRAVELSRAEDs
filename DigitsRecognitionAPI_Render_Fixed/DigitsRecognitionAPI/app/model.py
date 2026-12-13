"""Compact CRNN model. Input: Bx3x64x192, output: BxTx11 logits."""
import torch
from torch import nn


class CRNN(nn.Module):
    def __init__(self, num_classes: int = 11, hidden_size: int = 96):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, 3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, 3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.sequence = nn.GRU(192, hidden_size, num_layers=2,
                               bidirectional=True, batch_first=True,
                               dropout=0.15)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.features(images).squeeze(2).transpose(1, 2)
        x, _ = self.sequence(x)
        return self.classifier(x)
