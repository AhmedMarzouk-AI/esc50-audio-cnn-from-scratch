"""The model: a small CNN trained from scratch, no pretrained weights anywhere.

Design notes (these are the decisions an interviewer will ask about):

* 4 conv blocks, each conv-BN-ReLU-conv-BN-ReLU-maxpool. Two 3x3 convs per
  block give the receptive field of a 5x5 conv with fewer parameters.
* Global average+max pooling instead of a flatten: 64x108 input would give a
  100k+ parameter classifier head on a flatten, which is exactly the part that
  overfits on 1,600 training clips.
* Dropout before the classifier, and label smoothing in the loss, because the
  dataset is small (2,000 clips total, 1,600 per fold).
* ~0.5M parameters, so it trains on one CPU core in minutes per fold.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class AudioCNN(nn.Module):
    """Small VGG-style CNN for log-mel input of shape (batch, 1, n_mels, n_frames)."""

    def __init__(self, n_classes: int = 50, channels: tuple[int, ...] = (32, 64, 128, 128),
                 dropout: float = 0.3):
        super().__init__()
        blocks = []
        in_ch = 1
        for ch in channels:
            blocks.append(ConvBlock(in_ch, ch))
            in_ch = ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch * 2, n_classes),
        )

    def forward(self, x):
        # x: (batch, n_mels, n_frames) -> (batch, 1, n_mels, n_frames)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        f = self.features(x)
        avg = self.pool(f).flatten(1)
        mx = torch.amax(f.flatten(2), dim=2)
        return self.head(torch.cat([avg, mx], dim=1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
