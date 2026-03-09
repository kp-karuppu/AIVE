"""
Stage 2 — Cell Extractor
========================
Input : B x 64 x 80 x 80
Output: B x 64 x 20 x 20

Converts the high-resolution feature map into a 20x20 grid
of cell descriptors using average pooling.

Each cell covers a 16x16 pixel region of the original 320x320 image.
  320 / 20 = 16 pixels per cell

Design choice: AvgPool2d (no learnable params, fast on CPU)
  kernel=4, stride=4 → 80x80 → 20x20
"""

import torch
import torch.nn as nn


class CellExtractor(nn.Module):

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)

    def forward(self, x):
        return self.pool(x)
