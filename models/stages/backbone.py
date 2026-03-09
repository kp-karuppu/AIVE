"""
Stage 1 — Backbone
==================
Input : B x 3  x 320 x 320
Output: B x 64 x  80 x  80

Two blocks:
  block1 — Standard Conv3x3 stride=2  (3  -> 32)
            RGB needs full channel mixing, depthwise on 3ch is too weak
  block2 — Depthwise Separable stride=2  (32 -> 64)
            Efficient from here onwards

Normalization : GroupNorm(8) — batch-size independent, stable on CPU
Activation    : SiLU — smooth gradient, better than ReLU for detection
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Depthwise Separable Conv + GroupNorm + SiLU.
    Used throughout the entire project from Stage 1 onwards.

    dw  : depthwise  — spatial mixing  (groups=in_channels)
    pw  : pointwise  — channel mixing  (1x1)
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw   = nn.Conv2d(in_channels, in_channels,
                              kernel_size=3, stride=stride,
                              padding=1, groups=in_channels,
                              bias=False)
        self.pw   = nn.Conv2d(in_channels, out_channels,
                              kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class Backbone(nn.Module):

    def __init__(self):
        super().__init__()

        # Block 1 — standard conv (3 RGB channels need full mixing)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2,
                      padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True)
        )

        # Block 2 — depthwise separable (efficient from here on)
        self.block2 = ConvBlock(32, 64, stride=2)

    def forward(self, x):
        x = self.block1(x)   # B x 32 x 160 x 160
        x = self.block2(x)   # B x 64 x  80 x  80
        return x
