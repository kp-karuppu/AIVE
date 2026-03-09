"""
Stage 6 — Feature Pyramid Network
===================================
Input : B x 64 x 20 x 20  (cells after stage 5)
Output: P3 (20x20), P4 (10x10), P5 (5x5)

Architecture:
  Bottom-up path  — stride-2 convs to build multi-scale features
    c3 = input         20x20
    c4 = down1(c3)     10x10
    c5 = down2(c4)      5x5

  Top-down path   — upsample + fuse for richer features
    p5 = c5
    p4 = fuse_p4(upsample(p5) + skip_p4(c4))
    p3 = fuse_p3(upsample(p4) + skip_p3(c3))

Why FPN?
  Small objects  → best detected at P3 (fine-grained, 20x20)
  Medium objects → best detected at P4 (10x10)
  Large objects  → best detected at P5 (coarse,  5x5)

  Top-down fusion ensures P3 benefits from semantic context
  computed at P5 — combines low-level detail with high-level semantics.

Design choices:
  DepthwiseSepConv for fusion — CPU efficient
  Nearest-neighbor upsample  — no learned params, fast
  1x1 skip connections       — align features before adding
  GroupNorm(8) throughout    — batch-size independent
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseConv(nn.Module):
    """
    Depthwise Separable Conv + GroupNorm + SiLU.
    Used for FPN fusion layers — efficient alternative to Conv3x3.
    """

    def __init__(self, channels):
        super().__init__()
        self.dw   = nn.Conv2d(channels, channels, kernel_size=3,
                              padding=1, groups=channels, bias=False)
        self.pw   = nn.Conv2d(channels, channels,
                              kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, channels)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class FeaturePyramid(nn.Module):

    def __init__(self, channels=64):
        super().__init__()

        # Bottom-up: stride-2 downsampling
        self.down1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True)
        )

        # Top-down fusion
        self.fuse_p4 = DepthwiseConv(channels)
        self.fuse_p3 = DepthwiseConv(channels)

        # Skip connections — 1x1 to align features before add
        self.skip_p4 = nn.Conv2d(channels, channels, kernel_size=1)
        self.skip_p3 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        # Bottom-up
        c3 = x                    # B x 64 x 20 x 20
        c4 = self.down1(c3)       # B x 64 x 10 x 10
        c5 = self.down2(c4)       # B x 64 x  5 x  5

        # Top-down
        p5    = c5
        p5_up = F.interpolate(p5, scale_factor=2, mode='nearest')
        p4    = self.fuse_p4(p5_up + self.skip_p4(c4))

        p4_up = F.interpolate(p4, scale_factor=2, mode='nearest')
        p3    = self.fuse_p3(p4_up + self.skip_p3(c3))

        return p3, p4, p5
