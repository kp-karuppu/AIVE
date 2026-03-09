"""
Stage 7 — Detection Head
==========================
Input : P3 (B x 64 x 20 x 20)
        P4 (B x 64 x 10 x 10)
        P5 (B x 64 x  5 x  5)

Output per scale:
    B x (4 + 1 + num_classes) x H x W
    = B x 15 x H x W  (for 10 classes)

    4  → box offsets  (dx, dy, dw, dh) — raw, decoded later
    1  → objectness   (sigmoid in loss, raw here)
    10 → class logits (sigmoid in loss, raw here)

Design:
  Shared head — same weights applied to all 3 scales.
  This reduces params and forces scale-invariant features.

  Two DepthwiseSepConv layers for feature refinement,
  then a final Conv1x1 to project to output channels.

  Raw outputs — no sigmoid/softmax applied here.
  Activations are applied inside the loss functions
  and during inference decoding.

Output layout per cell:
  [:, 0:4,  :, :]  → box    (dx, dy, dw, dh)
  [:, 4:5,  :, :]  → obj    (objectness logit)
  [:, 5:15, :, :]  → cls    (class logits)
"""

import torch
import torch.nn as nn


class DepthwiseSepConv(nn.Module):
    """Depthwise Separable Conv + GroupNorm + SiLU."""

    def __init__(self, channels):
        super().__init__()
        self.dw   = nn.Conv2d(channels, channels, kernel_size=3,
                              padding=1, groups=channels, bias=False)
        self.pw   = nn.Conv2d(channels, channels,
                              kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, channels)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.pw(self.dw(x))))


class DetectorHead(nn.Module):

    def __init__(self, channels=64, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        out_channels     = 4 + 1 + num_classes   # 15 for 10 classes

        # Shared feature refinement — same weights for all scales
        self.refine = nn.Sequential(
            DepthwiseSepConv(channels),
            DepthwiseSepConv(channels),
        )

        # Final projection — raw logits, no activation
        self.predict = nn.Conv2d(channels, out_channels, kernel_size=1)

    def forward_single(self, x):
        """Apply head to one scale."""
        x = self.refine(x)
        x = self.predict(x)
        return x

    def forward(self, p3, p4, p5):
        """Apply shared head to all 3 scales."""
        out3 = self.forward_single(p3)   # B x 15 x 20 x 20
        out4 = self.forward_single(p4)   # B x 15 x 10 x 10
        out5 = self.forward_single(p5)   # B x 15 x  5 x  5
        return out3, out4, out5
