"""
Stage 5 — Global Context Module
=================================
Input : feat_map  B x 64 x 80 x 80  (full backbone output)
        cells     B x 64 x 20 x 20  (after stages 2-4)
Output:           B x 64 x 20 x 20

Problem this solves:
    Stages 3 and 4 only look at LOCAL 3x3 neighbors.
    A cell in the top-left has no idea what is happening
    in the bottom-right of the image.

Solution:
    1. Global Average Pool on feat_map → scene descriptor (B x 64)
       This single vector summarises the entire image content.
    2. Linear projection + SiLU → transform to cell feature space
    3. Broadcast to all 400 cells and add
    4. Sigmoid gate → each cell decides how much global context
       to absorb (cells that already have strong local features
       gate out irrelevant global info)

Why use feat_map (80x80) not cells (20x20) for GAP?
    feat_map has 4x more spatial resolution → richer global summary
    cells have already been spatially compressed

Gate design: out = cells * (1 + gate)
    gate ∈ (0, 1) via sigmoid
    minimum effect: cells * 1.0  = identity (gate=0)
    maximum effect: cells * 2.0  = double   (gate=1)
    never suppresses — only amplifies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalContextModule(nn.Module):

    def __init__(self, channels=64):
        super().__init__()

        # Projects scene descriptor into cell feature space
        self.context_proj = nn.Linear(channels, channels, bias=True)

        # Gate — each cell learns how much context to absorb
        self.gate_proj = nn.Conv2d(channels, channels,
                                   kernel_size=1, bias=True)

    def forward(self, feat_map, cells):
        # ── Global scene descriptor ──────────────────────────
        # GAP over full feature map → B x C
        scene = feat_map.mean(dim=[2, 3])

        # Project and activate → B x C
        scene = F.silu(self.context_proj(scene))

        # Broadcast to all cell positions → B x C x H x W
        scene = scene.unsqueeze(-1).unsqueeze(-1).expand_as(cells)

        # ── Inject context ───────────────────────────────────
        cells = cells + scene

        # ── Sigmoid gate ─────────────────────────────────────
        # Each cell modulates how much context it keeps
        gate = torch.sigmoid(self.gate_proj(cells))
        out  = cells * (1 + gate)

        return out
