"""
models/cin_v2.py
=================
CIN-V2 — Cell Interaction Network V2

Wires all 7 stages into a single nn.Module.

Forward pass data flow:
  Input: B x 3 x 320 x 320

  Stage 1 — Backbone         : 3x320x320  → 64x80x80   (feat_map)
  Stage 2 — CellExtractor    : 64x80x80   → 64x20x20   (cells)
  Stage 3 — LocalInteraction : 64x20x20   → 64x20x20   (cells)
  Stage 4 — PositionalBias   : 64x20x20   → 64x20x20   (cells)
  Stage 5 — GlobalContext    : feat_map + cells → 64x20x20
  Stage 6 — FeaturePyramid  : 64x20x20   → P3, P4, P5
  Stage 7 — DetectorHead     : P3/P4/P5   → out3, out4, out5

Output:
  out3 : B x 15 x 20 x 20   (small objects)
  out4 : B x 15 x 10 x 10   (medium objects)
  out5 : B x 15 x  5 x  5   (large objects)

  15 = 4 (box) + 1 (obj) + 10 (classes)
  All outputs are raw logits — no sigmoid applied here.
"""

import torch
import torch.nn as nn

from models.stages.backbone        import Backbone
from models.stages.cell_extractor  import CellExtractor
from models.stages.interaction     import LocalCellInteraction
from models.stages.positional_bias import PositionalBias
from models.stages.context         import GlobalContextModule
from models.stages.pyramid         import FeaturePyramid
from models.stages.detector        import DetectorHead


class CINV2(nn.Module):

    def __init__(self, num_classes=10, channels=64):
        super().__init__()
        self.num_classes = num_classes
        self.channels    = channels

        self.backbone    = Backbone()
        self.extractor   = CellExtractor()
        self.interaction = LocalCellInteraction()
        self.pos_bias    = PositionalBias(grid_size=20)
        self.context     = GlobalContextModule(channels=channels)
        self.pyramid     = FeaturePyramid(channels=channels)
        self.head        = DetectorHead(channels=channels,
                                        num_classes=num_classes)

    def forward(self, x):
        # Stage 1 — backbone features
        feat_map = self.backbone(x)              # B x 64 x 80 x 80

        # Stage 2 — compress to cell grid
        cells = self.extractor(feat_map)         # B x 64 x 20 x 20

        # Stage 3 — local cell interaction (novel contribution)
        cells = self.interaction(cells)          # B x 64 x 20 x 20

        # Stage 4 — edge-aware positional bias (novel contribution)
        cells = self.pos_bias(cells)             # B x 64 x 20 x 20

        # Stage 5 — global context injection
        cells = self.context(feat_map, cells)    # B x 64 x 20 x 20

        # Stage 6 — feature pyramid
        p3, p4, p5 = self.pyramid(cells)         # 20x20, 10x10, 5x5

        # Stage 7 — detection head
        out3, out4, out5 = self.head(p3, p4, p5) # B x 15 x H x W

        return out3, out4, out5
