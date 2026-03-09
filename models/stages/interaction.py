"""
Stage 3 — Local Cell Interaction
=================================
Input : B x 64 x 20 x 20
Output: B x 64 x 20 x 20

Novel contribution of CIN-V2.
Each cell aggregates information from its 3x3 neighborhood
using cosine similarity as attention weights.

Why cosine similarity?
  - Scale invariant (normalized vectors)
  - No learnable params needed
  - Captures semantic similarity between cells

Complexity: O(9n) vs O(n²) for full self-attention
  n = 20x20 = 400 cells
  9n = 3,600 operations vs 160,000 for self-attention

Residual connection: out + x
  Preserves original cell features while adding context
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalCellInteraction(nn.Module):

    def __init__(self):
        super().__init__()
        # No learnable parameters — pure geometric operation

    def forward(self, x):
        B, C, H, W = x.shape

        # Extract 3x3 neighborhood for every cell
        # unfold: B x (C*9) x (H*W)
        neighbors = F.unfold(x, kernel_size=3, padding=1)

        # B x C x 9 x (H*W)
        neighbors = neighbors.reshape(B, C, 9, H * W)

        # B x (H*W) x 9 x C
        neighbors = neighbors.permute(0, 3, 2, 1)

        # Center cell: B x (H*W) x 1 x C
        center = x.permute(0, 2, 3, 1)
        center = center.reshape(B, H * W, C).unsqueeze(2)

        # Cosine similarity: normalize then dot product
        neighbors_n = F.normalize(neighbors, dim=-1)
        center_n    = F.normalize(center,    dim=-1)
        sim         = F.cosine_similarity(center_n, neighbors_n, dim=-1)
        # sim: B x (H*W) x 9

        # Softmax over 9 neighbors → attention weights
        weights = F.softmax(sim, dim=-1).unsqueeze(-1)
        # weights: B x (H*W) x 9 x 1

        # Weighted sum of neighbors
        out = (neighbors * weights).sum(dim=2)
        # out: B x (H*W) x C

        # Reshape back to spatial
        out = out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        # out: B x C x H x W

        # Residual — preserve original cell features
        return out + x
