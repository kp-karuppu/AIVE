"""
Stage 4 — Edge-Aware Positional Bias
======================================
Input : B x 64 x 20 x 20
Output: B x 64 x 20 x 20

Adds a learned spatial bias to the cosine similarity scores
before the softmax aggregation step.

For each of the 9 neighbors in the 3x3 grid:
    bias = λ1 * dx + λ2 * dy

Where:
    dx, dy  = normalized offset of neighbor from center cell
    λ1, λ2  = learnable scalars (only 2 params in this module)

Why this matters:
    - Horizontal edges (dx) and vertical edges (dy) have different
      importance depending on the objects in the scene
    - λ1, λ2 learn this from data — no hand-tuning needed
    - Adds spatial awareness to the interaction module with
      only 2 extra parameters

Residual connection: out + x
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalBias(nn.Module):

    def __init__(self, grid_size=20, init_value=0.1):
        super().__init__()

        # Two learnable scalars — the novel contribution
        self.lambda1 = nn.Parameter(torch.tensor(init_value))
        self.lambda2 = nn.Parameter(torch.tensor(init_value))

        # Precompute dx, dy offsets for 3x3 neighborhood
        # Order matches F.unfold: row-major, top-left to bottom-right
        # dy=-1 is top row, dy=+1 is bottom row
        offsets = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                offsets.append([dx / grid_size, dy / grid_size])

        offsets = torch.tensor(offsets, dtype=torch.float32)

        # Register as buffer — moves to GPU with .to(device),
        # not a learnable parameter
        self.register_buffer('offsets', offsets)

    def forward(self, x):
        B, C, H, W = x.shape

        # Extract 3x3 neighborhood
        neighbors = F.unfold(x, kernel_size=3, padding=1)
        neighbors = neighbors.reshape(B, C, 9, H * W)
        neighbors = neighbors.permute(0, 3, 2, 1)   # B x HW x 9 x C

        # Center cell
        center = x.permute(0, 2, 3, 1)
        center = center.reshape(B, H * W, C).unsqueeze(2)

        # Cosine similarity
        neighbors_n = F.normalize(neighbors, dim=-1)
        center_n    = F.normalize(center,    dim=-1)
        sim         = F.cosine_similarity(center_n, neighbors_n, dim=-1)
        # sim: B x HW x 9

        # Positional bias per neighbor
        dx   = self.offsets[:, 0]                       # (9,)
        dy   = self.offsets[:, 1]                       # (9,)
        bias = self.lambda1 * dx + self.lambda2 * dy    # (9,)

        # Add bias to similarity scores
        sim = sim + bias.unsqueeze(0).unsqueeze(0)

        # Weighted aggregation
        weights = F.softmax(sim, dim=-1).unsqueeze(-1)
        out     = (neighbors * weights).sum(dim=2)
        out     = out.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return out + x
