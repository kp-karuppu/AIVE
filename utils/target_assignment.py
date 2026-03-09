"""
utils/target_assignment.py
===========================
Assigns ground truth boxes to cells at each FPN scale.

Strategy:
  Primary   — assign cell if its center falls inside the GT box
  Fallback1 — if no cell center inside box (tiny object),
              expand to cells within 1.5 * stride radius
  Fallback2 — if still nothing, assign nearest single cell

This handles:
  - Normal objects    → standard center-point assignment
  - Border objects    → radius catches nearby cells
  - Tiny objects      → nearest cell fallback

Box format: all boxes normalized to [0, 1]
Label format: integer class indices 0..num_classes-1

Functions:
    assign_targets_single_scale  — assign GT to one scale grid
    assign_targets_all_scales    — assign GT to all 3 scales
"""

import torch


def assign_targets_single_scale(gt_boxes, gt_labels, grid_size, stride,
                                 input_size=320, radius=1.5):
    """
    Assign GT boxes to cells on a single scale grid.

    Args:
        gt_boxes   : (N, 4) GT boxes [x1,y1,x2,y2] normalized [0,1]
                     Empty tensor (0,4) if no objects in image
        gt_labels  : (N,)  integer class indices
        grid_size  : int, e.g. 20, 10, 5
        stride     : int, pixels per cell (16, 32, 64)
        input_size : int, image size in pixels (320)
        radius     : float, fallback radius in cell units

    Returns:
        obj_targets : (grid_size, grid_size)       float 0/1
        box_targets : (grid_size, grid_size, 4)    [x1,y1,x2,y2]
        cls_targets : (grid_size, grid_size)        long, class idx (-1=bg)
    """
    device = gt_boxes.device if len(gt_boxes) > 0 else torch.device('cpu')

    obj_targets = torch.zeros(grid_size, grid_size,
                              dtype=torch.float32, device=device)
    box_targets = torch.zeros(grid_size, grid_size, 4,
                              dtype=torch.float32, device=device)
    cls_targets = torch.full((grid_size, grid_size), -1,
                             dtype=torch.long, device=device)

    if len(gt_boxes) == 0:
        return obj_targets, box_targets, cls_targets

    # Cell center grid in normalized [0,1] coords
    cell_size = 1.0 / grid_size
    gy, gx    = torch.meshgrid(
        torch.arange(grid_size, device=device, dtype=torch.float32),
        torch.arange(grid_size, device=device, dtype=torch.float32),
        indexing='ij'
    )
    cx = (gx + 0.5) * cell_size    # (G, G)
    cy = (gy + 0.5) * cell_size    # (G, G)

    # Radius in normalized coords
    radius_norm = radius * (stride / input_size)

    for i in range(len(gt_boxes)):
        box   = gt_boxes[i]     # [x1, y1, x2, y2]
        label = gt_labels[i].item()

        x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
        obj_cx = (x1 + x2) / 2
        obj_cy = (y1 + y2) / 2

        # Primary: cells whose center falls inside the GT box
        inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)

        # Fallback 1: radius expansion for small/border objects
        if inside.sum() == 0:
            dist2  = (cx - obj_cx) ** 2 + (cy - obj_cy) ** 2
            inside = dist2 < radius_norm ** 2

        # Fallback 2: nearest single cell
        if inside.sum() == 0:
            dist2     = (cx - obj_cx) ** 2 + (cy - obj_cy) ** 2
            min_idx   = dist2.reshape(-1).argmin()
            iy        = min_idx // grid_size
            ix        = min_idx  % grid_size
            inside[iy, ix] = True

        # Assign to all selected cells
        obj_targets[inside] = 1.0
        box_targets[inside] = box
        cls_targets[inside] = label

    return obj_targets, box_targets, cls_targets


def assign_targets_all_scales(gt_boxes, gt_labels,
                               scales=[20, 10, 5],
                               strides=[16, 32, 64],
                               input_size=320,
                               radius=1.5):
    """
    Assign GT boxes to all FPN scales.

    Args:
        gt_boxes   : (N, 4) GT boxes [x1,y1,x2,y2] normalized [0,1]
        gt_labels  : (N,)   integer class indices
        scales     : list of grid sizes [20, 10, 5]
        strides    : list of strides   [16, 32, 64]
        input_size : int
        radius     : float

    Returns:
        list of (obj_targets, box_targets, cls_targets) per scale
    """
    results = []
    for grid_size, stride in zip(scales, strides):
        result = assign_targets_single_scale(
            gt_boxes, gt_labels,
            grid_size=grid_size,
            stride=stride,
            input_size=input_size,
            radius=radius
        )
        results.append(result)
    return results
