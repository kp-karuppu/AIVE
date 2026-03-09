"""
utils/box_ops.py
=================
Box utility functions used throughout the project.

All boxes in [x1, y1, x2, y2] format unless stated otherwise.
All coordinates normalized to [0, 1] unless stated otherwise.

Functions:
    decode_predictions  — raw head output → [x1,y1,x2,y2] boxes
    encode_targets      — [x1,y1,x2,y2] → (dx,dy,dw,dh) for loss
    compute_iou         — N×M IoU matrix between two box sets
    compute_ciou        — CIoU for loss computation
    clip_boxes          — clamp boxes to [0,1]
    box_area            — area of boxes
    xywh_to_xyxy        — convert [cx,cy,w,h] → [x1,y1,x2,y2]
    xyxy_to_xywh        — convert [x1,y1,x2,y2] → [cx,cy,w,h]
"""

import torch
import math


def box_area(boxes):
    """
    Area of boxes.
    Args:
        boxes: (N, 4) in [x1, y1, x2, y2]
    Returns:
        (N,) area tensor
    """
    return (boxes[:, 2] - boxes[:, 0]).clamp(0) * \
           (boxes[:, 3] - boxes[:, 1]).clamp(0)


def xywh_to_xyxy(boxes):
    """
    [cx, cy, w, h] → [x1, y1, x2, y2]
    Args:
        boxes: (..., 4)
    Returns:
        (..., 4)
    """
    x1 = boxes[..., 0] - boxes[..., 2] / 2
    y1 = boxes[..., 1] - boxes[..., 3] / 2
    x2 = boxes[..., 0] + boxes[..., 2] / 2
    y2 = boxes[..., 1] + boxes[..., 3] / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


def xyxy_to_xywh(boxes):
    """
    [x1, y1, x2, y2] → [cx, cy, w, h]
    Args:
        boxes: (..., 4)
    Returns:
        (..., 4)
    """
    cx = (boxes[..., 0] + boxes[..., 2]) / 2
    cy = (boxes[..., 1] + boxes[..., 3]) / 2
    w  =  boxes[..., 2] - boxes[..., 0]
    h  =  boxes[..., 3] - boxes[..., 1]
    return torch.stack([cx, cy, w, h], dim=-1)


def clip_boxes(boxes):
    """
    Clamp boxes to [0, 1] range.
    Args:
        boxes: (..., 4) in [x1, y1, x2, y2]
    Returns:
        (..., 4) clamped
    """
    return boxes.clamp(0.0, 1.0)


def decode_predictions(raw, grid_size, stride, input_size=320):
    """
    Decode raw detector head output into [x1, y1, x2, y2] boxes.

    Raw output layout per cell: [dx, dy, dw, dh, obj, cls...]
      dx, dy  — offset from cell center, in [0,1] via sigmoid
      dw, dh  — log-space size relative to cell size

    Args:
        raw        : (B, 15, H, W) raw head output
        grid_size  : H = W (e.g. 20, 10, 5)
        stride     : pixels per cell (16, 32, 64)
        input_size : image size in pixels (320)

    Returns:
        boxes : (B, H*W, 4) in [x1,y1,x2,y2] normalized [0,1]
        obj   : (B, H*W, 1) objectness logits
        cls   : (B, H*W, num_classes) class logits
    """
    B, C, H, W = raw.shape
    device     = raw.device

    # Split channels
    box_raw = raw[:, 0:4, :, :]    # B x 4 x H x W
    obj_raw = raw[:, 4:5, :, :]    # B x 1 x H x W
    cls_raw = raw[:, 5:,  :, :]    # B x num_classes x H x W

    # Build cell center grid — normalized to [0,1]
    gy, gx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing='ij'
    )
    # Cell centers in normalized coords
    cx = (gx + 0.5) / grid_size    # (H, W)
    cy = (gy + 0.5) / grid_size    # (H, W)

    # Decode offsets — sigmoid keeps dx,dy within cell
    dx = torch.sigmoid(box_raw[:, 0, :, :])   # B x H x W
    dy = torch.sigmoid(box_raw[:, 1, :, :])
    dw = box_raw[:, 2, :, :]                   # log-space
    dh = box_raw[:, 3, :, :]

    # Cell size in normalized coords
    cell = stride / input_size

    # Predicted center and size
    pred_cx = cx.unsqueeze(0) + (dx - 0.5) * cell
    pred_cy = cy.unsqueeze(0) + (dy - 0.5) * cell
    pred_w  = torch.exp(dw.clamp(-4, 4)) * cell
    pred_h  = torch.exp(dh.clamp(-4, 4)) * cell

    # Convert to [x1, y1, x2, y2]
    x1 = pred_cx - pred_w / 2
    y1 = pred_cy - pred_h / 2
    x2 = pred_cx + pred_w / 2
    y2 = pred_cy + pred_h / 2

    boxes = torch.stack([x1, y1, x2, y2], dim=-1)          # B x H x W x 4
    boxes = boxes.reshape(B, H * W, 4)
    boxes = clip_boxes(boxes)

    obj = obj_raw.permute(0, 2, 3, 1).reshape(B, H * W, 1)
    cls = cls_raw.permute(0, 2, 3, 1).reshape(B, H * W, -1)

    return boxes, obj, cls


def compute_iou(boxes1, boxes2):
    """
    Compute IoU between two sets of boxes.

    Args:
        boxes1: (N, 4) in [x1, y1, x2, y2]
        boxes2: (M, 4) in [x1, y1, x2, y2]

    Returns:
        iou: (N, M) IoU matrix
    """
    area1 = box_area(boxes1)   # (N,)
    area2 = box_area(boxes2)   # (M,)

    # Intersection
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w   = (inter_x2 - inter_x1).clamp(0)
    inter_h   = (inter_y2 - inter_y1).clamp(0)
    inter_area = inter_w * inter_h    # (N, M)

    union = area1[:, None] + area2[None, :] - inter_area
    iou   = inter_area / union.clamp(min=1e-6)

    return iou


def compute_ciou(pred_boxes, target_boxes):
    """
    CIoU between paired boxes (for loss).
    Both inputs must be same shape (N, 4) in [x1,y1,x2,y2].

    CIoU = IoU - (center_dist² / diagonal²) - alpha * v
    where v measures aspect ratio consistency.

    Args:
        pred_boxes  : (N, 4)
        target_boxes: (N, 4)

    Returns:
        ciou: (N,) per-pair CIoU values in [-1, 1]
    """
    # Areas
    pred_area   = box_area(pred_boxes)
    target_area = box_area(target_boxes)

    # Intersection
    inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])

    inter_w    = (inter_x2 - inter_x1).clamp(0)
    inter_h    = (inter_y2 - inter_y1).clamp(0)
    inter_area = inter_w * inter_h

    union = pred_area + target_area - inter_area
    iou   = inter_area / union.clamp(min=1e-6)

    # Center distance²
    pred_cx   = (pred_boxes[:, 0]   + pred_boxes[:, 2])   / 2
    pred_cy   = (pred_boxes[:, 1]   + pred_boxes[:, 3])   / 2
    target_cx = (target_boxes[:, 0] + target_boxes[:, 2]) / 2
    target_cy = (target_boxes[:, 1] + target_boxes[:, 3]) / 2

    center_dist2 = (pred_cx - target_cx) ** 2 + \
                   (pred_cy - target_cy) ** 2

    # Enclosing box diagonal²
    enc_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    enc_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    enc_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    enc_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])

    diag2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2
    diag2 = diag2.clamp(min=1e-6)

    # Aspect ratio consistency term v
    pred_w   = (pred_boxes[:, 2]   - pred_boxes[:, 0]).clamp(min=1e-6)
    pred_h   = (pred_boxes[:, 3]   - pred_boxes[:, 1]).clamp(min=1e-6)
    target_w = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=1e-6)
    target_h = (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=1e-6)

    v     = (4 / (math.pi ** 2)) * \
            (torch.atan(target_w / target_h) - torch.atan(pred_w / pred_h)) ** 2
    alpha = v / (1 - iou + v).clamp(min=1e-6)

    ciou = iou - center_dist2 / diag2 - alpha * v
    return ciou
