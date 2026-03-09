"""
losses/losses.py
=================
All CIN-V2 loss functions in one place.

Functions:
    ciou_loss   — bounding box regression loss
    focal_loss  — class prediction loss (handles class imbalance)
    obj_loss    — objectness loss (binary, all cells)

Dataset class distribution (train):
    person=952, car=263, chair=260, bottle=154,
    motorcycle=110, dog=62, laptop=63, tv=77, bus=71, cat=50
    → significant imbalance → focal loss with alpha=0.25, gamma=2.0
"""

import torch
import torch.nn.functional as F
from utils.box_ops import compute_ciou


# ── CIoU Loss ────────────────────────────────────────────────

def ciou_loss(pred_boxes, target_boxes):
    """
    CIoU loss for bounding box regression.
    Only call on positive cells (obj_target=1).

    CIoU = IoU - center_dist²/diagonal² - alpha*v
    Loss  = 1 - CIoU

    Args:
        pred_boxes  : (N, 4) predicted [x1,y1,x2,y2]
        target_boxes: (N, 4) target    [x1,y1,x2,y2]

    Returns:
        scalar — mean over N pairs. 0.0 if N=0.
    """
    if len(pred_boxes) == 0:
        return torch.tensor(0.0, requires_grad=True)

    ciou = compute_ciou(pred_boxes, target_boxes)
    return (1.0 - ciou).mean()


# ── Focal Loss ────────────────────────────────────────────────

def focal_loss(pred_logits, targets, alpha=0.25, gamma=2.0):
    """
    Focal loss for class prediction.
    Only call on positive cells (obj_target=1).

    FL(p) = -alpha * (1-p)^gamma * log(p)

    Args:
        pred_logits : (N, num_classes) raw logits (no sigmoid)
        targets     : (N,) integer class indices 0..num_classes-1
        alpha       : down-weights dominant class
        gamma       : focuses on hard examples

    Returns:
        scalar — mean over N samples. 0.0 if N=0.
    """
    if len(pred_logits) == 0:
        return torch.tensor(0.0, requires_grad=True)

    num_classes    = pred_logits.shape[1]
    target_one_hot = F.one_hot(targets, num_classes=num_classes).float()

    p   = torch.sigmoid(pred_logits)
    pt  = target_one_hot * p + (1 - target_one_hot) * (1 - p)
    at  = target_one_hot * alpha + (1 - target_one_hot) * (1 - alpha)
    bce = F.binary_cross_entropy_with_logits(
              pred_logits, target_one_hot, reduction='none')

    loss = (at * (1 - pt) ** gamma * bce).sum(dim=-1)
    return loss.mean()


# ── Objectness Loss ───────────────────────────────────────────

def obj_loss(pred_obj, obj_targets):
    """
    Objectness loss — binary cross entropy over ALL cells.

    Positive cells : obj_target = 1.0
    Negative cells : obj_target = 0.0

    Args:
        pred_obj    : (N,) or (N,1) raw objectness logits
        obj_targets : (N,) float 0.0 or 1.0

    Returns:
        scalar — mean BCE over all N cells. 0.0 if N=0.
    """
    if len(pred_obj) == 0:
        return torch.tensor(0.0, requires_grad=True)

    pred_obj    = pred_obj.reshape(-1)
    obj_targets = obj_targets.reshape(-1).float()

    return F.binary_cross_entropy_with_logits(
        pred_obj, obj_targets, reduction='mean'
    )
