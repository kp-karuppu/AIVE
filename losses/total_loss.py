"""
losses/total_loss.py
=====================
Combines ciou + focal + obj losses across all 3 FPN scales.

Total loss = w_ciou * L_ciou + w_focal * L_focal + w_obj * L_obj

Default weights (from config):
    w_ciou  = 2.0  — box regression weighted higher
    w_focal = 1.0
    w_obj   = 1.0

Flow per scale:
  1. Get raw predictions (B x 15 x H x W)
  2. Get target assignment for this scale
  3. Flatten to per-cell tensors
  4. Separate positive cells (obj=1) for ciou + focal
  5. Use all cells for obj loss
  6. Accumulate weighted losses

Returns individual loss components for logging.
"""

import torch
from losses.losses          import ciou_loss, focal_loss, obj_loss
from utils.box_ops          import decode_predictions
from utils.target_assignment import assign_targets_all_scales


# Grid sizes and strides for P3, P4, P5
SCALES  = [20, 10, 5]
STRIDES = [16, 32, 64]


def total_loss(predictions, gt_boxes_list, gt_labels_list,
               w_ciou=2.0, w_focal=1.0, w_obj=1.0,
               focal_alpha=0.25, focal_gamma=2.0,
               input_size=320, radius=1.5):
    """
    Compute total loss over a batch.

    Args:
        predictions    : list of 3 tensors [out3, out4, out5]
                         each (B, 15, H, W)
        gt_boxes_list  : list of B tensors, each (N_i, 4) normalized
        gt_labels_list : list of B tensors, each (N_i,) int class idx
        w_ciou         : float, CIoU loss weight
        w_focal        : float, focal loss weight
        w_obj          : float, obj loss weight
        focal_alpha    : float
        focal_gamma    : float
        input_size     : int
        radius         : float, target assignment radius

    Returns:
        loss_total : scalar tensor (differentiable)
        loss_ciou  : scalar (detached, for logging)
        loss_focal : scalar (detached, for logging)
        loss_obj   : scalar (detached, for logging)
    """
    B = len(gt_boxes_list)

    batch_ciou  = []
    batch_focal = []
    batch_obj   = []

    for b in range(B):
        gt_boxes  = gt_boxes_list[b]
        gt_labels = gt_labels_list[b]

        # Assign targets for all 3 scales
        targets = assign_targets_all_scales(
            gt_boxes, gt_labels,
            scales=SCALES, strides=STRIDES,
            input_size=input_size, radius=radius
        )

        for scale_idx, (raw, (obj_tgt, box_tgt, cls_tgt)) in \
                enumerate(zip(predictions, targets)):

            grid_size = SCALES[scale_idx]
            stride    = STRIDES[scale_idx]

            # Decode predictions for this scale, this image
            raw_b       = raw[b:b+1]               # 1 x 15 x H x W
            boxes, obj, cls = decode_predictions(
                raw_b, grid_size=grid_size,
                stride=stride, input_size=input_size
            )
            # boxes: 1 x HW x 4 → HW x 4
            # obj  : 1 x HW x 1 → HW
            # cls  : 1 x HW x 10
            boxes = boxes.squeeze(0)               # HW x 4
            obj   = obj.squeeze(0).squeeze(-1)     # HW
            cls   = cls.squeeze(0)                 # HW x 10

            # Flatten targets
            obj_tgt_flat = obj_tgt.reshape(-1)     # HW
            box_tgt_flat = box_tgt.reshape(-1, 4)  # HW x 4
            cls_tgt_flat = cls_tgt.reshape(-1)     # HW

            # Positive mask — cells with obj=1
            pos_mask = obj_tgt_flat > 0            # bool HW

            # ── Obj loss — all cells ─────────────────────────
            batch_obj.append(obj_loss(obj, obj_tgt_flat))

            # ── CIoU + Focal — positive cells only ──────────
            if pos_mask.sum() > 0:
                pred_boxes_pos = boxes[pos_mask]          # P x 4
                tgt_boxes_pos  = box_tgt_flat[pos_mask]   # P x 4
                pred_cls_pos   = cls[pos_mask]            # P x 10
                tgt_cls_pos    = cls_tgt_flat[pos_mask]   # P

                batch_ciou.append(ciou_loss(pred_boxes_pos, tgt_boxes_pos))
                batch_focal.append(focal_loss(pred_cls_pos, tgt_cls_pos,
                                              alpha=focal_alpha,
                                              gamma=focal_gamma))
            else:
                batch_ciou.append(torch.tensor(0.0, device=raw.device))
                batch_focal.append(torch.tensor(0.0, device=raw.device))

    # Average across batch and scales
    l_ciou  = torch.stack(batch_ciou).mean()
    l_focal = torch.stack(batch_focal).mean()
    l_obj   = torch.stack(batch_obj).mean()

    loss_total = w_ciou * l_ciou + w_focal * l_focal + w_obj * l_obj

    return (
        loss_total,
        l_ciou.detach(),
        l_focal.detach(),
        l_obj.detach()
    )
