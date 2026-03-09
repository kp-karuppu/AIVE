"""
utils/nms.py
=============
Non-Maximum Suppression — filters overlapping detections.

After decoding raw predictions, each cell produces a box.
This gives thousands of overlapping candidates — NMS keeps
only the best non-overlapping ones.

Strategy:
  1. Score filter  — drop boxes below score_threshold
  2. Per-class NMS — suppress overlapping boxes per class
  3. Top-k         — keep at most max_detections

Score = objectness * class_confidence (element-wise)

Functions:
    nms_single_image  — NMS for one image
    nms_batch         — NMS for a full batch
"""

import torch
from utils.box_ops import compute_iou, decode_predictions


SCALES  = [20, 10, 5]
STRIDES = [16, 32, 64]


def nms_single_image(boxes, scores, score_threshold=0.25,
                     iou_threshold=0.45, max_detections=100):
    """
    NMS for a single image.

    Args:
        boxes           : (N, 4) [x1,y1,x2,y2] normalized
        scores          : (N, num_classes) class scores (after sigmoid)
        score_threshold : float, discard below this
        iou_threshold   : float, suppress if IoU above this
        max_detections  : int, max boxes to keep

    Returns:
        kept_boxes  : (K, 4)
        kept_scores : (K,)
        kept_labels : (K,) long
    """
    num_classes = scores.shape[1]
    device      = boxes.device

    all_boxes  = []
    all_scores = []
    all_labels = []

    for cls_idx in range(num_classes):
        cls_scores = scores[:, cls_idx]   # (N,)

        # Score filter
        mask = cls_scores > score_threshold
        if mask.sum() == 0:
            continue

        cls_boxes  = boxes[mask]
        cls_scores = cls_scores[mask]

        # Sort by score descending
        order      = cls_scores.argsort(descending=True)
        cls_boxes  = cls_boxes[order]
        cls_scores = cls_scores[order]

        # Greedy NMS — collect kept boxes directly
        kept_b = []
        kept_s = []
        while len(cls_boxes) > 0:
            kept_b.append(cls_boxes[0])
            kept_s.append(cls_scores[0])
            if len(cls_boxes) == 1:
                break
            iou  = compute_iou(cls_boxes[0:1], cls_boxes[1:]).squeeze(0)
            mask = iou <= iou_threshold
            cls_boxes  = cls_boxes[1:][mask]
            cls_scores = cls_scores[1:][mask]

        if len(kept_b) > 0:
            all_boxes.append(torch.stack(kept_b))
            all_scores.append(torch.stack(kept_s))
            all_labels.append(torch.full((len(kept_b),), cls_idx,
                                         dtype=torch.long, device=device))

    if len(all_boxes) == 0:
        empty = torch.zeros(0, 4, device=device)
        return empty, torch.zeros(0, device=device), \
               torch.zeros(0, dtype=torch.long, device=device)

    kept_boxes  = torch.cat(all_boxes,  dim=0)
    kept_scores = torch.cat(all_scores, dim=0)
    kept_labels = torch.cat(all_labels, dim=0)

    # Global top-k across all classes
    if len(kept_scores) > max_detections:
        topk_idx    = kept_scores.argsort(descending=True)[:max_detections]
        kept_boxes  = kept_boxes[topk_idx]
        kept_scores = kept_scores[topk_idx]
        kept_labels = kept_labels[topk_idx]

    return kept_boxes, kept_scores, kept_labels


def nms_batch(predictions, score_threshold=0.25,
              iou_threshold=0.45, max_detections=100,
              input_size=320):
    """
    Run NMS on a full batch of predictions.

    Args:
        predictions     : list of [out3, out4, out5]
                          each (B, 15, H, W)
        score_threshold : float
        iou_threshold   : float
        max_detections  : int
        input_size      : int

    Returns:
        list of B tuples: (boxes, scores, labels)
    """
    B       = predictions[0].shape[0]
    results = []

    for b in range(B):
        all_boxes = []
        all_obj   = []
        all_cls   = []

        for scale_idx, raw in enumerate(predictions):
            grid_size = SCALES[scale_idx]
            stride    = STRIDES[scale_idx]

            raw_b = raw[b:b+1]
            boxes, obj, cls = decode_predictions(
                raw_b, grid_size=grid_size,
                stride=stride, input_size=input_size
            )
            all_boxes.append(boxes.squeeze(0))
            all_obj.append(torch.sigmoid(obj.squeeze(0)))
            all_cls.append(torch.sigmoid(cls.squeeze(0)))

        all_boxes = torch.cat(all_boxes, dim=0)   # (525, 4)
        all_obj   = torch.cat(all_obj,   dim=0)   # (525, 1)
        all_cls   = torch.cat(all_cls,   dim=0)   # (525, C)

        scores = all_obj * all_cls                # (525, C)

        result = nms_single_image(
            all_boxes, scores,
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections
        )
        results.append(result)

    return results