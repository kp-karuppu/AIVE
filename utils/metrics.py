"""
utils/metrics.py
=================
Detection evaluation metrics.

Implements:
    compute_ap       — Average Precision for one class
    compute_map      — mean AP across all classes
    evaluate_batch   — accumulate predictions vs GT for one batch
    compute_metrics  — compute final mAP, F1, Precision, Recall

Standard COCO-style evaluation:
    - IoU threshold 0.5 for mAP@0.5
    - IoU threshold 0.75 for mAP@0.75
    - Precision/Recall/F1 at IoU=0.5

All boxes in [x1, y1, x2, y2] normalized [0, 1].
"""

import torch
from utils.box_ops import compute_iou


def compute_ap(recalls, precisions):
    """
    Compute Average Precision using 11-point interpolation.

    Args:
        recalls    : list of recall values (sorted ascending)
        precisions : list of precision values

    Returns:
        ap : float
    """
    ap = 0.0
    for t in torch.linspace(0, 1, 11):
        t = t.item()
        # Precision at recalls >= t
        p_at_t = [p for r, p in zip(recalls, precisions) if r >= t]
        if len(p_at_t) > 0:
            ap += max(p_at_t) / 11.0
    return ap


def compute_ap_single_class(pred_boxes, pred_scores, gt_boxes,
                             iou_threshold=0.5):
    """
    Compute AP for a single class.

    Args:
        pred_boxes  : (N, 4) predictions sorted by score descending
        pred_scores : (N,)   confidence scores
        gt_boxes    : (M, 4) ground truth boxes
        iou_threshold: float

    Returns:
        ap        : float
        precision : float (at best F1 threshold)
        recall    : float (at best F1 threshold)
    """
    if len(gt_boxes) == 0:
        return 0.0, 0.0, 0.0
    if len(pred_boxes) == 0:
        return 0.0, 0.0, 0.0

    # Sort by score descending
    order       = pred_scores.argsort(descending=True)
    pred_boxes  = pred_boxes[order]
    pred_scores = pred_scores[order]

    num_gt      = len(gt_boxes)
    gt_matched  = torch.zeros(num_gt, dtype=torch.bool)

    tp = []
    fp = []

    for pred_box in pred_boxes:
        if len(gt_boxes) == 0:
            tp.append(0)
            fp.append(1)
            continue

        iou     = compute_iou(pred_box.unsqueeze(0), gt_boxes).squeeze(0)
        max_iou, max_idx = iou.max(dim=0)

        if max_iou >= iou_threshold and not gt_matched[max_idx]:
            tp.append(1)
            fp.append(0)
            gt_matched[max_idx] = True
        else:
            tp.append(0)
            fp.append(1)

    tp_cumsum = torch.tensor(tp, dtype=torch.float32).cumsum(0)
    fp_cumsum = torch.tensor(fp, dtype=torch.float32).cumsum(0)

    recalls    = (tp_cumsum / num_gt).tolist()
    precisions = (tp_cumsum / (tp_cumsum + fp_cumsum).clamp(min=1e-6)).tolist()

    ap = compute_ap(recalls, precisions)

    # Best F1 threshold
    f1s  = [2 * p * r / (p + r + 1e-6) for p, r in zip(precisions, recalls)]
    if len(f1s) > 0:
        best_idx  = f1s.index(max(f1s))
        best_prec = precisions[best_idx]
        best_rec  = recalls[best_idx]
    else:
        best_prec = 0.0
        best_rec  = 0.0

    return ap, best_prec, best_rec


class MetricAccumulator:
    """
    Accumulates predictions and GT across batches,
    then computes final metrics.

    Usage:
        acc = MetricAccumulator(num_classes=10)
        for batch in dataloader:
            acc.update(pred_boxes, pred_scores, pred_labels,
                       gt_boxes,   gt_labels)
        metrics = acc.compute()
    """

    def __init__(self, num_classes=10):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        # Per-class lists of (boxes, scores) predictions
        self.pred_boxes  = [[] for _ in range(self.num_classes)]
        self.pred_scores = [[] for _ in range(self.num_classes)]
        # Per-class lists of GT boxes
        self.gt_boxes    = [[] for _ in range(self.num_classes)]

    def update(self, pred_boxes_list, pred_scores_list, pred_labels_list,
               gt_boxes_list, gt_labels_list):
        """
        Add one batch of predictions and GT.

        Args:
            pred_boxes_list  : list of B tensors, each (K, 4)
            pred_scores_list : list of B tensors, each (K,)
            pred_labels_list : list of B tensors, each (K,) long
            gt_boxes_list    : list of B tensors, each (N, 4)
            gt_labels_list   : list of B tensors, each (N,) long
        """
        B = len(pred_boxes_list)
        for b in range(B):
            pred_boxes  = pred_boxes_list[b]
            pred_scores = pred_scores_list[b]
            pred_labels = pred_labels_list[b]
            gt_boxes    = gt_boxes_list[b]
            gt_labels   = gt_labels_list[b]

            # Accumulate predictions per class
            for cls_idx in range(self.num_classes):
                pred_mask = pred_labels == cls_idx
                if pred_mask.sum() > 0:
                    self.pred_boxes[cls_idx].append(pred_boxes[pred_mask])
                    self.pred_scores[cls_idx].append(pred_scores[pred_mask])

                gt_mask = gt_labels == cls_idx
                if gt_mask.sum() > 0:
                    self.gt_boxes[cls_idx].append(gt_boxes[gt_mask])

    def compute(self, iou_threshold=0.5):
        """
        Compute mAP, mean Precision, mean Recall, mean F1.

        Args:
            iou_threshold : float, default 0.5

        Returns:
            dict with keys: mAP, precision, recall, f1,
                            per_class_ap (list)
        """
        aps        = []
        precisions = []
        recalls    = []

        for cls_idx in range(self.num_classes):
            # Gather all predictions for this class
            if len(self.pred_boxes[cls_idx]) > 0:
                cls_pred_boxes  = torch.cat(self.pred_boxes[cls_idx],  dim=0)
                cls_pred_scores = torch.cat(self.pred_scores[cls_idx], dim=0)
            else:
                cls_pred_boxes  = torch.zeros(0, 4)
                cls_pred_scores = torch.zeros(0)

            # Gather all GT for this class
            if len(self.gt_boxes[cls_idx]) > 0:
                cls_gt_boxes = torch.cat(self.gt_boxes[cls_idx], dim=0)
            else:
                cls_gt_boxes = torch.zeros(0, 4)

            ap, prec, rec = compute_ap_single_class(
                cls_pred_boxes, cls_pred_scores, cls_gt_boxes,
                iou_threshold=iou_threshold
            )
            aps.append(ap)
            precisions.append(prec)
            recalls.append(rec)

        mAP  = sum(aps) / len(aps)
        mP   = sum(precisions) / len(precisions)
        mR   = sum(recalls) / len(recalls)
        mF1  = 2 * mP * mR / (mP + mR + 1e-6)

        return {
            'mAP'          : mAP,
            'precision'    : mP,
            'recall'       : mR,
            'f1'           : mF1,
            'per_class_ap' : aps,
        }
