"""
engine/evaluator.py
====================
Runs evaluation on val or test split.

Flow:
  1. Iterate over dataloader
  2. Forward pass (no grad)
  3. NMS to get final detections
  4. Accumulate predictions + GT into MetricAccumulator
  5. Compute and return mAP, F1, Precision, Recall

Usage:
    evaluator = Evaluator(model, val_loader, cfg)
    metrics   = evaluator.run()
    print(metrics['mAP'])
"""

import torch
from utils.nms     import nms_batch
from utils.metrics import MetricAccumulator


class Evaluator:

    def __init__(self, model, dataloader, cfg):
        """
        Args:
            model      : CINV2 instance
            dataloader : validation or test DataLoader
            cfg        : Config object from config_loader
        """
        self.model      = model
        self.dataloader = dataloader
        self.cfg        = cfg

    def run(self, iou_threshold=0.5, verbose=True):
        """
        Run full evaluation pass.

        Args:
            iou_threshold : float, for mAP computation
            verbose       : bool, print progress

        Returns:
            dict with mAP, precision, recall, f1, per_class_ap
        """
        self.model.eval()
        device = next(self.model.parameters()).device

        accumulator = MetricAccumulator(
            num_classes=self.cfg.model.num_classes
        )

        num_batches = len(self.dataloader)

        with torch.no_grad():
            for batch_idx, (images, gt_boxes_list, gt_labels_list) \
                    in enumerate(self.dataloader):

                images = images.to(device)

                # Forward pass
                predictions = self.model(images)

                # NMS → final detections per image
                results = nms_batch(
                    predictions,
                    score_threshold=self.cfg.nms.score_threshold,
                    iou_threshold=self.cfg.nms.iou_threshold,
                    max_detections=self.cfg.nms.max_detections,
                    input_size=self.cfg.model.input_size
                )

                # Unpack NMS results
                pred_boxes_list  = [r[0] for r in results]
                pred_scores_list = [r[1] for r in results]
                pred_labels_list = [r[2] for r in results]

                # Move GT to same device as predictions for metric calc
                gt_boxes_list  = [b.to(device) for b in gt_boxes_list]
                gt_labels_list = [l.to(device) for l in gt_labels_list]

                # Accumulate
                accumulator.update(
                    pred_boxes_list,  pred_scores_list,  pred_labels_list,
                    gt_boxes_list,    gt_labels_list
                )

                if verbose and (batch_idx + 1) % 10 == 0:
                    print(f"  eval [{batch_idx+1}/{num_batches}]")

        metrics = accumulator.compute(iou_threshold=iou_threshold)

        if verbose:
            print(f"  mAP@{iou_threshold:.2f}  : {metrics['mAP']:.4f}")
            print(f"  Precision : {metrics['precision']:.4f}")
            print(f"  Recall    : {metrics['recall']:.4f}")
            print(f"  F1        : {metrics['f1']:.4f}")

        return metrics
