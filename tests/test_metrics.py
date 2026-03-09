"""
tests/test_metrics.py
Run from AIVE_DEMO root:
    uv run python tests/test_metrics.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.metrics import compute_ap_single_class, MetricAccumulator


def test_perfect_detector():
    # Predictions exactly match GT → AP = 1.0
    gt_boxes   = torch.tensor([[0.1, 0.1, 0.5, 0.5],
                                [0.6, 0.6, 0.9, 0.9]])
    pred_boxes  = gt_boxes.clone()
    pred_scores = torch.tensor([0.9, 0.9])

    ap, prec, rec = compute_ap_single_class(
        pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5
    )
    assert abs(ap - 1.0) < 1e-4, f"Perfect AP should be 1.0, got {ap:.4f}"
    print(f"  perfect AP       : {ap:.4f}  OK")


def test_zero_ap_wrong_predictions():
    # Predictions completely miss GT → AP = 0.0
    gt_boxes    = torch.tensor([[0.1, 0.1, 0.3, 0.3]])
    pred_boxes  = torch.tensor([[0.7, 0.7, 0.9, 0.9]])  # no overlap
    pred_scores = torch.tensor([0.9])

    ap, prec, rec = compute_ap_single_class(
        pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5
    )
    assert ap == 0.0, f"Wrong pred AP should be 0.0, got {ap:.4f}"
    print(f"  wrong pred AP=0  : {ap:.4f}  OK")


def test_no_predictions():
    gt_boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    ap, prec, rec = compute_ap_single_class(
        torch.zeros(0, 4), torch.zeros(0), gt_boxes
    )
    assert ap == 0.0
    print(f"  no predictions   : AP={ap:.4f}  OK")


def test_no_gt():
    pred_boxes  = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    pred_scores = torch.tensor([0.9])
    ap, prec, rec = compute_ap_single_class(
        pred_boxes, pred_scores, torch.zeros(0, 4)
    )
    assert ap == 0.0
    print(f"  no GT            : AP={ap:.4f}  OK")


def test_accumulator_perfect():
    acc = MetricAccumulator(num_classes=2)

    gt_boxes  = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    gt_labels = torch.tensor([0])

    pred_boxes  = gt_boxes.clone()
    pred_scores = torch.tensor([0.9])
    pred_labels = torch.tensor([0])

    acc.update(
        [pred_boxes], [pred_scores], [pred_labels],
        [gt_boxes],   [gt_labels]
    )
    metrics = acc.compute(iou_threshold=0.5)

    assert 'mAP'       in metrics
    assert 'precision' in metrics
    assert 'recall'    in metrics
    assert 'f1'        in metrics
    assert len(metrics['per_class_ap']) == 2

    # Class 0 AP should be 1.0
    assert abs(metrics['per_class_ap'][0] - 1.0) < 1e-4, \
        f"Class 0 AP should be 1.0, got {metrics['per_class_ap'][0]}"
    print(f"  accumulator      : mAP={metrics['mAP']:.4f} "
          f"P={metrics['precision']:.4f} R={metrics['recall']:.4f}  OK")


def test_accumulator_reset():
    acc = MetricAccumulator(num_classes=10)

    gt_boxes  = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    gt_labels = torch.tensor([0])
    pred_boxes  = gt_boxes.clone()
    pred_scores = torch.tensor([0.9])
    pred_labels = torch.tensor([0])

    acc.update([pred_boxes], [pred_scores], [pred_labels],
               [gt_boxes], [gt_labels])
    acc.reset()

    # After reset all lists should be empty
    for cls_idx in range(10):
        assert len(acc.pred_boxes[cls_idx]) == 0
        assert len(acc.gt_boxes[cls_idx])   == 0
    print(f"  accumulator reset: OK")


def test_recall_at_one_with_all_gt_found():
    # Detect all GT boxes → recall = 1.0
    gt_boxes    = torch.tensor([[0.1, 0.1, 0.4, 0.4],
                                 [0.5, 0.5, 0.9, 0.9]])
    pred_boxes  = gt_boxes.clone()
    pred_scores = torch.tensor([0.8, 0.7])

    ap, prec, rec = compute_ap_single_class(
        pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5
    )
    assert abs(rec - 1.0) < 1e-4, f"Expected recall=1.0, got {rec:.4f}"
    print(f"  recall=1.0       : rec={rec:.4f}  OK")


def test_map_range():
    # mAP must be in [0, 1]
    acc = MetricAccumulator(num_classes=10)
    for _ in range(5):
        n  = torch.randint(1, 10, (1,)).item()
        gt_boxes  = torch.rand(n, 4)
        gt_boxes  = torch.stack([
            gt_boxes[:, 0], gt_boxes[:, 1],
            gt_boxes[:, 0] + 0.2, gt_boxes[:, 1] + 0.2
        ], dim=1).clamp(0, 1)
        gt_labels = torch.randint(0, 10, (n,))

        pred_boxes  = torch.rand(n, 4)
        pred_scores = torch.rand(n)
        pred_labels = torch.randint(0, 10, (n,))

        acc.update([pred_boxes], [pred_scores], [pred_labels],
                   [gt_boxes], [gt_labels])

    metrics = acc.compute()
    assert 0.0 <= metrics['mAP'] <= 1.0, f"mAP out of range: {metrics['mAP']}"
    assert 0.0 <= metrics['f1']  <= 1.0, f"F1 out of range:  {metrics['f1']}"
    print(f"  mAP in [0,1]     : mAP={metrics['mAP']:.4f} F1={metrics['f1']:.4f}  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — utils/metrics.py")
    print("=" * 50)

    tests = [
        ("perfect AP=1.0",      test_perfect_detector),
        ("wrong pred AP=0",     test_zero_ap_wrong_predictions),
        ("no predictions",      test_no_predictions),
        ("no GT",               test_no_gt),
        ("accumulator perfect", test_accumulator_perfect),
        ("accumulator reset",   test_accumulator_reset),
        ("recall=1.0",          test_recall_at_one_with_all_gt_found),
        ("mAP in [0,1]",        test_map_range),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name:<24} FAILED — {e}")

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  metrics ✅")
    else:
        print("  metrics ❌ — fix before moving to logger")
