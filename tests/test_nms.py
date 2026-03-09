"""
tests/test_nms.py
Run from AIVE_DEMO root:
    uv run python tests/test_nms.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.nms    import nms_single_image, nms_batch
from models.cin_v2 import CINV2


def test_single_image_output_types():
    boxes  = torch.rand(50, 4).clamp(0, 1)
    scores = torch.rand(50, 10)
    kept_boxes, kept_scores, kept_labels = nms_single_image(boxes, scores)
    assert kept_boxes.shape[1]  == 4,           "boxes must be Kx4"
    assert kept_scores.shape[0] == kept_boxes.shape[0]
    assert kept_labels.shape[0] == kept_boxes.shape[0]
    assert kept_labels.dtype    == torch.long
    print(f"  output types     : boxes{list(kept_boxes.shape)} "
          f"scores{list(kept_scores.shape)} labels{list(kept_labels.shape)}  OK")


def test_below_threshold_filtered():
    # All scores below threshold → no detections
    boxes  = torch.rand(100, 4)
    scores = torch.full((100, 10), 0.01)   # all below 0.25
    kept_boxes, kept_scores, kept_labels = nms_single_image(
        boxes, scores, score_threshold=0.25
    )
    assert len(kept_boxes) == 0, f"Expected 0 detections, got {len(kept_boxes)}"
    print(f"  below threshold  : {len(kept_boxes)} detections  OK")


def test_identical_boxes_suppressed():
    # 10 identical boxes for class 0 → should keep only 1
    box    = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    boxes  = box.repeat(10, 1)
    scores = torch.zeros(10, 10)
    scores[:, 0] = 0.9    # all confident class 0
    kept_boxes, kept_scores, kept_labels = nms_single_image(
        boxes, scores, score_threshold=0.5, iou_threshold=0.45
    )
    assert len(kept_boxes) == 1, \
        f"Expected 1 after NMS of identical boxes, got {len(kept_boxes)}"
    print(f"  identical suppressed: {len(kept_boxes)} kept  OK")


def test_non_overlapping_all_kept():
    # 3 non-overlapping boxes, all confident → all 3 kept
    boxes = torch.tensor([
        [0.0, 0.0, 0.2, 0.2],
        [0.4, 0.4, 0.6, 0.6],
        [0.8, 0.8, 1.0, 1.0],
    ])
    scores         = torch.zeros(3, 10)
    scores[0, 0]   = 0.9
    scores[1, 1]   = 0.9
    scores[2, 2]   = 0.9
    kept_boxes, kept_scores, kept_labels = nms_single_image(
        boxes, scores, score_threshold=0.5, iou_threshold=0.45
    )
    assert len(kept_boxes) == 3, \
        f"Expected 3 non-overlapping boxes, got {len(kept_boxes)}"
    print(f"  non-overlapping  : {len(kept_boxes)} kept  OK")


def test_max_detections_limit():
    # 200 boxes — should be capped at max_detections=10
    boxes  = torch.rand(200, 4).clamp(0, 1)
    scores = torch.rand(200, 10)
    kept_boxes, _, _ = nms_single_image(
        boxes, scores, score_threshold=0.0, max_detections=10
    )
    assert len(kept_boxes) <= 10, \
        f"Expected ≤10 detections, got {len(kept_boxes)}"
    print(f"  max detections   : {len(kept_boxes)} ≤ 10  OK")


def test_boxes_in_range():
    boxes  = torch.rand(100, 4).clamp(0, 1)
    scores = torch.rand(100, 10)
    kept_boxes, _, _ = nms_single_image(boxes, scores, score_threshold=0.3)
    if len(kept_boxes) > 0:
        assert kept_boxes.min() >= 0.0
        assert kept_boxes.max() <= 1.0
    print(f"  boxes in [0,1]   : {len(kept_boxes)} detections  OK")


def test_batch_nms_shapes():
    model  = CINV2(num_classes=10).eval()
    x      = torch.randn(2, 3, 320, 320)
    with torch.no_grad():
        preds = model(x)
    results = nms_batch(preds, score_threshold=0.01)
    assert len(results) == 2, f"Expected 2 results for batch=2"
    for b, (boxes, scores, labels) in enumerate(results):
        assert boxes.shape[1]  == 4
        assert scores.shape[0] == boxes.shape[0]
        assert labels.shape[0] == boxes.shape[0]
    print(f"  batch nms shapes : B=2 → "
          f"img0={len(results[0][0])} img1={len(results[1][0])} dets  OK")


def test_cpu_forward():
    model  = CINV2(num_classes=10).cpu().eval()
    x      = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        preds = model(x)
    results = nms_batch(preds, score_threshold=0.01)
    boxes, scores, labels = results[0]
    if len(boxes) > 0:
        assert boxes.device.type == "cpu"
    print(f"  CPU forward      : {len(boxes)} detections  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — utils/nms.py")
    print("=" * 50)

    tests = [
        ("output types",           test_single_image_output_types),
        ("below threshold",        test_below_threshold_filtered),
        ("identical suppressed",   test_identical_boxes_suppressed),
        ("non-overlapping kept",   test_non_overlapping_all_kept),
        ("max detections limit",   test_max_detections_limit),
        ("boxes in [0,1]",         test_boxes_in_range),
        ("batch nms shapes",       test_batch_nms_shapes),
        ("CPU forward",            test_cpu_forward),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name:<26} FAILED — {e}")

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  nms ✅")
    else:
        print("  nms ❌ — fix before moving to metrics")
