"""
tests/test_box_ops.py
Run from AIVE_DEMO root:
    uv run python tests/test_box_ops.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.box_ops import (
    box_area, xywh_to_xyxy, xyxy_to_xywh,
    clip_boxes, decode_predictions, compute_iou, compute_ciou
)


def test_box_area():
    boxes = torch.tensor([[0.0, 0.0, 0.5, 0.5],
                          [0.0, 0.0, 1.0, 1.0]])
    area  = box_area(boxes)
    assert abs(area[0].item() - 0.25) < 1e-5, f"Expected 0.25 got {area[0]}"
    assert abs(area[1].item() - 1.00) < 1e-5, f"Expected 1.00 got {area[1]}"
    print(f"  box_area      : {area.tolist()}  OK")


def test_xywh_xyxy_roundtrip():
    boxes = torch.tensor([[0.5, 0.5, 0.4, 0.3],
                          [0.2, 0.7, 0.1, 0.2]])
    xyxy  = xywh_to_xyxy(boxes)
    back  = xyxy_to_xywh(xyxy)
    assert torch.allclose(boxes, back, atol=1e-5), \
        f"Roundtrip failed: {boxes} → {xyxy} → {back}"
    print(f"  xywh↔xyxy     : roundtrip OK")


def test_clip_boxes():
    boxes    = torch.tensor([[-0.1, -0.2, 1.1, 1.3]])
    clipped  = clip_boxes(boxes)
    assert clipped.min() >= 0.0
    assert clipped.max() <= 1.0
    print(f"  clip_boxes    : {clipped.tolist()}  OK")


def test_compute_iou_self():
    # IoU of box with itself = 1.0
    boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5],
                          [0.3, 0.3, 0.8, 0.8]])
    iou   = compute_iou(boxes, boxes)
    assert iou.shape == (2, 2)
    assert torch.allclose(iou.diag(), torch.ones(2), atol=1e-5), \
        f"Diagonal should be 1.0: {iou.diag()}"
    print(f"  iou self=1.0  : {iou.diag().tolist()}  OK")


def test_compute_iou_no_overlap():
    a = torch.tensor([[0.0, 0.0, 0.3, 0.3]])
    b = torch.tensor([[0.7, 0.7, 1.0, 1.0]])
    iou = compute_iou(a, b)
    assert iou[0, 0].item() == 0.0, f"Expected 0.0 got {iou[0,0]}"
    print(f"  iou no overlap: {iou[0,0].item():.4f}  OK")


def test_compute_iou_known_value():
    # Two boxes each 0.4x0.4, overlapping 0.2x0.2
    a   = torch.tensor([[0.0, 0.0, 0.4, 0.4]])
    b   = torch.tensor([[0.2, 0.2, 0.6, 0.6]])
    iou = compute_iou(a, b)
    # intersection = 0.2*0.2=0.04, union = 0.16+0.16-0.04=0.28
    expected = 0.04 / 0.28
    assert abs(iou[0, 0].item() - expected) < 1e-4, \
        f"Expected {expected:.4f} got {iou[0,0].item():.4f}"
    print(f"  iou known val : {iou[0,0].item():.4f}  (expected {expected:.4f})  OK")


def test_ciou_identical_boxes():
    # CIoU of identical boxes = 1.0
    boxes = torch.tensor([[0.1, 0.1, 0.5, 0.6]])
    ciou  = compute_ciou(boxes, boxes)
    assert abs(ciou[0].item() - 1.0) < 1e-4, \
        f"Expected CIoU=1.0 for identical boxes, got {ciou[0].item()}"
    print(f"  ciou identical: {ciou[0].item():.4f}  OK")


def test_ciou_gradients():
    pred   = torch.tensor([[0.1, 0.1, 0.4, 0.4]], requires_grad=True)
    target = torch.tensor([[0.2, 0.2, 0.5, 0.5]])
    ciou   = compute_ciou(pred, target)
    ciou.sum().backward()
    assert pred.grad is not None
    print(f"  ciou gradients: {pred.grad.tolist()}  OK")


def test_decode_predictions_shape():
    raw   = torch.randn(1, 15, 20, 20)
    boxes, obj, cls = decode_predictions(raw, grid_size=20,
                                          stride=16, input_size=320)
    assert boxes.shape == (1, 400, 4),  f"boxes: {boxes.shape}"
    assert obj.shape   == (1, 400, 1),  f"obj:   {obj.shape}"
    assert cls.shape   == (1, 400, 10), f"cls:   {cls.shape}"
    print(f"  decode shapes : boxes{list(boxes.shape)} "
          f"obj{list(obj.shape)} cls{list(cls.shape)}  OK")


def test_decode_boxes_in_range():
    raw   = torch.randn(2, 15, 20, 20)
    boxes, _, _ = decode_predictions(raw, grid_size=20,
                                      stride=16, input_size=320)
    assert boxes.min() >= 0.0, f"boxes below 0: {boxes.min()}"
    assert boxes.max() <= 1.0, f"boxes above 1: {boxes.max()}"
    print(f"  decode range  : [{boxes.min():.3f}, {boxes.max():.3f}]  OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — utils/box_ops.py")
    print("=" * 45)

    tests = [
        ("box_area",             test_box_area),
        ("xywh↔xyxy roundtrip",  test_xywh_xyxy_roundtrip),
        ("clip_boxes",           test_clip_boxes),
        ("iou self=1.0",         test_compute_iou_self),
        ("iou no overlap",       test_compute_iou_no_overlap),
        ("iou known value",      test_compute_iou_known_value),
        ("ciou identical=1.0",   test_ciou_identical_boxes),
        ("ciou gradients",       test_ciou_gradients),
        ("decode shapes",        test_decode_predictions_shape),
        ("decode range [0,1]",   test_decode_boxes_in_range),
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
        print("  box_ops ✅")
    else:
        print("  box_ops ❌ — fix before moving to target_assignment")
