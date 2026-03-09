"""
tests/test_target_assignment.py
Run from AIVE_DEMO root:
    uv run python tests/test_target_assignment.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.target_assignment import (
    assign_targets_single_scale,
    assign_targets_all_scales
)


def test_output_shapes_single():
    gt_boxes  = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    gt_labels = torch.tensor([0])
    obj, box, cls = assign_targets_single_scale(
        gt_boxes, gt_labels, grid_size=20, stride=16
    )
    assert obj.shape == (20, 20),    f"obj: {obj.shape}"
    assert box.shape == (20, 20, 4), f"box: {box.shape}"
    assert cls.shape == (20, 20),    f"cls: {cls.shape}"
    print(f"  single scale shapes : obj{list(obj.shape)} "
          f"box{list(box.shape)} cls{list(cls.shape)}  OK")


def test_empty_gt():
    # No objects in image — all targets should be zero/background
    gt_boxes  = torch.zeros(0, 4)
    gt_labels = torch.zeros(0, dtype=torch.long)
    obj, box, cls = assign_targets_single_scale(
        gt_boxes, gt_labels, grid_size=20, stride=16
    )
    assert obj.sum() == 0,        "obj should be all zero for empty gt"
    assert (cls == -1).all(),     "cls should be all -1 for empty gt"
    print(f"  empty gt            : obj.sum={obj.sum()}  cls all=-1  OK")


def test_center_assigned():
    # Box covering cells (5,5) to (8,8) on a 20x20 grid
    # cell size = 1/20 = 0.05
    # box [0.25, 0.25, 0.45, 0.45] → cells 5-8
    gt_boxes  = torch.tensor([[0.25, 0.25, 0.45, 0.45]])
    gt_labels = torch.tensor([3])
    obj, box, cls = assign_targets_single_scale(
        gt_boxes, gt_labels, grid_size=20, stride=16
    )
    assert obj.sum() > 0, "No cells assigned for a valid box"
    assigned_cls = cls[obj > 0]
    assert (assigned_cls == 3).all(), \
        f"Wrong class assigned: {assigned_cls.unique()}"
    print(f"  center assigned     : {int(obj.sum())} cells, class=3  OK")


def test_tiny_object_fallback():
    # Very small box — no cell center inside
    # Should fall back to nearest cell
    gt_boxes  = torch.tensor([[0.501, 0.501, 0.502, 0.502]])
    gt_labels = torch.tensor([5])
    obj, box, cls = assign_targets_single_scale(
        gt_boxes, gt_labels, grid_size=20, stride=16
    )
    assert obj.sum() >= 1, "Tiny object should get at least 1 cell via fallback"
    print(f"  tiny obj fallback   : {int(obj.sum())} cell(s) assigned  OK")


def test_box_targets_correct():
    # Assigned cells should store the GT box exactly
    gt_boxes  = torch.tensor([[0.1, 0.1, 0.9, 0.9]])
    gt_labels = torch.tensor([7])
    obj, box, cls = assign_targets_single_scale(
        gt_boxes, gt_labels, grid_size=20, stride=16
    )
    assigned_boxes = box[obj > 0]
    for b in assigned_boxes:
        assert torch.allclose(b, gt_boxes[0], atol=1e-5), \
            f"Stored box wrong: {b}"
    print(f"  box targets correct : {len(assigned_boxes)} cells store GT box  OK")


def test_all_scales_shapes():
    gt_boxes  = torch.tensor([[0.2, 0.2, 0.7, 0.7]])
    gt_labels = torch.tensor([1])
    results   = assign_targets_all_scales(gt_boxes, gt_labels)
    expected  = [(20, 20), (10, 10), (5, 5)]
    for i, ((obj, box, cls), (g, _)) in enumerate(
            zip(results, [(20,20),(10,10),(5,5)])):
        assert obj.shape == (g, g),    f"Scale {i} obj: {obj.shape}"
        assert box.shape == (g, g, 4), f"Scale {i} box: {box.shape}"
        assert cls.shape == (g, g),    f"Scale {i} cls: {cls.shape}"
    print(f"  all scales shapes   : P3(20) P4(10) P5(5)  OK")


def test_large_object_assigned_at_coarse_scale():
    # Large box (60% of image) should assign cells at all scales
    gt_boxes  = torch.tensor([[0.2, 0.2, 0.8, 0.8]])
    gt_labels = torch.tensor([2])
    results   = assign_targets_all_scales(gt_boxes, gt_labels)
    for i, (obj, box, cls) in enumerate(results):
        assert obj.sum() > 0, f"Scale {i} got no assignments for large object"
    print(f"  large obj all scales: "
          f"P3={int(results[0][0].sum())} "
          f"P4={int(results[1][0].sum())} "
          f"P5={int(results[2][0].sum())} cells  OK")


def test_multiple_objects():
    gt_boxes  = torch.tensor([[0.1, 0.1, 0.3, 0.3],
                               [0.6, 0.6, 0.9, 0.9]])
    gt_labels = torch.tensor([0, 1])
    obj, box, cls = assign_targets_single_scale(
        gt_boxes, gt_labels, grid_size=20, stride=16
    )
    assert obj.sum() > 0
    unique_cls = cls[obj > 0].unique().sort().values
    assert 0 in unique_cls and 1 in unique_cls, \
        f"Both classes should be assigned: {unique_cls}"
    print(f"  multiple objects    : classes {unique_cls.tolist()} assigned  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — utils/target_assignment.py")
    print("=" * 50)

    tests = [
        ("single scale shapes",       test_output_shapes_single),
        ("empty gt",                  test_empty_gt),
        ("center assigned",           test_center_assigned),
        ("tiny object fallback",      test_tiny_object_fallback),
        ("box targets correct",       test_box_targets_correct),
        ("all scales shapes",         test_all_scales_shapes),
        ("large obj all scales",      test_large_object_assigned_at_coarse_scale),
        ("multiple objects",          test_multiple_objects),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name:<28} FAILED — {e}")

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  target_assignment ✅")
    else:
        print("  target_assignment ❌ — fix before moving to losses")
