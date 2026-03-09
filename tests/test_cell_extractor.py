"""
tests/test_cell_extractor.py
Run from AIVE_DEMO root:
    uv run python tests/test_cell_extractor.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stages.backbone       import Backbone
from models.stages.cell_extractor import CellExtractor


def test_output_shape():
    bb = Backbone().eval()
    ce = CellExtractor().eval()
    x  = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat  = bb(x)
        cells = ce(feat)
    assert cells.shape == (1, 64, 20, 20), \
        f"Expected (1,64,20,20) got {cells.shape}"
    print(f"  output shape : {cells.shape}  OK")


def test_batch_size_4():
    bb = Backbone().eval()
    ce = CellExtractor().eval()
    x  = torch.randn(4, 3, 320, 320)
    with torch.no_grad():
        cells = ce(bb(x))
    assert cells.shape == (4, 64, 20, 20), \
        f"Expected (4,64,20,20) got {cells.shape}"
    print(f"  batch=4 shape: {cells.shape}  OK")


def test_zero_params():
    ce     = CellExtractor()
    params = sum(p.numel() for p in ce.parameters())
    assert params == 0, f"Expected 0 params, got {params}"
    print(f"  param count  : {params}  (expected 0)  OK")


def test_grid_size():
    # 80x80 / 4 = 20x20 exactly
    ce  = CellExtractor().eval()
    x   = torch.randn(1, 64, 80, 80)
    with torch.no_grad():
        y = ce(x)
    assert y.shape[-2:] == (20, 20), \
        f"Expected 20x20 grid got {y.shape[-2:]}"
    print(f"  grid size    : 20x20  OK")


def test_values_are_averages():
    # A 4x4 block of ones should average to 1.0
    ce = CellExtractor().eval()
    x  = torch.ones(1, 1, 4, 4)
    with torch.no_grad():
        y = ce(x)
    assert y.shape == (1, 1, 1, 1)
    assert abs(y.item() - 1.0) < 1e-5, \
        f"Expected 1.0 got {y.item()}"
    print(f"  avg pooling  : {y.item():.4f}  (expected 1.0)  OK")


def test_cpu_forward():
    ce = CellExtractor().cpu().eval()
    x  = torch.randn(1, 64, 80, 80)
    with torch.no_grad():
        y = ce(x)
    assert y.device.type == "cpu"
    print(f"  CPU forward  : device={y.device}  OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 2: CellExtractor")
    print("=" * 45)

    tests = [
        ("output shape",    test_output_shape),
        ("batch size 4",    test_batch_size_4),
        ("zero params",     test_zero_params),
        ("grid size 20x20", test_grid_size),
        ("avg pooling",     test_values_are_averages),
        ("CPU forward",     test_cpu_forward),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name:<22} FAILED — {e}")

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  Stage 2 ✅")
    else:
        print("  Stage 2 ❌ — fix before moving to Stage 3")