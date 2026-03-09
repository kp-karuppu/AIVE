"""
tests/test_context.py
Run from AIVE_DEMO root:
    uv run python tests/test_context.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stages.context import GlobalContextModule


def test_output_shape():
    m        = GlobalContextModule(channels=64).eval()
    feat_map = torch.randn(1, 64, 80, 80)
    cells    = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        out = m(feat_map, cells)
    assert out.shape == (1, 64, 20, 20), \
        f"Expected (1,64,20,20) got {out.shape}"
    print(f"  output shape  : {out.shape}  OK")


def test_batch_size_4():
    m        = GlobalContextModule(channels=64).eval()
    feat_map = torch.randn(4, 64, 80, 80)
    cells    = torch.randn(4, 64, 20, 20)
    with torch.no_grad():
        out = m(feat_map, cells)
    assert out.shape == (4, 64, 20, 20), \
        f"Expected (4,64,20,20) got {out.shape}"
    print(f"  batch=4 shape : {out.shape}  OK")


def test_param_count():
    m      = GlobalContextModule(channels=64)
    params = sum(p.numel() for p in m.parameters())
    # context_proj: 64*64 + 64 = 4160
    # gate_proj   : 64*64 + 64 = 4160
    # total = 8320
    assert params == 8320, f"Expected 8320 params, got {params}"
    print(f"  param count   : {params:,}  (expected 8,320)  OK")


def test_gate_range():
    # Gate output should be in (0, 1) via sigmoid
    # so out = cells * (1 + gate) — gate never suppresses
    m        = GlobalContextModule(channels=64).eval()
    feat_map = torch.randn(1, 64, 80, 80)
    cells    = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        # Access gate directly
        scene = feat_map.mean(dim=[2, 3])
        import torch.nn.functional as F
        scene = F.silu(m.context_proj(scene))
        scene = scene.unsqueeze(-1).unsqueeze(-1).expand_as(cells)
        cells_ctx = cells + scene
        gate  = torch.sigmoid(m.gate_proj(cells_ctx))
    assert gate.min() >= 0.0, f"Gate below 0: {gate.min()}"
    assert gate.max() <= 1.0, f"Gate above 1: {gate.max()}"
    print(f"  gate range    : [{gate.min():.4f}, {gate.max():.4f}]  OK")


def test_different_feat_map_changes_output():
    # Two different feat_maps should produce different outputs
    m         = GlobalContextModule(channels=64).eval()
    cells     = torch.randn(1, 64, 20, 20)
    feat_map1 = torch.randn(1, 64, 80, 80)
    feat_map2 = torch.randn(1, 64, 80, 80)
    with torch.no_grad():
        out1 = m(feat_map1, cells)
        out2 = m(feat_map2, cells)
    assert not torch.allclose(out1, out2), \
        "Different feat_maps produced identical output"
    print(f"  context effect: feat_map changes output  OK")


def test_gradients_flow():
    m        = GlobalContextModule(channels=64)
    feat_map = torch.randn(1, 64, 80, 80, requires_grad=True)
    cells    = torch.randn(1, 64, 20, 20, requires_grad=True)
    out      = m(feat_map, cells)
    out.sum().backward()
    assert feat_map.grad is not None, "No gradient to feat_map"
    assert cells.grad    is not None, "No gradient to cells"
    for name, p in m.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"
    print(f"  gradients flow: OK")


def test_cpu_forward():
    m        = GlobalContextModule(channels=64).cpu().eval()
    feat_map = torch.randn(1, 64, 80, 80)
    cells    = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        out = m(feat_map, cells)
    assert out.device.type == "cpu"
    print(f"  CPU forward   : device={out.device}  OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 5: GlobalContextModule")
    print("=" * 45)

    tests = [
        ("output shape",           test_output_shape),
        ("batch size 4",           test_batch_size_4),
        ("param count 8320",       test_param_count),
        ("gate range (0,1)",       test_gate_range),
        ("context changes output", test_different_feat_map_changes_output),
        ("gradients flow",         test_gradients_flow),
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
        print("  Stage 5 ✅")
    else:
        print("  Stage 5 ❌ — fix before moving to Stage 6")
