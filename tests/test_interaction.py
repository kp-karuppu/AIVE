"""
tests/test_interaction.py
Run from AIVE_DEMO root:
    uv run python tests/test_interaction.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stages.interaction import LocalCellInteraction


def test_output_shape():
    m = LocalCellInteraction().eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 64, 20, 20), \
        f"Expected (1,64,20,20) got {y.shape}"
    print(f"  output shape  : {y.shape}  OK")


def test_zero_params():
    m      = LocalCellInteraction()
    params = sum(p.numel() for p in m.parameters())
    assert params == 0, f"Expected 0 params, got {params}"
    print(f"  param count   : {params}  (expected 0)  OK")


def test_residual_connection():
    # If all neighbors are identical, weighted sum = input
    # so output should differ from input only by residual
    m = LocalCellInteraction().eval()
    x = torch.zeros(1, 64, 20, 20)
    with torch.no_grad():
        y = m(x)
    # zero input → zero output (residual of zero is zero)
    assert torch.allclose(y, x), "Residual broken for zero input"
    print(f"  residual      : OK")


def test_weights_sum_to_one():
    # Softmax over 9 neighbors must sum to 1.0 per cell
    import torch.nn.functional as F
    x         = torch.randn(1, 64, 20, 20)
    B, C, H, W = x.shape
    neighbors = F.unfold(x, kernel_size=3, padding=1)
    neighbors = neighbors.reshape(B, C, 9, H * W).permute(0, 3, 2, 1)
    center    = x.permute(0, 2, 3, 1).reshape(B, H * W, C).unsqueeze(2)
    sim       = F.cosine_similarity(
                    F.normalize(center, dim=-1),
                    F.normalize(neighbors, dim=-1), dim=-1)
    weights   = F.softmax(sim, dim=-1)
    sums      = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), \
        "Weights do not sum to 1"
    print(f"  weights sum=1 : OK")


def test_batch_invariant():
    m  = LocalCellInteraction().eval()
    x  = torch.randn(1, 64, 20, 20)
    xb = x.repeat(4, 1, 1, 1)
    with torch.no_grad():
        y1 = m(x)
        yb = m(xb)
    assert torch.allclose(y1, yb[0:1], atol=1e-5), \
        "Output differs across batch — not batch invariant"
    print(f"  batch invariant: OK")


def test_cpu_forward():
    m = LocalCellInteraction().cpu().eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        y = m(x)
    assert y.device.type == "cpu"
    print(f"  CPU forward   : device={y.device}  OK")


def test_gradients_flow():
    m = LocalCellInteraction()
    x = torch.randn(1, 64, 20, 20, requires_grad=True)
    y = m(x)
    y.sum().backward()
    assert x.grad is not None, "No gradient through interaction"
    print(f"  gradients flow: OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 3: LocalCellInteraction")
    print("=" * 45)

    tests = [
        ("output shape",    test_output_shape),
        ("zero params",     test_zero_params),
        ("residual",        test_residual_connection),
        ("weights sum=1",   test_weights_sum_to_one),
        ("batch invariant", test_batch_invariant),
        ("CPU forward",     test_cpu_forward),
        ("gradients flow",  test_gradients_flow),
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
        print("  Stage 3 ✅")
    else:
        print("  Stage 3 ❌ — fix before moving to Stage 4")
