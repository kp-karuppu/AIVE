"""
tests/test_positional_bias.py
Run from AIVE_DEMO root:
    uv run python tests/test_positional_bias.py
""" 

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stages.positional_bias import PositionalBias


def test_output_shape():
    m = PositionalBias(grid_size=20).eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 64, 20, 20), \
        f"Expected (1,64,20,20) got {y.shape}"
    print(f"  output shape  : {y.shape}  OK")


def test_exactly_2_params():
    m      = PositionalBias(grid_size=20)
    params = sum(p.numel() for p in m.parameters())
    assert params == 2, f"Expected 2 params, got {params}"
    print(f"  param count   : {params}  (expected 2)  OK")


def test_lambda_init():
    m = PositionalBias(grid_size=20, init_value=0.1)
    assert abs(m.lambda1.item() - 0.1) < 1e-6
    assert abs(m.lambda2.item() - 0.1) < 1e-6
    print(f"  λ1={m.lambda1.item():.4f}  λ2={m.lambda2.item():.4f}  OK")


def test_offsets_buffer_not_param():
    m = PositionalBias(grid_size=20)
    param_names = [n for n, _ in m.named_parameters()]
    assert 'offsets' not in param_names, \
        "offsets should be a buffer, not a parameter"
    assert hasattr(m, 'offsets'), "offsets buffer missing"
    assert m.offsets.shape == (9, 2), \
        f"Expected offsets shape (9,2) got {m.offsets.shape}"
    print(f"  offsets buffer: shape={m.offsets.shape}  OK")


def test_lambdas_are_learnable():
    m = PositionalBias(grid_size=20)
    x = torch.randn(1, 64, 20, 20)
    y = m(x)
    y.sum().backward()
    assert m.lambda1.grad is not None, "λ1 has no gradient"
    assert m.lambda2.grad is not None, "λ2 has no gradient"
    print(f"  λ1 grad={m.lambda1.grad.item():.6f}  "
          f"λ2 grad={m.lambda2.grad.item():.6f}  OK")


def test_lambdas_update_after_step():
    m         = PositionalBias(grid_size=20, init_value=0.1)
    optimizer = torch.optim.SGD(m.parameters(), lr=0.1)
    x         = torch.randn(1, 64, 20, 20)

    l1_before = m.lambda1.item()
    l2_before = m.lambda2.item()

    y = m(x)
    y.sum().backward()
    optimizer.step()

    l1_after = m.lambda1.item()
    l2_after = m.lambda2.item()

    assert l1_before != l1_after or l2_before != l2_after, \
        "λ values did not update after optimizer step"
    print(f"  λ1: {l1_before:.6f} → {l1_after:.6f}  OK")
    print(f"  λ2: {l2_before:.6f} → {l2_after:.6f}  OK")


def test_cpu_forward():
    m = PositionalBias(grid_size=20).cpu().eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        y = m(x)
    assert y.device.type == "cpu"
    print(f"  CPU forward   : device={y.device}  OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 4: PositionalBias")
    print("=" * 45)

    tests = [
        ("output shape",      test_output_shape),
        ("exactly 2 params",  test_exactly_2_params),
        ("lambda init",       test_lambda_init),
        ("offsets is buffer", test_offsets_buffer_not_param),
        ("lambdas learnable", test_lambdas_are_learnable),
        ("lambdas update",    test_lambdas_update_after_step),
        ("CPU forward",       test_cpu_forward),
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
        print("  Stage 4 ✅")
    else:
        print("  Stage 4 ❌ — fix before moving to Stage 5")
