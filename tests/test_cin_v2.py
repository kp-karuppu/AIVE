"""
tests/test_cin_v2.py
Run from AIVE_DEMO root:
    uv run python tests/test_cin_v2.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.cin_v2 import CINV2


def test_output_shapes():
    m = CINV2(num_classes=10).eval()
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        o3, o4, o5 = m(x)
    assert o3.shape == (1, 15, 20, 20), f"o3: {o3.shape}"
    assert o4.shape == (1, 15, 10, 10), f"o4: {o4.shape}"
    assert o5.shape == (1, 15,  5,  5), f"o5: {o5.shape}"
    print(f"  o3 : {o3.shape}  OK")
    print(f"  o4 : {o4.shape}  OK")
    print(f"  o5 : {o5.shape}  OK")


def test_batch_size_4():
    m = CINV2(num_classes=10).eval()
    x = torch.randn(4, 3, 320, 320)
    with torch.no_grad():
        o3, o4, o5 = m(x)
    assert o3.shape[0] == 4
    assert o4.shape[0] == 4
    assert o5.shape[0] == 4
    print(f"  batch=4: o3{list(o3.shape)} o4{list(o4.shape)} o5{list(o5.shape)}  OK")


def test_param_count():
    m      = CINV2(num_classes=10)
    params = sum(p.numel() for p in m.parameters())
    print(f"  total params : {params:,}")
    # Should be close to proto.py result of 114,321
    assert params < 200_000, f"Model too large: {params:,}"
    print(f"  param check  : OK  (< 200,000)")


def test_no_batchnorm():
    m = CINV2(num_classes=10)
    for name, module in m.named_modules():
        assert not isinstance(module, torch.nn.BatchNorm2d), \
            f"BatchNorm found at {name}"
    print(f"  no BatchNorm : OK")


def test_raw_logits():
    m = CINV2(num_classes=10).eval()
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        o3, o4, o5 = m(x)
    all_out = torch.cat([o3.flatten(), o4.flatten(), o5.flatten()])
    assert (all_out < 0).any() or (all_out > 1).any(), \
        "Outputs look like sigmoid was applied — should be raw logits"
    print(f"  raw logits   : min={all_out.min():.3f} max={all_out.max():.3f}  OK")


def test_gradients_flow():
    m = CINV2(num_classes=10)
    x = torch.randn(1, 3, 320, 320)
    o3, o4, o5 = m(x)
    loss = o3.sum() + o4.sum() + o5.sum()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"
    # Check lambda1 and lambda2 specifically — novel contribution
    assert m.pos_bias.lambda1.grad is not None, "λ1 has no gradient"
    assert m.pos_bias.lambda2.grad is not None, "λ2 has no gradient"
    print(f"  gradients    : all params OK")
    print(f"  λ1 grad      : {m.pos_bias.lambda1.grad.item():.6f}  OK")
    print(f"  λ2 grad      : {m.pos_bias.lambda2.grad.item():.6f}  OK")


def test_cpu_forward():
    m = CINV2(num_classes=10).cpu().eval()
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        o3, o4, o5 = m(x)
    assert o3.device.type == "cpu"
    print(f"  CPU forward  : device={o3.device}  OK")


def test_inference_speed():
    import time
    m = CINV2(num_classes=10).cpu().eval()
    x = torch.randn(1, 3, 320, 320)

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            m(x)

    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(20):
            t0 = time.perf_counter()
            m(x)
            times.append((time.perf_counter() - t0) * 1000)

    avg = sum(times) / len(times)
    print(f"  CPU latency  : {avg:.1f} ms avg over 20 runs")
    # Lenovo B490 target < 150ms — on i5 should be well under 50ms
    assert avg < 200, f"Too slow: {avg:.1f} ms"
    print(f"  latency check: OK  (< 200ms on this CPU)")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Full Model: CINV2")
    print("=" * 45)

    tests = [
        ("output shapes",    test_output_shapes),
        ("batch size 4",     test_batch_size_4),
        ("param count",      test_param_count),
        ("no BatchNorm",     test_no_batchnorm),
        ("raw logits",       test_raw_logits),
        ("gradients flow",   test_gradients_flow),
        ("CPU forward",      test_cpu_forward),
        ("inference speed",  test_inference_speed),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name:<20} FAILED — {e}")

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  CINV2 Full Model ✅")
    else:
        print("  CINV2 Full Model ❌ — fix before moving to model_info.py")
