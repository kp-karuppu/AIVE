"""
tests/test_pyramid.py
Run from AIVE_DEMO root:
    uv run python tests/test_pyramid.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stages.pyramid import FeaturePyramid


def test_output_shapes():
    m = FeaturePyramid(channels=64).eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        p3, p4, p5 = m(x)
    assert p3.shape == (1, 64, 20, 20), f"P3: expected (1,64,20,20) got {p3.shape}"
    assert p4.shape == (1, 64, 10, 10), f"P4: expected (1,64,10,10) got {p4.shape}"
    assert p5.shape == (1, 64,  5,  5), f"P5: expected (1,64,5,5)   got {p5.shape}"
    print(f"  P3 shape : {p3.shape}  OK")
    print(f"  P4 shape : {p4.shape}  OK")
    print(f"  P5 shape : {p5.shape}  OK")


def test_batch_size_4():
    m = FeaturePyramid(channels=64).eval()
    x = torch.randn(4, 64, 20, 20)
    with torch.no_grad():
        p3, p4, p5 = m(x)
    assert p3.shape[0] == 4
    assert p4.shape[0] == 4
    assert p5.shape[0] == 4
    print(f"  batch=4  : P3{list(p3.shape)} P4{list(p4.shape)} P5{list(p5.shape)}  OK")


def test_scales_are_distinct():
    # Each scale should produce different feature values
    m = FeaturePyramid(channels=64).eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        p3, p4, p5 = m(x)
    # P3 and P5 are different spatial sizes — just check they're not identical in value
    p3_sample = p3[0, :, :5, :5]
    p5_sample = p5[0, :, :5, :5]
    assert not torch.allclose(p3_sample, p5_sample, atol=1e-4), \
        "P3 and P5 have identical values — FPN not working"
    print(f"  scales distinct: OK")


def test_no_batchnorm():
    m = FeaturePyramid(channels=64)
    for name, module in m.named_modules():
        assert not isinstance(module, torch.nn.BatchNorm2d), \
            f"BatchNorm found at {name} — use GroupNorm"
    print(f"  no BatchNorm   : OK")


def test_gradients_flow_all_scales():
    m = FeaturePyramid(channels=64)
    x = torch.randn(1, 64, 20, 20, requires_grad=True)
    p3, p4, p5 = m(x)
    loss = p3.sum() + p4.sum() + p5.sum()
    loss.backward()
    assert x.grad is not None, "No gradient to input"
    for name, p in m.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"
    print(f"  gradients flow : all scales  OK")


def test_topdown_fusion_works():
    # P3 should be influenced by P5 through top-down path
    # Run same input, zero out the down layers → P3 changes
    m  = FeaturePyramid(channels=64).eval()
    x  = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        p3_normal, _, _ = m(x)

    # Zero out skip_p4 weights → P4 gets no c4 contribution
    m.skip_p4.weight.data.zero_()
    m.skip_p4.bias.data.zero_()
    with torch.no_grad():
        p3_zeroed, _, _ = m(x)

    assert not torch.allclose(p3_normal, p3_zeroed, atol=1e-4), \
        "Top-down fusion not affecting P3"
    print(f"  top-down fusion: P3 changes when skip_p4 zeroed  OK")


def test_cpu_forward():
    m = FeaturePyramid(channels=64).cpu().eval()
    x = torch.randn(1, 64, 20, 20)
    with torch.no_grad():
        p3, p4, p5 = m(x)
    assert p3.device.type == "cpu"
    print(f"  CPU forward    : device={p3.device}  OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 6: FeaturePyramid")
    print("=" * 45)

    tests = [
        ("output shapes P3/P4/P5", test_output_shapes),
        ("batch size 4",           test_batch_size_4),
        ("scales are distinct",    test_scales_are_distinct),
        ("no BatchNorm",           test_no_batchnorm),
        ("gradients all scales",   test_gradients_flow_all_scales),
        ("top-down fusion",        test_topdown_fusion_works),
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
        print("  Stage 6 ✅")
    else:
        print("  Stage 6 ❌ — fix before moving to Stage 7")
