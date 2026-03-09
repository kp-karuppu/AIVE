"""
tests/test_s1_backbone.py
Run from cin_v2_project root:
    python -m tests.test_s1_backbone
"""

import torch
import sys
import os

# Always resolve to cin_v2_project root regardless of where
# this script is called from
THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)   # cin_v2_project/

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


from models.stages.backbone import Backbone, ConvBlock


def test_output_shape():
    model = Backbone().eval()
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 64, 80, 80), \
        f"Expected (1,64,80,80) got {y.shape}"
    print(f"  output shape   : {y.shape}  OK")


def test_batch_size_2():
    model = Backbone().eval()
    x = torch.randn(2, 3, 320, 320)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 64, 80, 80), \
        f"Expected (2,64,80,80) got {y.shape}"
    print(f"  batch=2 shape  : {y.shape}  OK")


def test_param_count():
    model = Backbone()
    total = sum(p.numel() for p in model.parameters())
    # block1: 3*32*3*3=864 (conv) + 32*2=64 (GN) = 928
    # block2 dw: 32*3*3=288, pw: 32*64=2048, GN: 64*2=128 → 2464
    # total expected: 928 + 2464 = 3392
    print(f"  param count    : {total:,}")
    assert total < 10_000, f"Backbone too large: {total}"
    print(f"  param check    : OK  (< 10,000)")


def test_no_batchnorm():
    model = Backbone()
    for name, module in model.named_modules():
        assert not isinstance(module, torch.nn.BatchNorm2d), \
            f"BatchNorm found at {name} — use GroupNorm"
    print(f"  no BatchNorm   : OK")


def test_groupnorm_groups():
    model = Backbone()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.GroupNorm):
            assert module.num_groups == 8, \
                f"{name}: expected 8 groups, got {module.num_groups}"
    print(f"  GroupNorm(8)   : OK")


def test_gradients_flow():
    model = Backbone()
    model.train()
    x = torch.randn(1, 3, 320, 320)
    y = model(x)
    loss = y.sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"No grad for {name}"
    print(f"  gradients flow : OK")


def test_convblock_depthwise():
    block = ConvBlock(32, 64, stride=1)
    # dw groups should equal in_channels
    assert block.dw.groups == 32, \
        f"Expected groups=32, got {block.dw.groups}"
    print(f"  dw groups=in_ch: OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 1: Backbone")
    print("=" * 45)

    tests = [
        ("output shape",        test_output_shape),
        ("batch size 2",        test_batch_size_2),
        ("param count",         test_param_count),
        ("no BatchNorm",        test_no_batchnorm),
        ("GroupNorm(8)",        test_groupnorm_groups),
        ("gradients flow",      test_gradients_flow),
        ("ConvBlock depthwise", test_convblock_depthwise),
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
        print("  Stage 1 ✅")
    else:
        print("  Stage 1 ❌ — fix before moving to Stage 2")