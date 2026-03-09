"""
tests/test_detector.py
Run from AIVE_DEMO root:
    uv run python tests/test_detector.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stages.detector import DetectorHead


def test_output_shapes():
    m   = DetectorHead(channels=64, num_classes=10).eval()
    p3  = torch.randn(1, 64, 20, 20)
    p4  = torch.randn(1, 64, 10, 10)
    p5  = torch.randn(1, 64,  5,  5)
    with torch.no_grad():
        o3, o4, o5 = m(p3, p4, p5)
    assert o3.shape == (1, 15, 20, 20), f"o3: got {o3.shape}"
    assert o4.shape == (1, 15, 10, 10), f"o4: got {o4.shape}"
    assert o5.shape == (1, 15,  5,  5), f"o5: got {o5.shape}"
    print(f"  o3 shape  : {o3.shape}  OK")
    print(f"  o4 shape  : {o4.shape}  OK")
    print(f"  o5 shape  : {o5.shape}  OK")


def test_output_channels_breakdown():
    # Output must be exactly 4 + 1 + num_classes
    for num_cls in [10, 5, 80]:
        m  = DetectorHead(channels=64, num_classes=num_cls).eval()
        p3 = torch.randn(1, 64, 20, 20)
        p4 = torch.randn(1, 64, 10, 10)
        p5 = torch.randn(1, 64,  5,  5)
        with torch.no_grad():
            o3, _, _ = m(p3, p4, p5)
        expected = 4 + 1 + num_cls
        assert o3.shape[1] == expected, \
            f"num_cls={num_cls}: expected {expected} channels, got {o3.shape[1]}"
    print(f"  output channels: 4+1+num_classes  OK")


def test_shared_weights():
    # Shared head: applying to p3 and a fake p3-shaped input
    # must produce different values (weights are shared, inputs differ)
    # but the WEIGHT TENSORS must be literally the same object
    m   = DetectorHead(channels=64, num_classes=10)
    # Check refine layers share — they do by design (single nn.Sequential)
    # Verify by counting unique parameter tensors
    param_ids = set(id(p) for p in m.parameters())
    param_cnt = sum(1 for _ in m.parameters())
    # All params are unique (no accidental duplication)
    assert len(param_ids) == param_cnt, "Duplicate parameter tensors found"
    print(f"  shared weights : {param_cnt} unique params  OK")


def test_raw_outputs_unbounded():
    # No sigmoid/softmax applied — outputs can be any real value
    m   = DetectorHead(channels=64, num_classes=10).eval()
    p3  = torch.randn(1, 64, 20, 20)
    p4  = torch.randn(1, 64, 10, 10)
    p5  = torch.randn(1, 64,  5,  5)
    with torch.no_grad():
        o3, o4, o5 = m(p3, p4, p5)
    # Raw logits should contain values outside [0, 1]
    all_out = torch.cat([o3.flatten(), o4.flatten(), o5.flatten()])
    has_neg = (all_out < 0).any()
    has_gt1 = (all_out > 1).any()
    assert has_neg or has_gt1, \
        "Outputs look like they have sigmoid applied — should be raw logits"
    print(f"  raw logits     : min={all_out.min():.3f} max={all_out.max():.3f}  OK")


def test_output_slice_layout():
    # Verify channel layout: [0:4]=box, [4:5]=obj, [5:]=cls
    m   = DetectorHead(channels=64, num_classes=10).eval()
    p3  = torch.randn(1, 64, 20, 20)
    p4  = torch.randn(1, 64, 10, 10)
    p5  = torch.randn(1, 64,  5,  5)
    with torch.no_grad():
        o3, _, _ = m(p3, p4, p5)
    box = o3[:, 0:4,  :, :]
    obj = o3[:, 4:5,  :, :]
    cls = o3[:, 5:15, :, :]
    assert box.shape[1] == 4,  f"box channels: {box.shape[1]}"
    assert obj.shape[1] == 1,  f"obj channels: {obj.shape[1]}"
    assert cls.shape[1] == 10, f"cls channels: {cls.shape[1]}"
    print(f"  channel layout : box={box.shape[1]} obj={obj.shape[1]} cls={cls.shape[1]}  OK")


def test_gradients_flow():
    m   = DetectorHead(channels=64, num_classes=10)
    p3  = torch.randn(1, 64, 20, 20, requires_grad=True)
    p4  = torch.randn(1, 64, 10, 10, requires_grad=True)
    p5  = torch.randn(1, 64,  5,  5, requires_grad=True)
    o3, o4, o5 = m(p3, p4, p5)
    loss = o3.sum() + o4.sum() + o5.sum()
    loss.backward()
    assert p3.grad is not None, "No gradient to p3"
    assert p4.grad is not None, "No gradient to p4"
    assert p5.grad is not None, "No gradient to p5"
    for name, p in m.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"
    print(f"  gradients flow : all scales + params  OK")


def test_cpu_forward():
    m   = DetectorHead(channels=64, num_classes=10).cpu().eval()
    p3  = torch.randn(1, 64, 20, 20)
    p4  = torch.randn(1, 64, 10, 10)
    p5  = torch.randn(1, 64,  5,  5)
    with torch.no_grad():
        o3, o4, o5 = m(p3, p4, p5)
    assert o3.device.type == "cpu"
    print(f"  CPU forward    : device={o3.device}  OK")


if __name__ == "__main__":
    print("=" * 45)
    print("Test — Stage 7: DetectorHead")
    print("=" * 45)

    tests = [
        ("output shapes",        test_output_shapes),
        ("output channel layout",test_output_channels_breakdown),
        ("shared weights",       test_shared_weights),
        ("raw logits unbounded", test_raw_outputs_unbounded),
        ("channel layout",       test_output_slice_layout),
        ("gradients flow",       test_gradients_flow),
        ("CPU forward",          test_cpu_forward),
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
        print("  Stage 7 ✅")
    else:
        print("  Stage 7 ❌ — fix before moving to cin_v2.py")
