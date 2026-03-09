"""
tests/test_losses.py
Run from AIVE_DEMO root:
    uv run python tests/test_losses.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from losses.losses import ciou_loss, focal_loss, obj_loss


# ── CIoU Loss ────────────────────────────────────────────────

def test_ciou_perfect_prediction():
    # Perfect prediction → CIoU=1 → loss=0
    boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    loss  = ciou_loss(boxes, boxes)
    assert abs(loss.item()) < 1e-4, f"Expected ~0, got {loss.item()}"
    print(f"  ciou perfect      : {loss.item():.6f}  (expected ~0)  OK")


def test_ciou_empty():
    pred   = torch.zeros(0, 4)
    target = torch.zeros(0, 4)
    loss   = ciou_loss(pred, target)
    assert loss.item() == 0.0
    print(f"  ciou empty        : {loss.item()}  OK")


def test_ciou_no_overlap():
    pred   = torch.tensor([[0.0, 0.0, 0.2, 0.2]])
    target = torch.tensor([[0.8, 0.8, 1.0, 1.0]])
    loss   = ciou_loss(pred, target)
    # CIoU can be negative for non-overlapping boxes → loss > 1
    assert loss.item() > 0.5, f"Expected large loss, got {loss.item()}"
    print(f"  ciou no overlap   : {loss.item():.4f}  OK")


def test_ciou_gradients():
    pred   = torch.tensor([[0.1, 0.1, 0.4, 0.4]], requires_grad=True)
    target = torch.tensor([[0.2, 0.2, 0.5, 0.5]])
    loss   = ciou_loss(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any(), "NaN in CIoU gradients"
    print(f"  ciou gradients    : {pred.grad.tolist()}  OK")


# ── Focal Loss ────────────────────────────────────────────────

def test_focal_perfect_prediction():
    # Very confident correct prediction → loss near 0
    logits  = torch.tensor([[10.0, -10.0, -10.0]])  # confident class 0
    targets = torch.tensor([0])
    loss    = focal_loss(logits, targets)
    assert loss.item() < 0.01, f"Expected ~0, got {loss.item()}"
    print(f"  focal perfect     : {loss.item():.6f}  OK")


def test_focal_wrong_prediction():
    # Confident wrong prediction → high loss
    logits  = torch.tensor([[-10.0, 10.0, -10.0]])  # confident class 1
    targets = torch.tensor([0])                       # but true is class 0
    loss    = focal_loss(logits, targets)
    assert loss.item() > 1.0, f"Expected large loss, got {loss.item()}"
    print(f"  focal wrong pred  : {loss.item():.4f}  OK")


def test_focal_empty():
    logits  = torch.zeros(0, 10)
    targets = torch.zeros(0, dtype=torch.long)
    loss    = focal_loss(logits, targets)
    assert loss.item() == 0.0
    print(f"  focal empty       : {loss.item()}  OK")


def test_focal_gradients():
    logits  = torch.randn(5, 10, requires_grad=True)
    targets = torch.randint(0, 10, (5,))
    loss    = focal_loss(logits, targets)
    loss.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any(), "NaN in focal gradients"
    print(f"  focal gradients   : no NaN  OK")


def test_focal_gamma_downweights_easy():
    # With gamma>0, confident correct predictions get lower loss
    logits  = torch.tensor([[5.0, -5.0]])    # confident class 0
    targets = torch.tensor([0])
    loss_g0 = focal_loss(logits, targets, gamma=0.0)  # standard BCE
    loss_g2 = focal_loss(logits, targets, gamma=2.0)  # focal
    assert loss_g2.item() < loss_g0.item(), \
        f"Focal (gamma=2) should be less than BCE: {loss_g2:.4f} vs {loss_g0:.4f}"
    print(f"  focal gamma effect: BCE={loss_g0:.4f} focal={loss_g2:.4f}  OK")


# ── Obj Loss ─────────────────────────────────────────────────

def test_obj_all_positive():
    pred    = torch.ones(100) * 10.0    # very confident positive
    targets = torch.ones(100)
    loss    = obj_loss(pred, targets)
    assert loss.item() < 0.01, f"Expected ~0, got {loss.item()}"
    print(f"  obj all positive  : {loss.item():.6f}  OK")


def test_obj_all_negative():
    pred    = torch.ones(100) * -10.0   # very confident negative
    targets = torch.zeros(100)
    loss    = obj_loss(pred, targets)
    assert loss.item() < 0.01, f"Expected ~0, got {loss.item()}"
    print(f"  obj all negative  : {loss.item():.6f}  OK")


def test_obj_empty():
    pred    = torch.zeros(0)
    targets = torch.zeros(0)
    loss    = obj_loss(pred, targets)
    assert loss.item() == 0.0
    print(f"  obj empty         : {loss.item()}  OK")


def test_obj_gradients():
    pred    = torch.randn(400, requires_grad=True)
    targets = torch.randint(0, 2, (400,)).float()
    loss    = obj_loss(pred, targets)
    loss.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any(), "NaN in obj gradients"
    print(f"  obj gradients     : no NaN  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — losses: ciou / focal / obj")
    print("=" * 50)

    tests = [
        # CIoU
        ("ciou perfect=0",        test_ciou_perfect_prediction),
        ("ciou empty",            test_ciou_empty),
        ("ciou no overlap",       test_ciou_no_overlap),
        ("ciou gradients",        test_ciou_gradients),
        # Focal
        ("focal perfect~0",       test_focal_perfect_prediction),
        ("focal wrong pred",      test_focal_wrong_prediction),
        ("focal empty",           test_focal_empty),
        ("focal gradients",       test_focal_gradients),
        ("focal gamma effect",    test_focal_gamma_downweights_easy),
        # Obj
        ("obj all positive",      test_obj_all_positive),
        ("obj all negative",      test_obj_all_negative),
        ("obj empty",             test_obj_empty),
        ("obj gradients",         test_obj_gradients),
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
        print("  losses ✅")
    else:
        print("  losses ❌ — fix before moving to total_loss")
