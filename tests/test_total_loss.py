"""
tests/test_total_loss.py
Run from AIVE_DEMO root:
    uv run python tests/test_total_loss.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.cin_v2      import CINV2
from losses.total_loss  import total_loss


def make_batch(B=2, num_obj=3):
    """Helper — make fake batch of predictions and targets."""
    model = CINV2(num_classes=10).eval()
    x     = torch.randn(B, 3, 320, 320)
    with torch.no_grad():
        preds = model(x)   # out3, out4, out5

    gt_boxes_list  = []
    gt_labels_list = []
    for _ in range(B):
        boxes  = torch.rand(num_obj, 4)
        # Make valid xyxy boxes
        boxes  = torch.stack([
            boxes[:, 0].clamp(0, 0.4),
            boxes[:, 1].clamp(0, 0.4),
            boxes[:, 0].clamp(0, 0.4) + torch.rand(num_obj) * 0.4 + 0.1,
            boxes[:, 1].clamp(0, 0.4) + torch.rand(num_obj) * 0.4 + 0.1,
        ], dim=1).clamp(0, 1)
        labels = torch.randint(0, 10, (num_obj,))
        gt_boxes_list.append(boxes)
        gt_labels_list.append(labels)

    return preds, gt_boxes_list, gt_labels_list


def test_returns_four_values():
    preds, boxes, labels = make_batch()
    result = total_loss(preds, boxes, labels)
    assert len(result) == 4, f"Expected 4 values, got {len(result)}"
    print(f"  returns 4 values : OK")


def test_loss_is_scalar():
    preds, boxes, labels = make_batch()
    lt, lc, lf, lo = total_loss(preds, boxes, labels)
    assert lt.shape == torch.Size([]), f"total loss not scalar: {lt.shape}"
    print(f"  loss is scalar   : OK")


def test_loss_is_positive():
    preds, boxes, labels = make_batch()
    lt, lc, lf, lo = total_loss(preds, boxes, labels)
    assert lt.item() > 0, f"Expected positive loss, got {lt.item()}"
    print(f"  loss positive    : total={lt.item():.4f}  OK")


def test_no_nan():
    preds, boxes, labels = make_batch(B=4, num_obj=5)
    lt, lc, lf, lo = total_loss(preds, boxes, labels)
    assert not torch.isnan(lt), f"NaN in total loss"
    assert not torch.isnan(lc), f"NaN in ciou loss"
    assert not torch.isnan(lf), f"NaN in focal loss"
    assert not torch.isnan(lo), f"NaN in obj loss"
    print(f"  no NaN           : ciou={lc:.4f} focal={lf:.4f} obj={lo:.4f}  OK")


def test_gradients_flow_to_model():
    model  = CINV2(num_classes=10)
    x      = torch.randn(2, 3, 320, 320)
    preds  = model(x)

    gt_boxes_list  = [torch.tensor([[0.1, 0.1, 0.5, 0.5],
                                    [0.6, 0.6, 0.9, 0.9]])] * 2
    gt_labels_list = [torch.tensor([0, 1])] * 2

    lt, _, _, _ = total_loss(preds, gt_boxes_list, gt_labels_list)
    lt.backward()

    # Check gradients reach model params
    for name, p in model.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"

    # Specifically check λ1 and λ2
    assert model.pos_bias.lambda1.grad is not None
    assert model.pos_bias.lambda2.grad is not None
    print(f"  gradients to model: all params  OK")
    print(f"  λ1 grad : {model.pos_bias.lambda1.grad.item():.6f}  OK")
    print(f"  λ2 grad : {model.pos_bias.lambda2.grad.item():.6f}  OK")


def test_empty_gt_no_crash():
    # Image with zero objects — common edge case
    model  = CINV2(num_classes=10).eval()
    x      = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        preds = model(x)

    gt_boxes_list  = [torch.zeros(0, 4)]
    gt_labels_list = [torch.zeros(0, dtype=torch.long)]

    lt, lc, lf, lo = total_loss(preds, gt_boxes_list, gt_labels_list)
    assert not torch.isnan(lt), "NaN loss for empty GT"
    assert lc.item() == 0.0,    "CIoU should be 0 for empty GT"
    assert lf.item() == 0.0,    "Focal should be 0 for empty GT"
    print(f"  empty gt no crash: total={lt.item():.4f}  OK")


def test_loss_decreases_with_training():
    # 30 gradient steps should reduce loss
    model     = CINV2(num_classes=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x         = torch.randn(2, 3, 320, 320)

    gt_boxes_list  = [torch.tensor([[0.2, 0.2, 0.6, 0.6]])] * 2
    gt_labels_list = [torch.tensor([0])] * 2

    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        preds       = model(x)
        lt, _, _, _ = total_loss(preds, gt_boxes_list, gt_labels_list)
        lt.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        losses.append(lt.item())

    first5 = sum(losses[:5])  / 5
    last5  = sum(losses[-5:]) / 5
    print(f"  loss decrease    : {first5:.4f} → {last5:.4f}", end="  ")
    assert last5 < first5, f"Loss did not decrease: {first5:.4f} → {last5:.4f}"
    print(f"OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — losses/total_loss.py")
    print("=" * 50)

    tests = [
        ("returns 4 values",      test_returns_four_values),
        ("loss is scalar",        test_loss_is_scalar),
        ("loss is positive",      test_loss_is_positive),
        ("no NaN",                test_no_nan),
        ("gradients to model",    test_gradients_flow_to_model),
        ("empty gt no crash",     test_empty_gt_no_crash),
        ("loss decreases",        test_loss_decreases_with_training),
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
        print("  total_loss ✅")
    else:
        print("  total_loss ❌ — fix before moving to nms")
