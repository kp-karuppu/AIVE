"""
tests/test_evaluator.py
Run from AIVE_DEMO root:
    uv run python tests/test_evaluator.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from torch.utils.data    import DataLoader
from models.cin_v2       import CINV2
from engine.evaluator    import Evaluator
from dataset.synthetic_dataset import SyntheticDataset
from dataset.collate_fn  import collate_fn
from configs.config_loader import load_config


def make_eval_setup(num_images=16, batch_size=4):
    cfg        = load_config()
    model      = CINV2(num_classes=cfg.model.num_classes).eval()
    ds         = SyntheticDataset(num_images=num_images)
    loader     = DataLoader(ds, batch_size=batch_size,
                            collate_fn=collate_fn)
    evaluator  = Evaluator(model, loader, cfg)
    return evaluator, cfg


def test_evaluator_returns_metrics():
    evaluator, _ = make_eval_setup()
    metrics      = evaluator.run(verbose=False)
    assert 'mAP'           in metrics
    assert 'precision'     in metrics
    assert 'recall'        in metrics
    assert 'f1'            in metrics
    assert 'per_class_ap'  in metrics
    print(f"  returns metrics  : keys={list(metrics.keys())}  OK")


def test_metrics_in_range():
    evaluator, _ = make_eval_setup()
    metrics      = evaluator.run(verbose=False)
    assert 0.0 <= metrics['mAP']       <= 1.0
    assert 0.0 <= metrics['precision'] <= 1.0
    assert 0.0 <= metrics['recall']    <= 1.0
    assert 0.0 <= metrics['f1']        <= 1.0
    print(f"  metrics in range : mAP={metrics['mAP']:.4f} "
          f"F1={metrics['f1']:.4f}  OK")


def test_per_class_ap_length():
    evaluator, cfg = make_eval_setup()
    metrics        = evaluator.run(verbose=False)
    assert len(metrics['per_class_ap']) == cfg.model.num_classes, \
        f"Expected {cfg.model.num_classes} classes, " \
        f"got {len(metrics['per_class_ap'])}"
    print(f"  per_class_ap len : {len(metrics['per_class_ap'])}  OK")


def test_no_grad_during_eval():
    # Verify model params have no grad after eval
    evaluator, _ = make_eval_setup()
    evaluator.run(verbose=False)
    for name, p in evaluator.model.named_parameters():
        assert p.grad is None, f"Unexpected grad at {name} during eval"
    print(f"  no grad in eval  : OK")


def test_eval_does_not_change_model():
    # Model weights must be identical before and after eval
    cfg        = load_config()
    model      = CINV2(num_classes=cfg.model.num_classes).eval()
    ds         = SyntheticDataset(num_images=8)
    loader     = DataLoader(ds, batch_size=4, collate_fn=collate_fn)
    evaluator  = Evaluator(model, loader, cfg)

    # Snapshot weights before
    before = {n: p.clone() for n, p in model.named_parameters()}
    evaluator.run(verbose=False)
    # Check weights after
    for n, p in model.named_parameters():
        assert torch.allclose(before[n], p), \
            f"Weight {n} changed during eval"
    print(f"  weights unchanged: OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — engine/evaluator.py")
    print("=" * 50)

    tests = [
        ("returns metrics",       test_evaluator_returns_metrics),
        ("metrics in range",      test_metrics_in_range),
        ("per_class_ap length",   test_per_class_ap_length),
        ("no grad during eval",   test_no_grad_during_eval),
        ("weights unchanged",     test_eval_does_not_change_model),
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
        print("  evaluator ✅")
    else:
        print("  evaluator ❌ — fix before moving to trainer")
