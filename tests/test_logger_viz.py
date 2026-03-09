"""
tests/test_logger_viz.py
Run from AIVE_DEMO root:
    uv run python tests/test_logger_viz.py
"""

import torch
import sys
import os
import tempfile

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.logger        import Logger
from utils.visualization import draw_boxes, plot_training_curves, CLASS_NAMES


# ── Logger tests ─────────────────────────────────────────────

def test_logger_creates_csv():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = Logger(log_dir=tmpdir, run_name="test_run")
        assert os.path.exists(logger.csv_path), "CSV not created"
        logger.close()
    print(f"  logger CSV       : created  OK")


def test_logger_log_epoch():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = Logger(log_dir=tmpdir, run_name="test_run")
        train  = {'loss_total': 3.5, 'loss_ciou': 1.0,
                  'loss_focal': 1.5, 'loss_obj': 1.0}
        val    = {'mAP': 0.42, 'precision': 0.5,
                  'recall': 0.4, 'f1': 0.44}
        is_best = logger.log_epoch(1, train, val, lr=1e-3)
        assert is_best, "First epoch should always be best"
        logger.close()
    print(f"  log_epoch        : OK")


def test_logger_best_tracking():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = Logger(log_dir=tmpdir, run_name="test_run")
        train  = {'loss_total': 2.0, 'loss_ciou': 0.5,
                  'loss_focal': 1.0, 'loss_obj': 0.5}

        logger.log_epoch(1, train, {'mAP': 0.3, 'precision': 0.3,
                                    'recall': 0.3, 'f1': 0.3}, lr=1e-3)
        logger.log_epoch(2, train, {'mAP': 0.5, 'precision': 0.5,
                                    'recall': 0.5, 'f1': 0.5}, lr=1e-3)
        is_best = logger.log_epoch(
            3, train,
            {'mAP': 0.4, 'precision': 0.4, 'recall': 0.4, 'f1': 0.4},
            lr=1e-3
        )
        assert not is_best, "Epoch 3 mAP=0.4 < best=0.5 should not be best"
        assert abs(logger.best_map - 0.5) < 1e-6
        logger.close()
    print(f"  best tracking    : best_mAP={logger.best_map:.4f}  OK")


def test_logger_csv_has_rows():
    import csv
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = Logger(log_dir=tmpdir, run_name="test_run")
        for i in range(5):
            logger.log_epoch(i, {'loss_total': 3.0-i*0.1, 'loss_ciou': 1.0,
                                  'loss_focal': 1.0, 'loss_obj': 1.0},
                             {'mAP': i*0.1, 'precision': 0.5,
                              'recall': 0.5, 'f1': 0.5}, lr=1e-3)
        logger.close()

        with open(logger.csv_path) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 5, f"Expected 5 rows, got {len(rows)}"
    print(f"  CSV rows         : {len(rows)} rows  OK")


# ── Visualization tests ───────────────────────────────────────

def test_draw_boxes_returns_image():
    img    = torch.rand(3, 320, 320)
    boxes  = torch.tensor([[0.1, 0.1, 0.5, 0.5],
                            [0.6, 0.6, 0.9, 0.9]])
    labels = torch.tensor([0, 1])
    result = draw_boxes(img, boxes, labels)
    # Returns None if PIL not installed — that's OK
    if result is not None:
        assert result.size == (320, 320), f"Expected 320x320, got {result.size}"
        print(f"  draw_boxes       : PIL image {result.size}  OK")
    else:
        print(f"  draw_boxes       : PIL not available, skipped  OK")


def test_draw_boxes_empty():
    img    = torch.rand(3, 320, 320)
    boxes  = torch.zeros(0, 4)
    result = draw_boxes(img, boxes)
    print(f"  draw_boxes empty : no crash  OK")


def test_class_names_count():
    assert len(CLASS_NAMES) == 10, \
        f"Expected 10 class names, got {len(CLASS_NAMES)}"
    print(f"  class names      : {CLASS_NAMES}  OK")


def test_plot_no_crash():
    # Should not crash even if matplotlib not installed
    with tempfile.TemporaryDirectory() as tmpdir:
        logger   = Logger(log_dir=tmpdir, run_name="test_plot")
        for i in range(10):
            logger.log_epoch(i,
                {'loss_total': 3.0-i*0.2, 'loss_ciou': 1.0,
                 'loss_focal': 1.0, 'loss_obj': 1.0},
                {'mAP': i*0.1, 'precision': 0.5,
                 'recall': 0.5, 'f1': 0.5}, lr=1e-3)
        logger.close()
        save_path = os.path.join(tmpdir, "curves.png")
        plot_training_curves(logger.csv_path, save_path=save_path)
    print(f"  plot_curves      : no crash  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — logger + visualization")
    print("=" * 50)

    tests = [
        ("logger creates CSV",    test_logger_creates_csv),
        ("log_epoch",             test_logger_log_epoch),
        ("best tracking",         test_logger_best_tracking),
        ("CSV has rows",          test_logger_csv_has_rows),
        ("draw_boxes",            test_draw_boxes_returns_image),
        ("draw_boxes empty",      test_draw_boxes_empty),
        ("class names count",     test_class_names_count),
        ("plot no crash",         test_plot_no_crash),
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
        print("  logger + viz ✅")
    else:
        print("  logger + viz ❌ — fix before moving to dataset")
