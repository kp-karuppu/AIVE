"""
tests/test_dataset.py
Run from AIVE_DEMO root:
    uv run python tests/test_dataset.py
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
from dataset.transforms  import TrainTransform, ValTransform, letterbox, adjust_boxes_letterbox
from dataset.collate_fn  import collate_fn
from dataset.synthetic_dataset import SyntheticDataset


# ── Letterbox ─────────────────────────────────────────────────

def test_letterbox_square_input():
    from PIL import Image
    img = Image.new('RGB', (640, 640))
    out, pad_l, pad_t, new_w, new_h = letterbox(img, 320)
    assert out.size == (320, 320)
    assert pad_l == 0 and pad_t == 0
    assert new_w == 320 and new_h == 320
    print(f"  letterbox square : {out.size} pad=({pad_l},{pad_t})  OK")


def test_letterbox_landscape():
    from PIL import Image
    # 640x480 → scale=0.5 → 320x240, pad top/bottom 40px each
    img = Image.new('RGB', (640, 480))
    out, pad_l, pad_t, new_w, new_h = letterbox(img, 320)
    assert out.size == (320, 320)
    assert new_w == 320 and new_h == 240
    assert pad_t == 40 and pad_l == 0
    print(f"  letterbox landscape: {out.size} pad_top={pad_t}  OK")


def test_letterbox_portrait():
    from PIL import Image
    # 480x640 → scale=0.5 → 240x320, pad left/right 40px each
    img = Image.new('RGB', (480, 640))
    out, pad_l, pad_t, new_w, new_h = letterbox(img, 320)
    assert out.size == (320, 320)
    assert new_w == 240 and new_h == 320
    assert pad_l == 40 and pad_t == 0
    print(f"  letterbox portrait : {out.size} pad_left={pad_l}  OK")


def test_adjust_boxes_letterbox():
    # Landscape: 640x480 → new_w=320, new_h=240, pad_top=40
    boxes   = torch.tensor([[0.0, 0.0, 1.0, 1.0]])  # full image box
    adjusted = adjust_boxes_letterbox(boxes, pad_left=0, pad_top=40,
                                       new_w=320, new_h=240, input_size=320)
    # y1 = (0.0*240 + 40)/320 = 40/320 = 0.125
    # y2 = (1.0*240 + 40)/320 = 280/320 = 0.875
    assert abs(adjusted[0, 1].item() - 40/320)  < 1e-4
    assert abs(adjusted[0, 3].item() - 280/320) < 1e-4
    assert adjusted[0, 0].item() == 0.0   # x unchanged
    assert adjusted[0, 2].item() == 1.0
    print(f"  box adjustment   : {adjusted[0].tolist()}  OK")


# ── Transforms ───────────────────────────────────────────────

def test_train_transform_shape():
    from PIL import Image
    # Non-square image — letterbox should handle it
    img   = Image.new('RGB', (640, 480))
    boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    t     = TrainTransform(input_size=320)
    out_img, out_boxes = t(img, boxes)
    assert out_img.shape   == (3, 320, 320)
    assert out_boxes.shape == (1, 4)
    assert out_boxes.min() >= 0.0
    assert out_boxes.max() <= 1.0
    print(f"  train transform  : img{list(out_img.shape)} "
          f"boxes{list(out_boxes.shape)}  OK")


def test_val_transform_shape():
    from PIL import Image
    img   = Image.new('RGB', (1280, 720))
    boxes = torch.tensor([[0.2, 0.2, 0.8, 0.8]])
    t     = ValTransform(input_size=320)
    out_img, out_boxes = t(img, boxes)
    assert out_img.shape == (3, 320, 320)
    # Boxes adjusted for letterbox — should be inside [0,1]
    assert out_boxes.min() >= 0.0
    assert out_boxes.max() <= 1.0
    print(f"  val transform    : img{list(out_img.shape)} "
          f"boxes in [0,1]  OK")


def test_transform_empty_boxes():
    from PIL import Image
    img   = Image.new('RGB', (640, 480))
    boxes = torch.zeros(0, 4)
    t     = TrainTransform(input_size=320)
    out_img, out_boxes = t(img, boxes)
    assert out_boxes.shape == (0, 4)
    print(f"  empty boxes      : shape={out_boxes.shape}  OK")


# ── Collate ──────────────────────────────────────────────────

def test_collate_fn():
    batch = [
        (torch.rand(3,320,320), torch.rand(3,4), torch.zeros(3,dtype=torch.long)),
        (torch.rand(3,320,320), torch.rand(7,4), torch.zeros(7,dtype=torch.long)),
    ]
    images, gt_boxes, gt_labels = collate_fn(batch)
    assert images.shape       == (2, 3, 320, 320)
    assert len(gt_boxes)      == 2
    assert gt_boxes[0].shape  == (3, 4)
    assert gt_boxes[1].shape  == (7, 4)
    print(f"  collate_fn       : images{list(images.shape)} "
          f"boxes=[{gt_boxes[0].shape[0]},{gt_boxes[1].shape[0]}]  OK")


# ── Synthetic Dataset ─────────────────────────────────────────

def test_synthetic_dataset_item():
    ds = SyntheticDataset(num_images=10)
    image, boxes, labels = ds[0]
    assert image.shape == (3, 320, 320)
    assert boxes.shape[1] == 4
    assert boxes.min() >= 0.0
    assert boxes.max() <= 1.0
    print(f"  synthetic item   : img{list(image.shape)} "
          f"boxes{list(boxes.shape)}  OK")


def test_dataloader_with_collate():
    ds     = SyntheticDataset(num_images=16)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn)
    images, gt_boxes, gt_labels = next(iter(loader))
    assert images.shape == (4, 3, 320, 320)
    assert len(gt_boxes) == 4
    print(f"  dataloader       : images{list(images.shape)}  OK")


# ── CocoDataset (only if real data exists) ───────────────────

def test_coco_dataset_if_available():
    ann_file = os.path.join(ROOT, "data", "mini_coco",
                            "annotations", "instances_train.json")
    img_dir  = os.path.join(ROOT, "data", "mini_coco", "train")

    if not os.path.exists(ann_file) or not os.path.exists(img_dir):
        print(f"  coco dataset     : skipped (data not found)")
        return

    from dataset.coco_dataset import CocoDataset
    coco_id_to_idx = {1:0,3:1,4:2,6:3,17:4,18:5,44:6,62:7,72:8,73:9}
    ds = CocoDataset(
        img_dir=img_dir, ann_file=ann_file,
        transform=ValTransform(320),
        coco_id_to_idx=coco_id_to_idx
    )
    assert len(ds) == 347, f"Expected 347, got {len(ds)}"

    # Test a few images to verify letterbox handles different sizes
    for idx in [0, 100, 200, 346]:
        image, boxes, labels = ds[idx]
        assert image.shape == (3, 320, 320), \
            f"img[{idx}] shape {image.shape}"
        if len(boxes) > 0:
            assert boxes.min() >= 0.0
            assert boxes.max() <= 1.0

    print(f"  coco dataset     : {len(ds)} images, letterbox OK  ✅")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — dataset/")
    print("=" * 50)

    tests = [
        ("letterbox square",       test_letterbox_square_input),
        ("letterbox landscape",    test_letterbox_landscape),
        ("letterbox portrait",     test_letterbox_portrait),
        ("box adjustment",         test_adjust_boxes_letterbox),
        ("train transform shape",  test_train_transform_shape),
        ("val transform shape",    test_val_transform_shape),
        ("transform empty boxes",  test_transform_empty_boxes),
        ("collate_fn",             test_collate_fn),
        ("synthetic item",         test_synthetic_dataset_item),
        ("dataloader + collate",   test_dataloader_with_collate),
        ("coco dataset",           test_coco_dataset_if_available),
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
        print("  dataset ✅")
    else:
        print("  dataset ❌ — fix before moving to engine/")