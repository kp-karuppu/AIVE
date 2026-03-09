"""
scripts/evaluate.py
====================
Evaluate a trained CIN-V2 checkpoint on val or test split.

Run from AIVE_DEMO root:
    uv run python scripts/evaluate.py
    uv run python scripts/evaluate.py --split test
    uv run python scripts/evaluate.py --checkpoint checkpoints/best.pth
    uv run python scripts/evaluate.py --split test --iou 0.75

Prints:
    mAP@0.5, Precision, Recall, F1
    Per-class AP breakdown
"""

import sys
import os
import argparse
import torch
from torch.utils.data import DataLoader

THIS_FILE   = os.path.abspath(__file__)
SCRIPTS_DIR = os.path.dirname(THIS_FILE)
ROOT        = os.path.dirname(SCRIPTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.cin_v2          import CINV2
from engine.evaluator       import Evaluator
from dataset.coco_dataset   import CocoDataset
from dataset.transforms     import ValTransform
from dataset.collate_fn     import collate_fn
from configs.config_loader  import load_config
from utils.visualization    import CLASS_NAMES


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate CIN-V2')
    parser.add_argument('--config',     type=str, default=None)
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/best.pth')
    parser.add_argument('--split',      type=str, default='val',
                        choices=['val', 'test'])
    parser.add_argument('--iou',        type=float, default=0.5,
                        help='IoU threshold for mAP (default 0.5)')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    model = CINV2(num_classes=cfg.model.num_classes,
                  channels=cfg.model.channels).to(device)

    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Run scripts/train.py first.")
        sys.exit(1)

    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    epoch = state.get('epoch', '?')
    print(f"Loaded: {args.checkpoint}  (epoch {epoch})")

    # Dataset
    if args.split == 'val':
        img_dir  = cfg.data.valid_dir
        ann_file = cfg.data.valid_ann
    else:
        img_dir  = cfg.data.test_dir
        ann_file = cfg.data.test_ann

    ds = CocoDataset(
        img_dir        = img_dir,
        ann_file       = ann_file,
        transform      = ValTransform(cfg.model.input_size),
        coco_id_to_idx = cfg.coco_id_to_idx
    )
    loader = DataLoader(
        ds, batch_size=cfg.training.batch_size,
        shuffle=False, num_workers=cfg.data.num_workers,
        collate_fn=collate_fn
    )
    print(f"Evaluating on {args.split}: {len(ds)} images\n")

    # Run evaluation
    evaluator = Evaluator(model, loader, cfg)
    metrics   = evaluator.run(iou_threshold=args.iou, verbose=True)

    # Per-class breakdown
    print(f"\nPer-class AP @ IoU={args.iou}:")
    print("-" * 35)
    for i, ap in enumerate(metrics['per_class_ap']):
        name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i)
        print(f"  {name:<12} : {ap:.4f}")
    print("-" * 35)
    print(f"  {'mAP':<12} : {metrics['mAP']:.4f}")


if __name__ == '__main__':
    main()
