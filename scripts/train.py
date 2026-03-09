"""
scripts/train.py
=================
Entry point for training CIN-V2.

Run from AIVE_DEMO root:
    uv run python scripts/train.py
    uv run python scripts/train.py --config configs/config.yaml
    uv run python scripts/train.py --resume checkpoints/last.pth

Saves:
    checkpoints/best.pth  — best mAP checkpoint
    checkpoints/last.pth  — latest checkpoint
    logs/<timestamp>.csv  — training log
"""

import sys
import os
import argparse
import torch

THIS_FILE = os.path.abspath(__file__)
SCRIPTS_DIR = os.path.dirname(THIS_FILE)
ROOT        = os.path.dirname(SCRIPTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.trainer        import Trainer
from configs.config_loader import load_config


def parse_args():
    parser = argparse.ArgumentParser(description='Train CIN-V2')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config.yaml')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    return parser.parse_args()


def main():
    args    = parse_args()
    cfg     = load_config(args.config)
    trainer = Trainer(cfg=cfg)

    # Resume from checkpoint if specified
    if args.resume:
        if not os.path.exists(args.resume):
            print(f"Checkpoint not found: {args.resume}")
            sys.exit(1)
        state = torch.load(args.resume, map_location=trainer.device)
        trainer.model.load_state_dict(state['model'])
        trainer.optimizer.load_state_dict(state['optim'])
        print(f"Resumed from: {args.resume}  "
              f"(epoch {state['epoch']}, "
              f"mAP {state['metrics'].get('mAP', 0):.4f})")

    trainer.run()


if __name__ == '__main__':
    main()
