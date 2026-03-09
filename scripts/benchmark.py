"""
scripts/benchmark.py
=====================
Measure CIN-V2 CPU latency and throughput.

Run from AIVE_DEMO root:
    uv run python scripts/benchmark.py
    uv run python scripts/benchmark.py --checkpoint checkpoints/best.pth

No dataset needed — uses a random input tensor.
Run this on both your training machine AND the Pentium A1018
to get ground-truth latency for the FYP report.
"""

import sys
import os
import argparse

THIS_FILE   = os.path.abspath(__file__)
SCRIPTS_DIR = os.path.dirname(THIS_FILE)
ROOT        = os.path.dirname(SCRIPTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.benchmark      import Benchmark
from configs.config_loader import load_config


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark CIN-V2')
    parser.add_argument('--config',     type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Optional: load trained weights')
    return parser.parse_args()


def main():
    args  = parse_args()
    cfg   = load_config(args.config)
    bench = Benchmark(cfg=cfg)

    if args.checkpoint:
        bench.load_checkpoint(args.checkpoint)

    bench.run(verbose=True)


if __name__ == '__main__':
    main()
