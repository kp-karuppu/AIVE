"""
models/model_info.py
=====================
Prints a clean summary of model stats:
  - Total parameters
  - Trainable parameters
  - Model size (MB)
  - FLOPs (manual estimate — thop miscounts custom ops)
  - Per-stage parameter breakdown
  - CPU latency benchmark

Usage:
    uv run python models/model_info.py
    from models.model_info import print_model_info
"""

import sys
import os
import time

THIS_FILE  = os.path.abspath(__file__)
MODELS_DIR = os.path.dirname(THIS_FILE)
ROOT       = os.path.dirname(MODELS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from models.cin_v2 import CINV2


def count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_size_mb(model):
    total_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters()
    )
    return total_bytes / (1024 ** 2)


def estimate_flops(model, input_size=(1, 3, 320, 320)):
    """
    Manual FLOPs estimate using forward hooks on Conv2d and Linear.
    thop miscounts because it cannot trace F.unfold / cosine_similarity.

    Formula per Conv2d:
        MACs = (Cin / groups) * kH * kW * Cout * outH * outW
    FLOPs = MACs * 2  (multiply + accumulate)
    """
    total_macs = 0

    def hook_fn(module, inp, out):
        nonlocal total_macs
        if isinstance(module, torch.nn.Conv2d):
            _, Cin, _, _        = inp[0].shape
            _, Cout, outH, outW = out.shape
            kH, kW  = module.kernel_size
            groups  = module.groups
            macs    = (Cin // groups) * kH * kW * Cout * outH * outW
            total_macs += macs
        elif isinstance(module, torch.nn.Linear):
            total_macs += module.in_features * module.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    x = torch.randn(*input_size)
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    return total_macs * 2   # MACs → FLOPs


def stage_breakdown(model):
    stages = {
        "backbone"   : model.backbone,
        "extractor"  : model.extractor,
        "interaction": model.interaction,
        "pos_bias"   : model.pos_bias,
        "context"    : model.context,
        "pyramid"    : model.pyramid,
        "head"       : model.head,
    }
    rows = []
    for name, module in stages.items():
        p = sum(m.numel() for m in module.parameters())
        rows.append((name, p))
    return rows


def print_model_info(num_classes=10, input_size=(1, 3, 320, 320)):
    model = CINV2(num_classes=num_classes).eval()
    x     = torch.randn(*input_size)

    total, trainable = count_params(model)
    size_mb          = model_size_mb(model)
    flops            = estimate_flops(model, input_size)

    print("=" * 50)
    print("  CIN-V2 Model Info")
    print("=" * 50)
    print(f"  Input shape    : {list(input_size)}")
    print(f"  Num classes    : {num_classes}")
    print(f"  Total params   : {total:>10,}")
    print(f"  Trainable      : {trainable:>10,}")
    print(f"  Model size     : {size_mb:.4f} MB")
    print(f"  FLOPs (est)    : {flops / 1e6:.2f} MFLOPs")

    # Per-stage breakdown
    print()
    print(f"  {'Stage':<14} {'Params':>10}")
    print(f"  {'-'*14} {'-'*10}")
    rows = stage_breakdown(model)
    for name, p in rows:
        print(f"  {name:<14} {p:>10,}")
    print(f"  {'TOTAL':<14} {total:>10,}")
    print("=" * 50)

    # CPU latency benchmark
    with torch.no_grad():
        for _ in range(5):
            model(x)
    times = []
    with torch.no_grad():
        for _ in range(30):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)

    avg = sum(times) / len(times)
    fps = 1000 / avg
    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5
    print(f"  CPU latency    : {avg:.2f} ms  (std {std:.2f} ms)")
    print(f"  CPU FPS        : {fps:.1f}")
    print("=" * 50)


if __name__ == "__main__":
    print_model_info()