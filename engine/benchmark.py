"""
engine/benchmark.py
====================
CPU latency and throughput benchmark for CIN-V2.

Measures:
  - Average inference time (ms)
  - FPS
  - Model size (MB)
  - Parameter count

Designed to run on the deployment target (Pentium A1018)
to get ground-truth latency numbers for the FYP.

Usage:
    from engine.benchmark import Benchmark
    bench = Benchmark(cfg)
    results = bench.run()
"""

import os
import time
import torch
from models.cin_v2         import CINV2
from configs.config_loader import load_config


class Benchmark:

    def __init__(self, cfg=None, cfg_path=None):
        if cfg is None:
            cfg = load_config(cfg_path)
        self.cfg = cfg

        # Always benchmark on CPU — that's the deployment target
        self.device = torch.device('cpu')

        self.model = CINV2(
            num_classes=self.cfg.model.num_classes,
            channels=self.cfg.model.channels
        ).to(self.device).eval()

    def load_checkpoint(self, ckpt_path):
        """Optional — load trained weights before benchmarking."""
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path} — using random weights")
            return
        state = torch.load(ckpt_path, map_location='cpu')
        self.model.load_state_dict(state['model'])
        print(f"Loaded: {ckpt_path}")

    def run(self, verbose=True):
        """
        Run latency benchmark.

        Returns:
            dict with keys:
                params, model_size_mb,
                avg_ms, std_ms, fps,
                warmup_runs, num_runs
        """
        cfg         = self.cfg
        input_shape = cfg.benchmark.input_size   # [1, 3, 320, 320]
        warmup_runs = cfg.benchmark.warmup_runs
        num_runs    = cfg.benchmark.num_runs

        dummy = torch.rand(input_shape)

        # Warmup — let CPU caches settle
        if verbose:
            print(f"Warming up ({warmup_runs} runs)...")
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = self.model(dummy)

        # Timed runs
        if verbose:
            print(f"Benchmarking ({num_runs} runs)...")
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                t0 = time.perf_counter()
                _  = self.model(dummy)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)   # ms

        times_t = torch.tensor(times)
        avg_ms  = times_t.mean().item()
        std_ms  = times_t.std().item()
        fps     = 1000.0 / avg_ms

        # Model stats
        params        = sum(p.numel() for p in self.model.parameters())
        param_bytes   = sum(p.numel() * p.element_size()
                            for p in self.model.parameters())
        model_size_mb = param_bytes / (1024 ** 2)

        results = {
            'params'        : params,
            'model_size_mb' : round(model_size_mb, 3),
            'avg_ms'        : round(avg_ms, 3),
            'std_ms'        : round(std_ms, 3),
            'fps'           : round(fps, 1),
            'warmup_runs'   : warmup_runs,
            'num_runs'      : num_runs,
        }

        if verbose:
            print()
            print("=" * 40)
            print("CIN-V2 Benchmark Results")
            print("=" * 40)
            print(f"  Params        : {params:,}")
            print(f"  Model size    : {model_size_mb:.2f} MB")
            print(f"  Avg latency   : {avg_ms:.2f} ms")
            print(f"  Std           : {std_ms:.2f} ms")
            print(f"  FPS           : {fps:.1f}")
            print(f"  Device        : {self.device}")
            print(f"  Input shape   : {input_shape}")
            print("=" * 40)

            # Pentium estimate (10-15x slower, no AVX2)
            est_low  = avg_ms * 10
            est_high = avg_ms * 15
            print(f"\nPentium A1018 estimate (no AVX2, 10-15x):")
            print(f"  {est_low:.0f} – {est_high:.0f} ms  "
                  f"({'PASS ✅' if est_high < 150 else 'BORDERLINE ⚠️'}  < 150ms target)")

        return results
