"""
tests/test_benchmark.py
Run from AIVE_DEMO root:
    uv run python tests/test_benchmark.py
"""

import torch
import sys
import os

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.benchmark import Benchmark


def test_benchmark_returns_keys():
    bench   = Benchmark()
    results = bench.run(verbose=False)
    expected_keys = {'params', 'model_size_mb', 'avg_ms',
                     'std_ms', 'fps', 'warmup_runs', 'num_runs'}
    assert expected_keys.issubset(results.keys()), \
        f"Missing keys: {expected_keys - results.keys()}"
    print(f"  result keys      : {sorted(results.keys())}  OK")


def test_benchmark_params_correct():
    bench   = Benchmark()
    results = bench.run(verbose=False)
    assert results['params'] == 114_193, \
        f"Expected 114193, got {results['params']}"
    print(f"  params           : {results['params']:,}  OK")


def test_benchmark_latency_positive():
    bench   = Benchmark()
    results = bench.run(verbose=False)
    assert results['avg_ms'] > 0
    assert results['std_ms'] >= 0
    assert results['fps']    > 0
    print(f"  latency          : {results['avg_ms']:.2f} ms "
          f"± {results['std_ms']:.2f} ms  "
          f"({results['fps']:.1f} FPS)  OK")


def test_benchmark_model_size():
    bench   = Benchmark()
    results = bench.run(verbose=False)
    # Should be around 0.44 MB
    assert 0.1 < results['model_size_mb'] < 5.0, \
        f"Unexpected model size: {results['model_size_mb']} MB"
    print(f"  model size       : {results['model_size_mb']:.3f} MB  OK")


def test_benchmark_runs_count():
    bench   = Benchmark()
    results = bench.run(verbose=False)
    assert results['num_runs']    == bench.cfg.benchmark.num_runs
    assert results['warmup_runs'] == bench.cfg.benchmark.warmup_runs
    print(f"  run counts       : warmup={results['warmup_runs']} "
          f"timed={results['num_runs']}  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — engine/benchmark.py")
    print("=" * 50)

    tests = [
        ("result keys",       test_benchmark_returns_keys),
        ("params correct",    test_benchmark_params_correct),
        ("latency positive",  test_benchmark_latency_positive),
        ("model size",        test_benchmark_model_size),
        ("run counts",        test_benchmark_runs_count),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name:<22} FAILED — {e}")

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  benchmark ✅")
    else:
        print("  benchmark ❌ — fix before moving to scripts/")
