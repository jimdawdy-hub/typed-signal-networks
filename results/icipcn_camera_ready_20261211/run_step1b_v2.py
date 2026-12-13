import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.flop_counter import FlopCounterMode

from ai_unity.complex_capsules import (
    BaselineCNN,
    ComplexCapsuleNetB,
    RealCapsuleNetControlV2,
    ResidualCNNBaseline,
    VisionTransformerBaseline,
)

MODELS = {
    "ResidualCNNBaseline": ResidualCNNBaseline,
    "BaselineCNN": BaselineCNN,
    "VisionTransformerBaseline": VisionTransformerBaseline,
    "ComplexCapsuleB": ComplexCapsuleNetB,
    "RealCapsuleControlV2": RealCapsuleNetControlV2,
}


def analytical_macs_per_img(model_key: str) -> int:
    # Exact analytical real-equivalent MACs for a single 28x28 image
    if model_key == "ResidualCNNBaseline":
        # stem: 1->64 k=3 @ 28x28
        m = 28 * 28 * 64 * 1 * 9
        # 2 blocks (64->64, k=3 @ 28x28): 4 convs
        m += 4 * (28 * 28 * 64 * 64 * 9)
        # block 3: (64->128 k=3 s=2 @ 14x14) + (128->128 k=3 @ 14x14) + skip (64->128 k=1 s=2 @ 14x14)
        m += (14 * 14 * 128 * 64 * 9) + (14 * 14 * 128 * 128 * 9) + (14 * 14 * 128 * 64 * 1)
        # block 4: 2 convs (128->128 k=3 @ 14x14)
        m += 2 * (14 * 14 * 128 * 128 * 9)
        # block 5: (128->192 k=3 s=2 @ 7x7) + (192->192 k=3 @ 7x7) + skip (128->192 k=1 s=2 @ 7x7)
        m += (7 * 7 * 192 * 128 * 9) + (7 * 7 * 192 * 192 * 9) + (7 * 7 * 192 * 128 * 1)
        # block 6: 2 convs (192->192 k=3 @ 7x7)
        m += 2 * (7 * 7 * 192 * 192 * 9)
        # head: 192 -> 10
        m += 192 * 10
        return m
    if model_key == "BaselineCNN":
        # Conv(1->64 k=3 @ 28x28) + Conv(64->128 k=3 @ 28x28) + Conv(128->128 k=3 @ 14x14)
        m = (28 * 28 * 64 * 1 * 9) + (28 * 28 * 128 * 64 * 9) + (14 * 14 * 128 * 128 * 9)
        # MLP: 6272->382->382->10
        m += (6272 * 382) + (382 * 382) + (382 * 10)
        return m
    if model_key == "VisionTransformerBaseline":
        # patch_embed: 1->192 k=4 s=4 @ 7x7 (49 patches), L=50 tokens
        m = 7 * 7 * 192 * 1 * 16
        L, d, d_ff = 50, 192, 384
        # 9 layers: 4*L*d^2 (QKV+O) + 2*L^2*d (attn matmuls) + 2*L*d*d_ff (FFN)
        per_layer = (4 * L * d * d) + (2 * L * L * d) + (2 * L * d * d_ff)
        m += 9 * per_layer
        # head: 192->399->10
        m += (192 * 399) + (399 * 10)
        return m
    if model_key == "ComplexCapsuleB":
        # conv1: 1->256 k=9 @ 20x20
        m = 20 * 20 * 256 * 1 * 81
        # mag + phase convs: 2 * (256->64 k=9 s=5 @ 3x3)
        m += 2 * (3 * 3 * 64 * 256 * 81)
        # complex einsum (4 real MACs per complex mult): 4 * (10 * 72 * 8 * 8)
        m += 4 * (10 * 72 * 8 * 8)
        # 3 routing iters: weighted sum (2 real mults per c*u_hat) + agreement (2 real mults)
        m += 3 * (4 * 10 * 72 * 8)
        return m
    if model_key == "RealCapsuleControlV2":
        # conv1: 1->256 k=9 @ 20x20
        m = 20 * 20 * 256 * 1 * 81
        # single wide conv: 256->128 k=9 s=5 @ 3x3
        m += 3 * 3 * 128 * 256 * 81
        # real einsum: 10 * 72 * 8 * 16
        m += 10 * 72 * 8 * 16
        # 3 routing iters: weighted sum + agreement
        m += 3 * (2 * 10 * 72 * 8)
        return m
    raise ValueError(model_key)


def get_rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def get_hwm_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def measure_single(model_key: str):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = MODELS[model_key]().eval()
    params = sum(p.numel() for p in model.parameters())
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    x1 = torch.randn(1, 1, 28, 28)
    x256 = torch.randn(256, 1, 28, 28)

    with torch.inference_mode():
        with FlopCounterMode(display=False) as fc:
            _ = model(x1)
        fc_flops = int(fc.get_total_flops())

    # Warmup & timed B=256
    with torch.inference_mode():
        for _ in range(5):
            _ = model(x256)
        b256_times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = model(x256)
            t1 = time.perf_counter()
            b256_times.append((t1 - t0) * 1000.0)

        for _ in range(10):
            _ = model(x1)
        b1_times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(x1)
            t1 = time.perf_counter()
            b1_times.append((t1 - t0) * 1000.0)

    # Profile peak CPU memory allocation in PyTorch for B=256
    with torch.inference_mode():
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            _ = model(x256)
    peak_alloc_mb = sum(max(0, e.self_cpu_memory_usage) for e in prof.key_averages()) / (1024 ** 2)
    # Also check peak live tensor memory via sum of top self_cpu_memory_usage vs total RSS
    rss_after = get_rss_mb()
    hwm_after = get_hwm_mb()
    macs = analytical_macs_per_img(model_key)

    return {
        "model": model_key,
        "params": int(params),
        "param_mb_fp32": float(param_mb),
        "analytical_macs_per_img": int(macs),
        "analytical_flops_per_img": int(2 * macs),
        "torch_flop_counter_flops_per_img": fc_flops,
        "b256_ms_mean": float(np.mean(b256_times)),
        "b256_ms_std": float(np.std(b256_times, ddof=1)),
        "b256_ms_per_img": float(np.mean(b256_times) / 256.0),
        "b1_ms_mean": float(np.mean(b1_times)),
        "b1_ms_std": float(np.std(b1_times, ddof=1)),
        "profiler_cpu_alloc_b256_mb": float(peak_alloc_mb),
        "process_rss_mb": float(rss_after),
        "process_hwm_mb": float(hwm_after),
    }


def main():
    if len(sys.argv) == 2 and sys.argv[1] in MODELS:
        print(json.dumps(measure_single(sys.argv[1])))
        return

    cpu_model = platform.processor()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if "model name" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    results = {}
    for key in MODELS:
        out = subprocess.check_output([sys.executable, __file__, key], text=True)
        results[key] = json.loads(out.strip().splitlines()[-1])

    payload = {
        "environment": {
            "cpu": cpu_model,
            "torch_version": torch.__version__,
            "num_threads": 4,
            "dtype": "float32",
            "input_shape_b256": [256, 1, 28, 28],
            "input_shape_b1": [1, 1, 28, 28],
        },
        "models": results,
    }
    out_path = Path("results/icipcn_camera_ready_20261211/efficiency_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Model | Params | MACs/img | B256 (ms) | ms/img | B1 (ms) | ProfAlloc B256 (MB) | HWM (MB)")
    for k, r in results.items():
        m = r["analytical_macs_per_img"] / 1e6
        b256 = "%.1f+-%.1f" % (r["b256_ms_mean"], r["b256_ms_std"])
        b1 = "%.2f+-%.2f" % (r["b1_ms_mean"], r["b1_ms_std"])
        print("%-25s | %9d | %6.2fM | %-12s | %6.3f | %-11s | %7.1f | %6.1f" % (
            k, r["params"], m, b256, r["b256_ms_per_img"], b1, r["profiler_cpu_alloc_b256_mb"], r["process_hwm_mb"]
        ))

if __name__ == "__main__":
    main()
