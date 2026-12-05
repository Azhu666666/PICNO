"""
Single-trial (B=1) pure-CPU and optional CUDA latency benchmark for PICNO (Table 6).

Reproduces single-trial real-time latency across PICNO branches (B2, B3, B4) and unified
profiles (PICNO-3 Unified, PICNO-4 Offline) on 4-second (T=1000, 250 Hz) EEG trials, as well
as cross-hardware invariance across 62-ch, 22-ch, 13-ch, and 3-ch montages.

Usage:
    python scripts/benchmark_latency.py
    python scripts/benchmark_latency.py --iters 50 --include-cuda
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from picno import (
    PICNOB2ComplexStiefelNet,
    PICNOB3DualFieldEnvNet,
    PICNOB4ClosedLieSSMNet,
    get_standard_1005_sphere_coords,
)

OPENBMI_62 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10",
    "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10", "FC3",
    "FC4", "C5", "C1", "C2", "C6", "CP3", "CPz", "CP4", "P1", "P2", "POz",
    "FT9", "FTT9h", "TTP7h", "TP7", "TPP9h", "FT10", "FTT10h", "TPP8h", "TP8",
    "TPP10h", "F9", "F10", "AF7", "AF3", "AF4", "AF8", "PO3", "PO4",
]
BCI2A_22 = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
BNCI15_13 = ["FC3", "FCz", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CPz", "CP4"]
SPARSE_3 = ["C3", "Cz", "C4"]


@torch.no_grad()
def _time_fn(fn, warmup: int, iters: int, use_cuda: bool) -> float:
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def benchmark_device(device: torch.device, warmup: int, iters: int, n_samples: int) -> dict:
    use_cuda = device.type == "cuda"
    b2 = PICNOB2ComplexStiefelNet(n_classes=4).to(device).eval()
    b3 = PICNOB3DualFieldEnvNet(n_classes=4).to(device).eval()
    b4 = PICNOB4ClosedLieSSMNet(n_classes=4).to(device).eval()

    coords22 = get_standard_1005_sphere_coords(BCI2A_22).to(device)
    x_raw = torch.randn(1, 22, n_samples, device=device)
    x_ea = torch.randn(1, 22, n_samples, device=device)
    h_raw = torch.eye(24, dtype=torch.complex64, device=device).view(1, 1, 1, 24, 24).repeat(1, 8, 4, 1, 1)
    h_rest = h_raw.clone()

    t_b2 = _time_fn(lambda: b2(h_raw, h_rest), warmup, iters, use_cuda)
    t_b3 = _time_fn(lambda: b3(x_raw, x_ea, coords22), warmup, iters, use_cuda)
    t_b4 = _time_fn(lambda: b4(x_raw, x_ea, coords22), warmup, iters, use_cuda)

    params = {
        "B2": sum(p.numel() for p in b2.parameters()),
        "B3": sum(p.numel() for p in b3.parameters()),
        "B4": sum(p.numel() for p in b4.parameters()),
    }
    timings = {
        "B2": t_b2,
        "B3": t_b3,
        "B4": t_b4,
        "PICNO-3": t_b3 + t_b4,
        "PICNO-4": t_b2 + t_b3 + t_b4,
    }

    montage_ms = {}
    for label, chs in [("62-ch", OPENBMI_62), ("22-ch", BCI2A_22), ("13-ch", BNCI15_13), ("3-ch", SPARSE_3)]:
        coords = get_standard_1005_sphere_coords(chs).to(device)
        xr = torch.randn(1, len(chs), n_samples, device=device)
        xe = torch.randn(1, len(chs), n_samples, device=device)
        montage_ms[label] = _time_fn(lambda: (b3(xr, xe, coords), b4(xr, xe, coords)), max(3, warmup // 2), max(10, iters // 2), use_cuda)

    return {"params": params, "timings": timings, "montage_ms": montage_ms}


def main() -> None:
    parser = argparse.ArgumentParser(description="PICNO single-trial (B=1) latency benchmark.")
    parser.add_argument("--warmup", type=int, default=8, help="Number of warm-up iterations.")
    parser.add_argument("--iters", type=int, default=30, help="Number of timed iterations.")
    parser.add_argument("--samples", type=int, default=1000, help="Time samples per trial (1000 = 4s @ 250 Hz).")
    parser.add_argument("--include-cuda", action="store_true", help="Also benchmark CUDA if available.")
    args = parser.parse_args()

    print(f"=== PICNO Single-Trial (B=1, T={args.samples} @ 250 Hz) Latency Benchmark ===")
    cpu_res = benchmark_device(torch.device("cpu"), args.warmup, args.iters, args.samples)
    cuda_res = None
    if args.include_cuda and torch.cuda.is_available():
        cuda_res = benchmark_device(torch.device("cuda"), args.warmup, args.iters, args.samples)

    p = cpu_res["params"]
    tc = cpu_res["timings"]
    tg = cuda_res["timings"] if cuda_res is not None else None

    print("\n| Branch / Profile | Neural Params | Pure CPU (ms) |" + (" CUDA (ms) |" if tg else ""))
    print("| :--- | ---: | ---: |" + (" ---: |" if tg else ""))
    rows = [
        ("Branch B2 (Complex Stiefel)", p["B2"], "B2"),
        ("Branch B3 (Dual-Field Env./MRCP)", p["B3"], "B3"),
        ("Branch B4 (Closed Lie-SSM)", p["B4"], "B4"),
        ("PICNO-3 Unified [B1, B3, B4]", p["B3"] + p["B4"], "PICNO-3"),
        ("PICNO-4 Offline [B1, B2, B3, B4]", p["B2"] + p["B3"] + p["B4"], "PICNO-4"),
    ]
    for name, n_p, key in rows:
        line = f"| {name} | {n_p:,} | {tc[key]:.2f} |"
        if tg is not None:
            line += f" {tg[key]:.2f} |"
        print(line)

    margin = 200.0 / max(tc["PICNO-3"], 1e-6)
    print(f"\nClinical closed-loop budget (200 ms): PICNO-3 Pure-CPU = {tc['PICNO-3']:.2f} ms ({margin:.2f}x real-time margin)")

    print("\nCross-hardware fixed-weight latency (PICNO-3, Pure CPU):")
    for label, ms in cpu_res["montage_ms"].items():
        print(f"  - {label:6s}: {ms:.2f} ms / trial")


if __name__ == "__main__":
    main()
