"""Benchmark MSA vs full self-attention on memory and runtime."""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

from msa.attention import MemorySparseAttention, MSAConfig


class FullAttention(nn.Module):
    """Baseline: vanilla multi-head self-attention with O(N^2) compute."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(x, x, x, need_weights=False)
        return out


def run_once(mod: nn.Module, x: torch.Tensor, iters: int = 5) -> float:
    # Warmup
    for _ in range(2):
        _ = mod(x)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = mod(x)
    return (time.perf_counter() - t0) / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--memory", type=int, default=32)
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[256, 512, 1024, 2048, 4096])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg = MSAConfig(d_model=args.d_model, n_heads=args.heads,
                    num_memory_slots=args.memory, local_window=args.window)
    msa = MemorySparseAttention(cfg).to(device).eval()
    full = FullAttention(args.d_model, args.heads).to(device).eval()

    print(f"{'seq_len':>8}  {'full (ms)':>10}  {'msa (ms)':>10}  {'speedup':>8}")
    with torch.no_grad():
        for n in args.lengths:
            x = torch.randn(1, n, args.d_model, device=device)
            try:
                t_full = run_once(full, x) * 1000
                full_str = f"{t_full:10.2f}"
            except torch.cuda.OutOfMemoryError:
                t_full = float("inf")
                full_str = f"{'OOM':>10}"
            t_msa = run_once(msa, x) * 1000
            speedup = (t_full / t_msa) if t_full != float("inf") else float("inf")
            print(f"{n:>8}  {full_str}  {t_msa:10.2f}  {speedup:7.2f}x")


if __name__ == "__main__":
    main()
