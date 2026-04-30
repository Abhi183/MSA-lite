"""Shared helpers for the visualization dashboard.

Kept torch-only on the inside; conversion to numpy happens at the boundary
because Streamlit / Altair want pandas / numpy.
"""

from __future__ import annotations

import numpy as np
import torch

from msa.attention import MSAConfig, MemorySparseAttention


def build_attention(cfg: MSAConfig, seed: int = 0) -> MemorySparseAttention:
    torch.manual_seed(seed)
    return MemorySparseAttention(cfg).eval()


def random_input(batch: int, seq_len: int, d_model: int, seed: int = 0
                 ) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, seq_len, d_model, generator=g)


def head_average(weights: torch.Tensor) -> np.ndarray:
    """(B, H, ...) -> (...) numpy array averaged over batch + heads."""
    return weights.mean(dim=(0, 1)).detach().cpu().numpy()


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()
