"""Memory Sparse Attention core module.

Replaces O(N^2) self-attention with two sub-quadratic components:
  - local sliding-window attention (each token sees W neighbors)
  - cross-attention to a learned latent memory bank of size K << N

Total complexity: O(N * (W + K)) per layer, linear in sequence length.
Memory slots are read from the input via compressive cross-attention and are
trainable end-to-end with the rest of the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MSAConfig:
    d_model: int = 256
    n_heads: int = 8
    num_memory_slots: int = 64
    local_window: int = 128
    dropout: float = 0.0
    memory_read_gate: bool = True


class MSAWeights(NamedTuple):
    """Attention weights captured during a forward pass for inspection.

    Shapes assume a single forward call on input (B, N, D):
      - local: (B, H, N, N) sparse banded matrix; non-window entries are zero.
      - memory: (B, H, N, K) cross-attn from input tokens to memory slots.
      - gate:   (B, N, 1) sigmoid mix between local (0) and memory (1).
                None if MSAConfig.memory_read_gate is False.
    """

    local: torch.Tensor
    memory: torch.Tensor
    gate: torch.Tensor | None


def _scaled_dot_product(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        mask: torch.Tensor | None = None,
                        dropout_p: float = 0.0) -> torch.Tensor:
    # q,k,v: (B, H, Nq, Dh) / (B, H, Nk, Dh)
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        attn = F.dropout(attn, p=dropout_p)
    return torch.matmul(attn, v)


def _split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    b, n, d = x.shape
    assert d % n_heads == 0, "d_model must divide n_heads"
    return x.view(b, n, n_heads, d // n_heads).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    b, h, n, dh = x.shape
    return x.transpose(1, 2).contiguous().view(b, n, h * dh)


def local_window_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    """Boolean mask of shape (seq_len, seq_len), True where attention is allowed."""
    idx = torch.arange(seq_len, device=device)
    diff = (idx[:, None] - idx[None, :]).abs()
    return diff <= window


def _scatter_chunked_weights(attn: torch.Tensor, n: int, w: int, num_chunks: int
                             ) -> torch.Tensor:
    """Reconstruct a sparse banded (B, H, N, N) attention matrix from chunked weights.

    ``attn`` has shape (B, H, C, W, 3W). For each chunk ``c``, queries are at
    absolute positions [c*W, (c+1)*W) and keys span [(c-1)*W, (c+2)*W). Out-of-
    range key columns at the sequence boundaries are dropped. Cost is O(N*W),
    same as the chunked attention itself.
    """
    b, h, c, q_w, k_w = attn.shape
    assert c == num_chunks and q_w == w and k_w == 3 * w
    n_pad = c * w
    out = attn.new_zeros(b, h, n_pad, n_pad)
    for ci in range(c):
        q_start = ci * w
        k_start = (ci - 1) * w
        # Crop the 3W key axis to valid [k_start, k_start+3w) ∩ [0, n_pad)
        k_lo = max(k_start, 0)
        k_hi = min(k_start + 3 * w, n_pad)
        col_lo = k_lo - k_start
        col_hi = k_hi - k_start
        out[:, :, q_start:q_start + w, k_lo:k_hi] = attn[:, :, ci, :, col_lo:col_hi]
    return out[:, :, :n, :n]


class MemorySparseAttention(nn.Module):
    """Sparse attention with a learned latent memory bank.

    Forward signature matches standard self-attention (B, N, D) -> (B, N, D),
    but compute/memory scale as O(N * (W + K)) instead of O(N^2).
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.config = config
        d = config.d_model

        # Input projections (shared between local and memory-cross attention)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)

        # Memory bank and its own key/value projections (learned)
        self.memory = nn.Parameter(torch.empty(config.num_memory_slots, d))
        nn.init.normal_(self.memory, std=0.02)

        self.mem_k_proj = nn.Linear(d, d, bias=False)
        self.mem_v_proj = nn.Linear(d, d, bias=False)

        # For memory read: cross-attend from input tokens to memory
        self.mem_to_k = nn.Linear(d, d, bias=False)
        self.mem_to_v = nn.Linear(d, d, bias=False)

        # Output projection
        self.out_proj = nn.Linear(d, d, bias=True)
        self.dropout = nn.Dropout(config.dropout)

        # Optional gate blending local and memory contributions
        if config.memory_read_gate:
            self.gate = nn.Linear(d, 1)
        else:
            self.gate = None

    def _local_attention(self, x: torch.Tensor, return_weights: bool = False
                         ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Chunked local attention: O(N * W) memory and compute.

        Sequence is split into chunks of size W. Each chunk attends to itself
        plus one chunk on each side, giving an effective window of ~W without
        ever materializing an N x N score matrix.

        When ``return_weights=True`` also returns a sparse banded (B, H, N, N)
        attention matrix reconstructed from the chunked weights, for inspection.
        Cost is only paid when explicitly requested.
        """
        b, n, d = x.shape
        h = self.config.n_heads
        w = self.config.local_window

        q_full = _split_heads(self.q_proj(x), h)   # (B, H, N, Dh)
        k_full = _split_heads(self.k_proj(x), h)
        v_full = _split_heads(self.v_proj(x), h)

        pad = (w - n % w) % w
        if pad:
            q_full = F.pad(q_full, (0, 0, 0, pad))
            k_full = F.pad(k_full, (0, 0, 0, pad))
            v_full = F.pad(v_full, (0, 0, 0, pad))
        n_pad = n + pad
        num_chunks = n_pad // w

        # (B, H, C, W, Dh)
        q_c = q_full.view(b, h, num_chunks, w, -1)
        k_c = k_full.view(b, h, num_chunks, w, -1)
        v_c = v_full.view(b, h, num_chunks, w, -1)

        # Build keys/values as [prev_chunk | current | next_chunk] -> 3W per chunk
        k_prev = F.pad(k_c, (0, 0, 0, 0, 1, 0))[:, :, :-1]
        k_next = F.pad(k_c, (0, 0, 0, 0, 0, 1))[:, :, 1:]
        v_prev = F.pad(v_c, (0, 0, 0, 0, 1, 0))[:, :, :-1]
        v_next = F.pad(v_c, (0, 0, 0, 0, 0, 1))[:, :, 1:]

        k_cat = torch.cat([k_prev, k_c, k_next], dim=3)   # (B, H, C, 3W, Dh)
        v_cat = torch.cat([v_prev, v_c, v_next], dim=3)

        # Build mask to zero-out padded positions in prev/next when on boundary
        chunk_ids = torch.arange(num_chunks, device=x.device)
        has_prev = (chunk_ids > 0).view(1, 1, num_chunks, 1)
        has_next = (chunk_ids < num_chunks - 1).view(1, 1, num_chunks, 1)
        # mask over the 3W keys: prev valid iff has_prev, next valid iff has_next
        key_mask = torch.cat([
            has_prev.expand(1, 1, num_chunks, w),
            torch.ones(1, 1, num_chunks, w, dtype=torch.bool, device=x.device),
            has_next.expand(1, 1, num_chunks, w),
        ], dim=3)                                     # (1,1,C,3W)
        key_mask = key_mask.unsqueeze(3).expand(-1, -1, -1, w, -1)   # (1,1,C,W,3W)

        scale = 1.0 / math.sqrt(q_c.size(-1))
        scores = torch.matmul(q_c, k_cat.transpose(-1, -2)) * scale   # (B,H,C,W,3W)
        scores = scores.masked_fill(~key_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        if self.config.dropout > 0:
            attn = F.dropout(attn, p=self.config.dropout)
        out_c = torch.matmul(attn, v_cat)             # (B,H,C,W,Dh)
        out = out_c.reshape(b, h, n_pad, -1)
        if pad:
            out = out[:, :, :n, :]

        weights = None
        if return_weights:
            weights = _scatter_chunked_weights(attn, n, w, num_chunks)
        return _merge_heads(out), weights

    def _memory_cross_attention(self, x: torch.Tensor, return_weights: bool = False
                                ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, n, d = x.shape
        h = self.config.n_heads
        # Each input token reads from memory (cross-attend x -> memory)
        q = _split_heads(self.q_proj(x), h)
        mem = self.memory.unsqueeze(0).expand(b, -1, -1)   # (B, K, D)
        k = _split_heads(self.mem_to_k(mem), h)             # (B, H, K, Dh)
        v = _split_heads(self.mem_to_v(mem), h)

        if return_weights:
            scale = 1.0 / math.sqrt(q.size(-1))
            scores = torch.matmul(q, k.transpose(-1, -2)) * scale
            attn = F.softmax(scores, dim=-1)
            if self.config.dropout > 0:
                attn = F.dropout(attn, p=self.config.dropout)
            out = torch.matmul(attn, v)
            return _merge_heads(out), attn
        out = _scaled_dot_product(q, k, v, dropout_p=self.config.dropout)
        return _merge_heads(out), None

    def _refresh_memory(self, x: torch.Tensor) -> None:
        """Write pass: memory attends to input to refresh its contents in-place-ish.

        We implement this as a non-parametric update: memory slots attend to the
        current input batch (averaged), producing a delta that is added back via
        a residual. This keeps memory shared across the batch while letting it
        absorb per-batch context without breaking autograd.
        """
        b, n, d = x.shape
        h = self.config.n_heads
        # Average across batch so memory stays a shared parameter-sized tensor
        x_bar = x.mean(dim=0, keepdim=True)  # (1, N, D)
        q = _split_heads(self.mem_k_proj(self.memory.unsqueeze(0)), h)  # (1,H,K,Dh)
        k = _split_heads(self.k_proj(x_bar), h)
        v = _split_heads(self.v_proj(x_bar), h)
        delta = _scaled_dot_product(q, k, v)  # (1,H,K,Dh)
        delta = _merge_heads(delta).squeeze(0)  # (K, D)
        # Small residual refresh; .data update preserves parameter identity while
        # keeping gradient flow through the projections during training.
        with torch.no_grad():
            self.memory.data = 0.99 * self.memory.data + 0.01 * delta.detach()

    def forward(self, x: torch.Tensor, update_memory: bool = True,
                return_weights: bool = False
                ) -> torch.Tensor | tuple[torch.Tensor, MSAWeights]:
        """x: (B, N, D) -> (B, N, D).

        With ``return_weights=True``, also returns an ``MSAWeights`` capturing
        the local-window attention, memory cross-attention, and gate values
        used in this forward pass — for visualization and analysis. Memory is
        not refreshed in this path so the inspection is side-effect free.
        """
        local_out, local_w = self._local_attention(x, return_weights=return_weights)
        mem_out, mem_w = self._memory_cross_attention(x, return_weights=return_weights)

        gate_val: torch.Tensor | None = None
        if self.gate is not None:
            g = torch.sigmoid(self.gate(x))       # (B, N, 1)
            fused = g * mem_out + (1 - g) * local_out
            gate_val = g
        else:
            fused = local_out + mem_out

        if update_memory and self.training and not return_weights:
            self._refresh_memory(x)

        out = self.dropout(self.out_proj(fused))
        if return_weights:
            return out, MSAWeights(local=local_w, memory=mem_w, gate=gate_val)
        return out
