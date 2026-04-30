"""Tests for the return_weights inspection path on MemorySparseAttention."""

import torch

from msa.attention import MemorySparseAttention, MSAConfig, MSAWeights


def test_return_weights_shapes_align_with_input():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=6, local_window=8)
    attn = MemorySparseAttention(cfg).eval()
    b, n = 2, 24
    x = torch.randn(b, n, cfg.d_model)
    out, w = attn(x, return_weights=True)

    assert isinstance(w, MSAWeights)
    assert out.shape == (b, n, cfg.d_model)
    assert w.local.shape == (b, cfg.n_heads, n, n)
    assert w.memory.shape == (b, cfg.n_heads, n, cfg.num_memory_slots)
    assert w.gate is not None and w.gate.shape == (b, n, 1)


def test_local_weights_are_softmax_rows():
    cfg = MSAConfig(d_model=32, n_heads=2, num_memory_slots=4, local_window=8,
                    dropout=0.0)
    attn = MemorySparseAttention(cfg).eval()
    x = torch.randn(1, 16, cfg.d_model)
    _, w = attn(x, return_weights=True)
    # Each query row should sum to ~1 across the key axis (softmax output).
    row_sums = w.local.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_local_weights_are_banded():
    cfg = MSAConfig(d_model=16, n_heads=2, num_memory_slots=2, local_window=4,
                    dropout=0.0)
    attn = MemorySparseAttention(cfg).eval()
    n = 16
    x = torch.randn(1, n, cfg.d_model)
    _, w = attn(x, return_weights=True)
    # Tokens far outside the chunked window (more than 2W apart) must be zero.
    far_mask = (torch.arange(n)[:, None] - torch.arange(n)[None, :]).abs() > 2 * cfg.local_window
    assert torch.all(w.local[..., far_mask] == 0)


def test_memory_weights_are_softmax_rows():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=10, local_window=8,
                    dropout=0.0)
    attn = MemorySparseAttention(cfg).eval()
    x = torch.randn(1, 12, cfg.d_model)
    _, w = attn(x, return_weights=True)
    row_sums = w.memory.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_inspection_does_not_refresh_memory():
    """return_weights=True should be side-effect free even in train mode."""
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8)
    attn = MemorySparseAttention(cfg).train()
    mem_before = attn.memory.clone()
    x = torch.randn(2, 32, cfg.d_model)
    _ = attn(x, return_weights=True)
    assert torch.equal(attn.memory, mem_before)


def test_default_forward_unchanged():
    """Without return_weights the API still returns a single tensor."""
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8)
    attn = MemorySparseAttention(cfg).eval()
    out = attn(torch.randn(1, 16, cfg.d_model), update_memory=False)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 16, cfg.d_model)


def test_inspection_matches_default_forward():
    """When inspection is requested, the output must match the regular path."""
    torch.manual_seed(0)
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=6, local_window=8,
                    dropout=0.0)
    attn = MemorySparseAttention(cfg).eval()
    x = torch.randn(1, 24, cfg.d_model)
    out_plain = attn(x, update_memory=False)
    out_insp, _ = attn(x, return_weights=True)
    assert torch.allclose(out_plain, out_insp, atol=1e-6)
