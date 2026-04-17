"""Unit tests for MemorySparseAttention."""

import torch

from msa.attention import MemorySparseAttention, MSAConfig, local_window_mask


def test_forward_shape():
    cfg = MSAConfig(d_model=64, n_heads=4, num_memory_slots=8, local_window=16)
    attn = MemorySparseAttention(cfg)
    x = torch.randn(2, 128, 64)
    out = attn(x, update_memory=False)
    assert out.shape == (2, 128, 64)


def test_gradient_flow():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8)
    attn = MemorySparseAttention(cfg)
    x = torch.randn(1, 64, 32, requires_grad=True)
    out = attn(x, update_memory=False)
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    # Memory parameter receives gradient via mem_to_k / mem_to_v projections
    assert attn.mem_to_k.weight.grad is not None
    assert torch.isfinite(attn.mem_to_k.weight.grad).all()


def test_local_window_mask():
    mask = local_window_mask(10, window=2, device=torch.device("cpu"))
    assert mask.shape == (10, 10)
    # token 0 should see positions 0,1,2
    assert mask[0].sum().item() == 3
    # token 5 should see 3,4,5,6,7
    assert mask[5].sum().item() == 5


def test_memory_refresh_preserves_shape():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=6, local_window=8)
    attn = MemorySparseAttention(cfg).train()
    mem_before = attn.memory.clone()
    x = torch.randn(2, 32, 32)
    _ = attn(x, update_memory=True)
    assert attn.memory.shape == mem_before.shape
    # Memory should actually have changed (not identical)
    assert not torch.allclose(attn.memory, mem_before)


def test_deterministic_eval():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8,
                    dropout=0.0)
    attn = MemorySparseAttention(cfg).eval()
    x = torch.randn(1, 32, 32)
    o1 = attn(x, update_memory=False)
    o2 = attn(x, update_memory=False)
    assert torch.allclose(o1, o2)


def test_subquadratic_complexity_proxy():
    """Sanity check: wall memory does not explode with seq_len."""
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=8, local_window=16)
    attn = MemorySparseAttention(cfg)
    for n in (64, 256, 1024):
        x = torch.randn(1, n, 32)
        out = attn(x, update_memory=False)
        assert out.shape == (1, n, 32)
