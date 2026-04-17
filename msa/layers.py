"""Transformer block and tiny language-model wrapper built on MemorySparseAttention."""

from __future__ import annotations

import torch
import torch.nn as nn

from msa.attention import MSAConfig, MemorySparseAttention


class MSABlock(nn.Module):
    def __init__(self, config: MSAConfig, ffn_mult: int = 4):
        super().__init__()
        d = config.d_model
        self.ln1 = nn.LayerNorm(d)
        self.attn = MemorySparseAttention(config)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d),
            nn.GELU(),
            nn.Linear(ffn_mult * d, d),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MSATransformer(nn.Module):
    """Minimal encoder-style transformer using MSA blocks.

    Suitable for the included benchmarks (selective-copy, needle-in-haystack)
    and serves as a reference integration point for downstream work.
    """

    def __init__(self, vocab_size: int, max_len: int, n_layers: int = 4,
                 config: MSAConfig | None = None):
        super().__init__()
        cfg = config or MSAConfig()
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(max_len, cfg.d_model)
        self.blocks = nn.ModuleList([MSABlock(cfg) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.max_len = max_len

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, n = idx.shape
        pos = torch.arange(n, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)
