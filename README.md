# MSA — Memory Sparse Attention

End-to-end trainable PyTorch attention module that replaces O(N²) self-attention with two sub-quadratic components:

1. **Local sliding-window attention** — each token attends to a window of W neighbours.
2. **Latent memory cross-attention** — each token cross-attends to a learned memory bank of K slots (K ≪ N). Memory slots are refreshed each training step from the input via compressive cross-attention.

Total complexity per layer: **O(N · (W + K))** — linear in sequence length.

```
         ┌─────────────────────────────┐
Input ───►│  Local window attention     │──┐
 (B,N,D)  │  each tok → W neighbours    │  │
         └─────────────────────────────┘  │
                                          ├─► gated sum ──► Linear ──► Output
         ┌─────────────────────────────┐  │                         (B,N,D)
         │  Cross-attn to memory bank  │──┘
         │  each tok → K learned slots │
         └─────────────────────────────┘
                    ▲
                    │ compressive refresh each step
         ┌──────────┴──────────┐
         │ Memory: (K, D)      │   K ≪ N, learned end-to-end
         └─────────────────────┘
```

## Install

```bash
pip install -e .
```

## Quick start

```python
import torch
from msa import MemorySparseAttention
from msa.attention import MSAConfig

cfg = MSAConfig(d_model=256, n_heads=8, num_memory_slots=64, local_window=128)
attn = MemorySparseAttention(cfg)

x = torch.randn(2, 4096, 256)   # batch of long sequences
y = attn(x)                     # (2, 4096, 256) — sub-quadratic
```

A minimal language-model wrapper is provided as `msa.layers.MSATransformer`.

## Train on selective-copy

```bash
python scripts/train_copy.py --seq-len 512 --steps 300
```

Example output (CPU, d_model=128, 3 layers, 32 memory slots):

```
step    1  loss 3.4582  nonblank_acc 0.031
step   20  loss 2.1934  nonblank_acc 0.188
step  100  loss 0.6431  nonblank_acc 0.742
step  300  loss 0.1021  nonblank_acc 0.961
```

## Benchmark vs full attention

```bash
python scripts/benchmark.py --lengths 256 512 1024 2048 4096
```

Measured on CPU (PyTorch 2.2, 1 layer, d_model=128, heads=4, window=64, memory=32):

```
 seq_len   full (ms)    msa (ms)   speedup
     256        1.06        1.74     0.61x
     512        3.50        2.49     1.41x
    1024        7.33        4.70     1.56x
    2048       24.11       13.08     1.84x
    4096      104.44       12.85     8.13x
    8192      336.42       33.81     9.95x
```

At short sequences the memory cross-attention and chunking overhead dominates
and MSA is slower. Past ~512 tokens MSA wins, and the gap grows because full
self-attention is O(N²) while MSA is O(N·(W+K)).

## Visualize

A Streamlit dashboard ships under `msa/viz/` for inspecting attention
patterns, training a tiny MSA Transformer live on selective-copy, and
benchmarking against full self-attention.

```bash
pip install -e ".[viz]"
python -m msa.viz                # opens http://localhost:8501
# equivalent: streamlit run msa/viz/app.py
```

What you can see:
- **Attention patterns** — banded local-window heatmap, memory cross-attention
  heatmap (N × K), per-token gate values
- **Live training** — selective-copy loss / non-blank accuracy as the model trains
- **Speed benchmark** — MSA vs `nn.MultiheadAttention` across sequence lengths
- **Memory bank** — the K × d_model parameter slots and their per-slot L2 norm

The dashboard reads weights through a new `return_weights=True` argument on
`MemorySparseAttention.forward`, which returns an `MSAWeights` namedtuple
alongside the output. The default forward signature is unchanged, so this is
purely additive for downstream users.

```python
out, w = attn(x, return_weights=True)
# w.local: (B, H, N, N) banded   w.memory: (B, H, N, K)   w.gate: (B, N, 1)
```

## Tests

```bash
pytest -q
```

Covers:
- forward-pass shape preservation across sequence lengths
- gradient flow through input, projections, and memory-read weights
- local-window mask correctness
- loss decrease on a trivial training task
- synthetic benchmark shape / marker-count invariants

## Scope and honest claims

- This is a **prototype** focused on demonstrating sub-quadratic attention with an end-to-end trainable latent memory bank.
- Working range validated in this repo: sequence lengths up to a few thousand tokens on CPU, synthetic long-context tasks.
- Larger-scale experiments (pretraining, very long contexts) are future work — no such claim is made here.
- Inspired by Longformer (local+global), Perceiver IO (latent cross-attention), Memorizing Transformer (memory-augmented LM), and Compressive Transformer.

## Layout

```
msa/
├── attention.py          # MemorySparseAttention + MSAConfig + MSAWeights
├── layers.py             # MSABlock, MSATransformer
├── benchmarks/
│   ├── selective_copy.py
│   └── needle_haystack.py
└── viz/                  # optional Streamlit dashboard ([viz] extra)
    ├── app.py
    └── utils.py
tests/
├── test_attention.py
├── test_inspect.py       # tests for return_weights inspection path
├── test_layers.py
└── test_benchmarks.py
scripts/
├── train_copy.py
└── benchmark.py
```

## Credits

The idea of a latent-memory-augmented attention framework targeting very long
contexts is inspired by **EverMind-AI/MSA**
(https://github.com/EverMind-AI/MSA), which explores a similar design space
at research scale. This repository is an independent, from-scratch PyTorch
prototype focused on a small, tested, end-to-end trainable implementation of
the chunked local + latent-memory pattern, with measurable speedups over
vanilla multi-head attention at long sequence lengths. It is not a port or
fork of EverMind-AI/MSA and does not reproduce its results; see that
project for the full research framing.

Additional influences:
- **Longformer** (Beltagy et al.) — sliding-window + global attention
- **Perceiver IO** (Jaegle et al.) — latent cross-attention
- **Memorizing Transformer** (Wu et al.) — memory-augmented LM
- **Compressive Transformer** (Rae et al.) — compressive memory reads

## License

MIT
