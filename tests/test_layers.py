import torch

from msa.attention import MSAConfig
from msa.layers import MSABlock, MSATransformer


def test_block_residual():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8)
    block = MSABlock(cfg)
    x = torch.randn(2, 64, 32)
    out = block(x)
    assert out.shape == x.shape


def test_transformer_logits():
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8)
    model = MSATransformer(vocab_size=50, max_len=128, n_layers=2, config=cfg)
    idx = torch.randint(0, 50, (2, 128))
    logits = model(idx)
    assert logits.shape == (2, 128, 50)


def test_training_step_decreases_loss():
    torch.manual_seed(0)
    cfg = MSAConfig(d_model=32, n_heads=4, num_memory_slots=4, local_window=8)
    model = MSATransformer(vocab_size=20, max_len=64, n_layers=2, config=cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    idx = torch.randint(0, 20, (4, 64))
    # Target = rotated input (trivial pattern) — expect loss to drop
    tgt = torch.roll(idx, shifts=-1, dims=1)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        logits = model(idx)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 20), tgt.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} -> {losses[-1]}"
