"""Train MSATransformer on the selective-copy task."""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from msa.attention import MSAConfig
from msa.benchmarks import SelectiveCopyTask
from msa.layers import MSATransformer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=32)
    parser.add_argument("--marks", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--memory-slots", type=int, default=32)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)

    task = SelectiveCopyTask(vocab_size=args.vocab, seq_len=args.seq_len,
                             num_marks=args.marks)
    cfg = MSAConfig(d_model=args.d_model, n_heads=args.heads,
                    num_memory_slots=args.memory_slots, local_window=args.window)
    model = MSATransformer(vocab_size=args.vocab, max_len=args.seq_len,
                           n_layers=args.layers, config=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        inp, tgt = task.sample(args.batch, device=device)
        logits = model(inp)
        loss = F.cross_entropy(logits.reshape(-1, args.vocab), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == 1:
            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = ((pred == tgt) & (tgt != task.blank_token)).float().mean()
            print(f"step {step:4d}  loss {loss.item():.4f}  nonblank_acc {acc.item():.3f}"
                  f"  t {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
