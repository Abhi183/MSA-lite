"""Needle-in-haystack retrieval task.

Insert a (key, value) pair at a random long-range position; at the end of the
sequence, present the key and ask the model to emit the value. Canonical eval
for long-context LM attention.
"""

from __future__ import annotations

import torch


class NeedleHaystackTask:
    def __init__(self, vocab_size: int = 64, seq_len: int = 2048,
                 key_token_start: int = 2, value_token_start: int = 16):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.key_start = key_token_start
        self.value_start = value_token_start
        # Reserve: 0=pad, 1=QUERY_MARKER
        assert vocab_size > value_token_start + 16

    def sample(self, batch_size: int, device: torch.device = torch.device("cpu")
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low = self.value_start + 16  # distractor tokens start after reserved
        inputs = torch.randint(low, self.vocab_size, (batch_size, self.seq_len),
                               device=device)
        keys = torch.randint(self.key_start, self.key_start + 16,
                             (batch_size,), device=device)
        values = torch.randint(self.value_start, self.value_start + 16,
                               (batch_size,), device=device)
        insert_positions = torch.randint(0, self.seq_len - 3, (batch_size,),
                                         device=device)
        for b in range(batch_size):
            p = insert_positions[b].item()
            inputs[b, p] = keys[b]
            inputs[b, p + 1] = values[b]
        # Final 2 positions: query marker + the key, target = value at the last position
        inputs[:, -2] = 1
        inputs[:, -1] = keys
        # Target: predict the value only at the last position; -100 elsewhere
        targets = torch.full_like(inputs, -100)
        targets[:, -1] = values
        return inputs, targets, insert_positions
