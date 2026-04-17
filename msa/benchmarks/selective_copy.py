"""Selective-copy synthetic task.

The model receives a long sequence of random tokens where a small number of
positions are marked with a special token. The target sequence is the marked
tokens in order, padded with blanks. Tests whether attention can route long
range information — standard in sparse-attention and state-space papers.
"""

from __future__ import annotations

import torch


class SelectiveCopyTask:
    def __init__(self, vocab_size: int = 32, seq_len: int = 1024,
                 num_marks: int = 8, mark_token: int = 0, blank_token: int = 1):
        assert vocab_size > 2
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_marks = num_marks
        self.mark_token = mark_token
        self.blank_token = blank_token

    def sample(self, batch_size: int, device: torch.device = torch.device("cpu")
               ) -> tuple[torch.Tensor, torch.Tensor]:
        low = 2
        inputs = torch.randint(low, self.vocab_size, (batch_size, self.seq_len),
                               device=device)
        targets = torch.full_like(inputs, self.blank_token)
        for b in range(batch_size):
            positions = torch.randperm(self.seq_len, device=device)[:self.num_marks]
            positions = positions.sort().values
            # Place mark tokens just before the payload, then payload stays as is.
            # Target reproduces the payload at those positions.
            inputs[b, positions] = self.mark_token
            payload = torch.randint(low, self.vocab_size, (self.num_marks,),
                                    device=device)
            # Replace the next-token slot (or stay at position if last) with payload
            payload_pos = torch.clamp(positions + 1, max=self.seq_len - 1)
            inputs[b, payload_pos] = payload
            targets[b, payload_pos] = payload
        return inputs, targets
