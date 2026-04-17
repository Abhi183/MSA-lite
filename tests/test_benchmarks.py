import torch

from msa.benchmarks import NeedleHaystackTask, SelectiveCopyTask


def test_selective_copy_shapes():
    task = SelectiveCopyTask(vocab_size=16, seq_len=64, num_marks=4)
    inp, tgt = task.sample(batch_size=2)
    assert inp.shape == (2, 64)
    assert tgt.shape == (2, 64)
    # Mark token appears num_marks times per row
    assert (inp == 0).sum(dim=1).tolist() == [4, 4]


def test_needle_haystack_shapes():
    task = NeedleHaystackTask(vocab_size=64, seq_len=128)
    inp, tgt, pos = task.sample(batch_size=2)
    assert inp.shape == (2, 128)
    assert tgt.shape == (2, 128)
    assert pos.shape == (2,)
    # Only last position has a supervised target
    assert (tgt != -100).sum(dim=1).tolist() == [1, 1]
    assert (tgt[:, -1] != -100).all()
