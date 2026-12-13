import torch

from gpt.data import get_batch, split_text


def test_split_ratio():
    train, val = split_text("a" * 1000)
    assert len(train) == 900
    assert len(val) == 100


def test_get_batch_shapes_and_shift():
    torch.manual_seed(0)
    data = torch.arange(1000, dtype=torch.long)
    x, y = get_batch(data, block_size=16, batch_size=8)
    assert x.shape == (8, 16)
    assert y.shape == (8, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])
