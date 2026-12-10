import torch
import pytest

from dosllm.train import get_batch


def test_get_batch_returns_shifted_sequences():
    data = torch.arange(40, dtype=torch.long)
    x, y = get_batch(data, batch_size=4, block_size=8, device="cpu")
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_get_batch_rejects_too_small_corpus():
    with pytest.raises(ValueError, match="too small"):
        get_batch(torch.arange(9), batch_size=2, block_size=8, device="cpu")
