import torch
import pytest

from dosllm.model import ByteTransformer, ModelConfig


def test_forward_shape_and_loss():
    config = ModelConfig(block_size=16, n_layer=1, n_head=2, n_embd=16)
    model = ByteTransformer(config)
    tokens = torch.randint(0, 256, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 256)
    assert loss is not None and torch.isfinite(loss)


def test_rejects_context_overflow():
    model = ByteTransformer(ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16))
    with pytest.raises(ValueError):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_generation_appends_requested_bytes():
    model = ByteTransformer(ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16))
    prompt = torch.tensor([[65, 66]], dtype=torch.long)
    output = model.generate(prompt, max_new_tokens=3, top_k=5)
    assert output.shape == (1, 5)
    assert torch.equal(output[:, :2], prompt)


def test_config_rejects_invalid_head_width():
    with pytest.raises(ValueError):
        ByteTransformer(ModelConfig(n_embd=15, n_head=4))
