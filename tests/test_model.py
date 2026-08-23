import pytest
import torch

from model import OuroborosConfig, OuroborosModel
from model.kv_shift import ShiftLinear


def tiny_config(**overrides):
    values = dict(
        vocab_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_size=16,
        head_dim=8,
        block_size=16,
        using_groupnorm=False,
    )
    values.update(overrides)
    return OuroborosConfig(**values)


def test_import_and_forward_backward_smoke():
    torch.manual_seed(0)
    model = OuroborosModel(tiny_config())
    tokens = torch.randint(0, 32, (2, 7))
    logits, loss = model(tokens, targets=tokens)

    assert logits.shape == (2, 7, 32)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.transformer.wte.weight.grad is not None


def test_config_rejects_inconsistent_head_dimensions():
    with pytest.raises(ValueError, match="must equal"):
        tiny_config(hidden_size=15)


def test_block_size_is_enforced_and_can_only_shrink():
    model = OuroborosModel(tiny_config())
    model.crop_block_size(4)
    assert model.config.block_size == 4
    with pytest.raises(ValueError, match="exceeds"):
        model(torch.ones(1, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="cannot increase"):
        model.crop_block_size(5)


def test_shift_linear_is_causal():
    layer = ShiftLinear(2, 2, num_heads=1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    torch.testing.assert_close(layer(x), torch.tensor([[[0.0, 0.0], [1.0, 2.0]]]))
