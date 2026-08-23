import pytest
import torch

from model import OuroborosConfig, OuroborosModel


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


@pytest.mark.parametrize("use_shift", [False, True])
def test_incremental_cache_matches_full_sequence_logits(use_shift):
    torch.manual_seed(17)
    model = OuroborosModel(
        tiny_config(use_k_shift=use_shift, use_v_shift=use_shift)
    ).eval()
    tokens = torch.randint(0, 32, (2, 7))

    full_logits, _ = model(tokens, output_all_seq=True)
    cache = None
    decoded = []
    for position in range(tokens.shape[1]):
        logits, _, cache = model(
            tokens[:, position : position + 1],
            past_key_values=cache,
            use_cache=True,
        )
        decoded.append(logits)

    torch.testing.assert_close(torch.cat(decoded, dim=1), full_logits)
    assert len(cache) == model.config.num_hidden_layers
    assert all(layer.sequence_length == tokens.shape[1] for layer in cache)


def test_cached_and_reference_greedy_generation_match():
    torch.manual_seed(23)
    model = OuroborosModel(tiny_config()).eval()
    prompt = torch.tensor([[1, 2, 3]])

    cached = model.generate_tokens(prompt, 5, use_cache=True)
    reference = model.generate_tokens(prompt, 5, use_cache=False)

    torch.testing.assert_close(cached, reference)


def test_cache_is_inference_only_and_honors_block_size():
    model = OuroborosModel(tiny_config(block_size=4))
    with pytest.raises(RuntimeError, match="inference-only"):
        model(torch.ones(1, 1, dtype=torch.long), use_cache=True)
    model.eval()
    with pytest.raises(ValueError, match="exceeds block_size"):
        model.generate_tokens(torch.ones(1, 3, dtype=torch.long), 2)


def test_shift_cache_rejects_wrong_shape():
    model = OuroborosModel(tiny_config(use_k_shift=True, use_v_shift=True)).eval()
    _, _, cache = model(torch.ones(1, 1, dtype=torch.long), use_cache=True)
    with pytest.raises(ValueError, match="key_shift_state"):
        type(cache[0])(
            keys=cache[0].keys,
            values=cache[0].values,
            key_shift_state=torch.zeros(1, 2, model.config.hidden_size),
            value_shift_state=cache[0].value_shift_state,
        )
