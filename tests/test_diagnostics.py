import json

import torch

from model import OuroborosConfig, OuroborosModel, OuroborosResidual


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


def test_beta_one_reaches_constant_projection_target():
    residual = OuroborosResidual(
        tiny_config(
            ouroboros_beta_init=1.0,
            ouroboros_v_constant=True,
            ouroboros_v_constant_value=2.0,
        )
    )
    x = torch.randn(2, 5, 16)
    k = torch.randn_like(x)
    context = torch.zeros_like(x)

    _, diagnostics = residual(
        x, k_in=k, context=context, return_diagnostics=True
    )

    assert diagnostics["beta_min"] == 1.0
    assert diagnostics["beta_max"] == 1.0
    assert diagnostics["projection_error_after_mean"] < 1e-5
    assert diagnostics["projection_error_after_mean"] < diagnostics[
        "projection_error_before_mean"
    ]


def test_model_collects_json_serializable_layer_diagnostics_without_output_drift():
    torch.manual_seed(3)
    baseline = OuroborosModel(tiny_config(ouroboros_collect_diagnostics=False)).eval()
    instrumented = OuroborosModel(tiny_config(ouroboros_collect_diagnostics=True)).eval()
    instrumented.load_state_dict(baseline.state_dict())
    tokens = torch.randint(0, 32, (2, 7))

    expected, _ = baseline(tokens, output_all_seq=True)
    actual, _ = instrumented(tokens, output_all_seq=True)
    torch.testing.assert_close(actual, expected)

    report = instrumented.get_residual_diagnostics()
    assert len(report) == 2
    for layer in report:
        for name in ("attention", "mlp"):
            metrics = layer[name]
            assert 0.0 <= metrics["beta_min"] <= metrics["beta_max"] <= 2.0
            assert 0.0 <= metrics["axis_gain_abs_max"] <= 1.0
    json.dumps(report)


def test_diagnostics_fail_clearly_when_disabled():
    model = OuroborosModel(tiny_config())
    try:
        model.get_residual_diagnostics()
    except RuntimeError as error:
        assert "ouroboros_collect_diagnostics=True" in str(error)
    else:
        raise AssertionError("disabled diagnostics should fail clearly")
