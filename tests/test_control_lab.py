import copy

import pytest
import torch

from model import OuroborosConfig, OuroborosResidual
from model.control_lab import (
    PairedControlSpec,
    run_paired_control,
    verify_control_receipt,
)


def tiny_model_config():
    return {
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "hidden_size": 16,
        "head_dim": 8,
        "block_size": 8,
        "using_groupnorm": False,
    }


def test_additive_control_is_standard_branch_addition():
    residual = OuroborosResidual(
        OuroborosConfig(**tiny_model_config(), ouroboros_residual_mode="additive")
    )
    x = torch.randn(2, 4, 16)
    branch = torch.randn_like(x)
    torch.testing.assert_close(
        residual(x, k_in=branch, context=x),
        x + branch,
    )


def test_paired_control_emits_verifiable_matched_receipt():
    receipt = run_paired_control(
        PairedControlSpec(
            seed=7,
            steps=2,
            batch_size=2,
            sequence_length=4,
            model_config=tiny_model_config(),
        )
    )

    assert verify_control_receipt(receipt)
    assert receipt["parameter_count"] > 0
    assert receipt["arms"]["geometric"]["trained_tokens"] == 16
    assert receipt["arms"]["additive"]["trained_tokens"] == 16
    assert len(receipt["arms"]["geometric"]["losses"]) == 2

    tampered = copy.deepcopy(receipt)
    tampered["arms"]["geometric"]["losses"][0] += 1
    assert not verify_control_receipt(tampered)


def test_control_spec_and_residual_mode_fail_closed():
    with pytest.raises(ValueError, match="sequence_length"):
        run_paired_control(
            PairedControlSpec(sequence_length=9, model_config=tiny_model_config())
        )
    with pytest.raises(ValueError, match="ouroboros_residual_mode"):
        OuroborosConfig(**tiny_model_config(), ouroboros_residual_mode="unknown")
