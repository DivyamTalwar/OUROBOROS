"""Small, auditable paired-control experiments for geometric residual research."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import platform
import time
from typing import Any

import torch

from .ouroboros import OuroborosConfig, OuroborosModel


SCHEMA_VERSION = 1


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _state_digest(model: OuroborosModel) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PairedControlSpec:
    seed: int = 1337
    steps: int = 20
    batch_size: int = 4
    sequence_length: int = 32
    learning_rate: float = 3e-4
    device: str = "cpu"
    deterministic_algorithms: bool = True
    model_config: dict[str, Any] | None = None

    def validate(self) -> None:
        if self.steps <= 0 or self.batch_size <= 0 or self.sequence_length <= 1:
            raise ValueError("steps/batch_size must be positive and sequence_length > 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


def _default_model_config() -> dict[str, Any]:
    return {
        "vocab_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "hidden_size": 128,
        "head_dim": 32,
        "block_size": 128,
        "using_groupnorm": False,
    }


def _make_batches(spec: PairedControlSpec, vocab_size: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(spec.seed + 1)
    return [
        torch.randint(
            0,
            vocab_size,
            (spec.batch_size, spec.sequence_length + 1),
            generator=generator,
        )
        for _ in range(spec.steps)
    ]


def _run_arm(model, batches, learning_rate, device):
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses = []
    gradient_norms = []
    active_gradient_parameters = set()
    started = time.perf_counter()
    for batch in batches:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(batch[:, :-1], targets=batch[:, 1:])
        loss.backward()
        squared_norm = torch.zeros((), device=device)
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                active_gradient_parameters.add(name)
                squared_norm += parameter.grad.float().pow(2).sum()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        gradient_norms.append(float(squared_norm.sqrt().detach().cpu()))
    duration = time.perf_counter() - started
    token_count = spec_token_count = sum(batch[:, :-1].numel() for batch in batches)
    return {
        "losses": losses,
        "gradient_norms": gradient_norms,
        "active_gradient_parameter_count": len(active_gradient_parameters),
        "duration_seconds": duration,
        "tokens_per_second": token_count / duration,
        "trained_tokens": spec_token_count,
    }


def run_paired_control(spec: PairedControlSpec) -> dict[str, Any]:
    """Run geometric and additive arms from the same initialization and batches."""

    spec.validate()
    config_values = _default_model_config()
    config_values.update(spec.model_config or {})
    if spec.sequence_length > int(config_values["block_size"]):
        raise ValueError("sequence_length exceeds model block_size")

    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(spec.deterministic_algorithms)
    try:
        torch.manual_seed(spec.seed)
        geometric_config = OuroborosConfig(
            **config_values, ouroboros_residual_mode="geometric"
        )
        geometric = OuroborosModel(geometric_config)
        initial_state = {
            name: tensor.detach().clone() for name, tensor in geometric.state_dict().items()
        }
        additive_config = OuroborosConfig(
            **config_values, ouroboros_residual_mode="additive"
        )
        additive = OuroborosModel(additive_config)
        additive.load_state_dict(initial_state)
        initialization_sha256 = _state_digest(geometric)
        if _state_digest(additive) != initialization_sha256:
            raise RuntimeError("control arms did not start from identical parameters")

        batches = _make_batches(spec, geometric_config.vocab_size)
        dataset_sha256 = hashlib.sha256(
            b"".join(batch.numpy().tobytes() for batch in batches)
        ).hexdigest()
        arms = {
            "geometric": _run_arm(
                geometric, batches, spec.learning_rate, torch.device(spec.device)
            ),
            "additive": _run_arm(
                additive, batches, spec.learning_rate, torch.device(spec.device)
            ),
        }
        receipt = {
            "schema_version": SCHEMA_VERSION,
            "spec": asdict(spec),
            "model_config": config_values,
            "initialization_sha256": initialization_sha256,
            "dataset_sha256": dataset_sha256,
            "parameter_count": sum(parameter.numel() for parameter in geometric.parameters()),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "device": str(spec.device),
                "deterministic_algorithms": spec.deterministic_algorithms,
            },
            "arms": arms,
            "limitations": [
                "The additive arm keeps geometric-controller parameters for an identical serialized parameter count, but those controllers are dormant.",
                "Wall-clock throughput is observational and is not deterministic across hardware.",
                "Synthetic-token loss is a smoke metric, not evidence of language-model quality.",
            ],
        }
        receipt["receipt_sha256"] = hashlib.sha256(_canonical_json(receipt)).hexdigest()
        return receipt
    finally:
        torch.use_deterministic_algorithms(previous_determinism)


def verify_control_receipt(receipt: dict[str, Any]) -> bool:
    if receipt.get("schema_version") != SCHEMA_VERSION:
        return False
    claimed = receipt.get("receipt_sha256")
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256", None)
    return isinstance(claimed, str) and hashlib.sha256(
        _canonical_json(unsigned)
    ).hexdigest() == claimed
