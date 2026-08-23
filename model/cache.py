"""Typed inference cache primitives for OUROBOROS autoregressive decoding."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OuroborosLayerCache:
    """Attention and optional shift state for one decoder layer.

    Keys and values use ``(batch, heads, sequence, head_dim)``. Shift states
    retain the final pre-projection token as ``(batch, 1, hidden_size)``.
    """

    keys: torch.Tensor
    values: torch.Tensor
    key_shift_state: torch.Tensor | None = None
    value_shift_state: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.keys.ndim != 4 or self.values.ndim != 4:
            raise ValueError("cached keys and values must be rank-four tensors")
        if self.keys.shape != self.values.shape:
            raise ValueError("cached keys and values must have identical shapes")
        for name, state in (
            ("key_shift_state", self.key_shift_state),
            ("value_shift_state", self.value_shift_state),
        ):
            if state is not None and (state.ndim != 3 or state.shape[1] != 1):
                raise ValueError(f"{name} must have shape (batch, 1, hidden_size)")

    @property
    def sequence_length(self) -> int:
        return int(self.keys.shape[-2])


OuroborosCache = tuple[OuroborosLayerCache, ...]
