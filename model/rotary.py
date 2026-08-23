import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2:
        raise ValueError("rotary embedding dimension must be even")
    return x * cos + _rotate_half(x) * sin


class Rotary(nn.Module):
    """Device/dtype-aware RoPE for tensors shaped (batch, time, heads, dim)."""

    def __init__(self, dim: int, base: float = 10000.0, rope_ratio: float = 1.0):
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("rotary dimension must be a positive even number")
        if rope_ratio <= 0:
            raise ValueError("rope_ratio must be positive")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq / float(rope_ratio), persistent=False)

    def forward(self, x: torch.Tensor, *, position_offset: int = 0):
        if position_offset < 0:
            raise ValueError("position_offset must be non-negative")
        positions = torch.arange(
            position_offset,
            position_offset + x.shape[1],
            device=x.device,
            dtype=self.inv_freq.dtype,
        )
        frequencies = torch.outer(positions, self.inv_freq.to(device=x.device))
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        cos = embedding.cos().to(dtype=x.dtype)[None, :, None, :]
        sin = embedding.sin().to(dtype=x.dtype)[None, :, None, :]
        return cos, sin
